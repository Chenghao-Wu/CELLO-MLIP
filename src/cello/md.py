"""Native GPU molecular dynamics: NVE velocity Verlet with the whole step on the device.

Positions, velocities and forces stay on the device; the neighbour search is a device-resident
cell list with a Verlet skin, rebuilt when an atom has moved more than skin / 2. On CUDA with the
Triton backend, the pairs inside each pair cut-off are compacted from the Verlet list by a Triton
pass (cello.kernels.compact). This is the fast path for large systems; for thermostats, barostats
and other ensembles use ASE dynamics with cello.CELLOCalculator.

Limits: orthorhombic periodic cells, at least three cell-list cells per direction (box lengths
>= 3 (r_graph + skin), 19.5 A for CELLO-Mezzo-OAM), energy and forces only (no stress).

Units: positions A, velocities A/fs, time step fs, energies eV, masses amu.
"""

import numpy as np
import torch

from .calculator import load, resolve_backend
from .physics import evaluate

ACCEL = 9.648533212e-3  # eV / (A amu) in A / fs^2
KB = 8.617333262e-5  # eV / K


class CellList:
    """Full neighbour list i -> j (sorted by i) in an orthorhombic periodic box."""

    def __init__(self, box, cutoff, skin=0.5, chunk=8192):
        self.box = box
        self.reach = cutoff + skin
        self.skin = skin
        self.cutoff = cutoff
        self.chunk = chunk
        self.cells = torch.clamp((box / self.reach).floor().long(), min=1)
        if bool((self.cells < 3).any()):
            raise ValueError(f"box lengths must be at least 3 x {self.reach:.2f} A (three cells per direction)")
        g = torch.arange(-1, 2, device=box.device)
        self.offsets = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        self.builds = 0

    def build(self, pos):
        self.builds += 1
        n = len(pos)
        nc = self.cells
        cell = ((pos / self.box).remainder(1.0) * nc).floor().long().clamp(max=nc - 1)
        flat = (cell[:, 0] * nc[1] + cell[:, 1]) * nc[2] + cell[:, 2]
        order = torch.argsort(flat)
        counts = torch.bincount(flat, minlength=int(nc.prod()))
        width = int(counts.max())
        start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(n, device=pos.device) - start[flat[order]]
        table = torch.full((int(nc.prod()), width), -1, dtype=torch.long, device=pos.device)
        table[flat[order], rank] = order
        out_i, out_j = [], []
        for lo in range(0, n, self.chunk):
            a = torch.arange(lo, min(lo + self.chunk, n), device=pos.device)
            nb = (cell[a, None, :] + self.offsets[None]).remainder(nc)
            ids = (nb[..., 0] * nc[1] + nb[..., 1]) * nc[2] + nb[..., 2]
            cand = table[ids].flatten(1)  # [chunk, 27 * width]
            valid = cand >= 0
            cj = cand.clamp(min=0)
            d = pos[cj] - pos[a, None]
            d = d - self.box * torch.round(d / self.box)
            keep = valid & ((d * d).sum(-1) < self.reach**2) & (cj != a[:, None])
            out_i.append(a[:, None].expand_as(cand)[keep])
            out_j.append(cj[keep])
        self.i = torch.cat(out_i)
        self.j = torch.cat(out_j)
        self.ref = pos.clone()

    def update(self, pos, vectors=True):
        if not hasattr(self, "ref") or float((pos - self.ref).norm(dim=1).max()) > 0.5 * self.skin:
            self.build(pos)
        if not vectors:
            return None
        d = pos[self.j] - pos[self.i]
        return d - self.box * torch.round(d / self.box)


class NativeMD:
    """NVE velocity Verlet of an ASE Atoms object on one device.

    model: released model name, model file or loaded model; timestep in fs; velocities from the
    atoms (if set) or Maxwell-Boltzmann at `temperature` K (seeded, zero total momentum).
    run(steps) advances the system; get_atoms() returns an ASE copy with positions and velocities."""

    def __init__(self, atoms, model="CELLO-Mezzo-OAM", device="cuda", dtype=torch.float32, timestep=1.0,
                 temperature=None, seed=0, backend="auto", skin=0.5):
        from ase import units

        cell = np.asarray(atoms.cell.array)
        if not np.asarray(atoms.pbc).all() or np.abs(cell - np.diag(np.diag(cell))).max() > 1e-9:
            raise ValueError("NativeMD needs an orthorhombic cell, periodic in all three directions")
        self.device = torch.device(device)
        self.dtype = dtype
        self.model = model.to(self.device, dtype) if isinstance(model, torch.nn.Module) else \
            load(model, self.device, dtype)
        self.backend = resolve_backend(self.model, self.device, backend, dtype)
        self.atoms = atoms.copy()
        self.atoms.calc = None
        self.z = torch.as_tensor(np.asarray(atoms.numbers), device=self.device)
        self.pos = torch.tensor(atoms.positions, device=self.device, dtype=dtype)
        self.box = torch.tensor(np.diag(cell).copy(), device=self.device, dtype=dtype)
        self.mass = torch.tensor(atoms.get_masses(), device=self.device, dtype=dtype)
        self.inv_mass = ACCEL / self.mass[:, None]
        self.dt = timestep
        v = atoms.get_velocities()
        if temperature is not None:
            g = torch.Generator(device="cpu").manual_seed(seed)
            v = torch.randn(len(atoms), 3, generator=g, dtype=torch.float64)
            v = (v * torch.sqrt(KB * temperature * ACCEL / self.mass.double().cpu()[:, None])).to(self.device, dtype)
            p = (self.mass[:, None] * v).sum(0)
            self.vel = v - p / self.mass.sum()
        elif v is not None:
            self.vel = torch.tensor(v * units.fs, device=self.device, dtype=dtype)  # A / fs
        else:
            self.vel = torch.zeros_like(self.pos)
        cfg = self.model.cfg
        self.nl = CellList(self.box, cfg.graph_cutoff, skin)
        self.steps = 0
        self.forces = self._force()

    def _force(self):
        net, cfg = self.model, self.model.cfg
        n = len(self.z)
        base = {"z": self.z, "atom": torch.zeros(n, dtype=torch.long, device=self.device),
                "ne": torch.tensor([n], device=self.device)}
        if self.backend == "triton":
            from .kernels import compact

            self.nl.update(self.pos, vectors=False)
            if getattr(self, "_row_build", None) != self.nl.builds:  # CSR offsets of the Verlet list
                self._row = torch.cat([self.nl.i.new_zeros(1), torch.cumsum(
                    torch.bincount(self.nl.i, minlength=n), 0)])
                self._row_build = self.nl.builds
            i, j, d, rowptr = compact(net, self.z, self.pos, self.nl.box, self.nl.i, self.nl.j, self._row)
            b = dict(base, i=i, j=j, d=d, rowptr=rowptr)
        else:
            d = self.nl.update(self.pos)
            r = d.norm(dim=1)
            if cfg.element_cutoffs:  # pair cut-offs depend on the species only: once per list build
                if getattr(self, "_rc_build", None) != self.nl.builds:
                    zz = net.numbers[self.z]
                    self._rc = torch.maximum(net.rcut[zz[self.nl.i]], net.rcut[zz[self.nl.j]]).to(r.dtype)
                    self._rc_build = self.nl.builds
                keep = r < self._rc
            else:
                keep = r < cfg.graph_cutoff
            b = dict(base, i=self.nl.i[keep], j=self.nl.j[keep], d=d[keep])
        e, f, _ = evaluate(net, b, fused=False if self.backend == "autograd" else self.backend)
        self.potential = e.detach()
        return f.detach().to(self.dtype)

    def step(self):
        self.vel += 0.5 * self.dt * self.forces * self.inv_mass
        self.pos += self.dt * self.vel
        self.forces = self._force()
        self.vel += 0.5 * self.dt * self.forces * self.inv_mass
        self.steps += 1

    def run(self, steps):
        for _ in range(steps):
            self.step()

    @property
    def potential_energy(self):
        return float(self.potential.sum())

    @property
    def kinetic_energy(self):
        return 0.5 * float((self.mass[:, None] * self.vel**2).sum()) / ACCEL

    @property
    def temperature(self):
        return 2 * self.kinetic_energy / (3 * len(self.z) * KB)

    def get_atoms(self):
        from ase import units

        atoms = self.atoms.copy()
        atoms.positions = self.pos.double().cpu().numpy()
        atoms.set_velocities(self.vel.double().cpu().numpy() / units.fs)
        return atoms
