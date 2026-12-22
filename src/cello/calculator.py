"""Loading CELLO models and the ASE calculator.

A model file is a torch.save'd dict (format "cello-model/1"): name, config (the fields of
cello.model.ModelConfig), state_dict and meta. It loads with torch.load(weights_only=True).

The calculator builds the full directed neighbour list with vesin at the model's graph radius and,
for models with element cut-offs, keeps a pair only inside max(r_c(Z_i), r_c(Z_j)). Energies are
totals in eV, forces in eV/A, stress in eV/A^3 in ASE's convention (tension positive, Voigt order
xx yy zz yz xz xy).
"""

from pathlib import Path

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes

from .graphs import neighbors
from .model import LREC, ModelConfig
from .physics import evaluate
from .pretrained import MODELS, model_path

FORMAT = "cello-model/1"
BACKENDS = ("auto", "autograd", "torch", "triton")


def _dtype(dtype):
    return getattr(torch, dtype) if isinstance(dtype, str) else dtype


def load(model="CELLO-Mezzo-OAM", device="cpu", dtype=torch.float32):
    """A CELLO model in evaluation mode: a released model by name (cello.available_models()) or a
    model file path. dtype: torch.float32 (default) or torch.float64; per-element reference energies
    stay in float64 either way."""
    path = model_path(model) if model in MODELS else Path(model)
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    config = {k: tuple(v) if isinstance(v, list) else v for k, v in blob["config"].items()}
    net = LREC(ModelConfig(**config))
    net.load_state_dict(blob["state_dict"])
    net.to(device, _dtype(dtype)).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    net.meta = {"name": blob.get("name"), "path": str(path), **blob.get("meta", {})}
    return net


def save(net, path, name, meta=None):
    """Write a model file that load() reads."""
    from dataclasses import asdict

    state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    torch.save({"format": FORMAT, "name": name, "config": asdict(net.cfg), "state_dict": state,
                "meta": meta or {}}, path)


def supports_triton(net):
    """Whether the Triton kernels cover this model (CUDA only)."""
    cfg = net.cfg
    return (cfg.radial_kind == "gauss" and cfg.envelope == "taper" and cfg.radial_mode != "grouped"
            and not (cfg.post_pool or cfg.direction == "gated_local" or cfg.tensor_messages))


def resolve_backend(net, device, backend="auto", dtype=torch.float32):
    """'auto': the Triton kernels on CUDA in float32 when they cover the model and Triton is
    installed, else autograd (the reference path)."""
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if backend != "auto":
        if backend == "triton" and (torch.device(device).type != "cuda" or dtype != torch.float32):
            raise ValueError("the Triton backend needs a CUDA device and float32")
        return backend
    if torch.device(device).type == "cuda" and dtype == torch.float32 and supports_triton(net):
        try:
            import triton  # noqa: F401

            return "triton"
        except ImportError:
            pass
    return "autograd"


class CELLOCalculator(Calculator):
    """ASE calculator for CELLO models.

    model: released model name, model file path or a loaded model; device: "cpu", "cuda" or None
    (CUDA when available); dtype: "float32" (default) or "float64"; backend: "auto", "autograd",
    "torch" (bounded-memory fused PyTorch operators) or "triton" (CUDA kernels).
    Cells must be periodic in all three directions or in none (molecules and clusters; no stress).
    """

    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(self, model="CELLO-Mezzo-OAM", device=None, dtype="float32", backend="auto", **kwargs):
        super().__init__(**kwargs)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device, self.dtype = torch.device(device), _dtype(dtype)
        self.model = model.to(self.device, self.dtype) if isinstance(model, torch.nn.Module) else \
            load(model, self.device, self.dtype)
        self.backend = resolve_backend(self.model, self.device, backend, self.dtype)
        cfg = self.model.cfg
        self.cutoff = cfg.graph_cutoff
        self.table = np.asarray(cfg.element_cutoffs, np.float64) if cfg.element_cutoffs else None
        if self.table is None and cfg.species < 95:
            raise ValueError("this calculator covers full-element models (species indexed by atomic number)")
        e0 = getattr(self.model, "e0", None)
        self.known = None if e0 is None else (e0 != 0).cpu().numpy()  # elements with fitted reference energies

    def graph(self, atoms):
        pbc = np.asarray(atoms.pbc, dtype=bool)
        if pbc.any() and not pbc.all():
            raise NotImplementedError("mixed periodicity: add vacuum and set pbc=True in every direction")
        z = np.asarray(atoms.numbers, np.int64)
        if z.max(initial=0) >= self.model.cfg.species:
            raise ValueError(f"atomic numbers above {self.model.cfg.species - 1} are not supported")
        if self.known is not None and not self.known[z].all():
            from .elements import SYMBOLS

            missing = sorted({SYMBOLS[x] for x in z[~self.known[z]]})
            raise ValueError(f"elements not covered by this model's training data: {', '.join(missing)}")
        periodic = bool(pbc.all())
        cell = np.asarray(atoms.cell.array, np.float64)
        pos = np.asarray(atoms.positions, np.float64)
        if periodic and abs(np.linalg.det(cell)) < 1e-9:
            raise ValueError("periodic cell with zero volume")
        i, j, _, d = neighbors(pos, cell if periodic else np.zeros((3, 3)), self.cutoff, periodic)
        if self.table is not None:
            keep = np.linalg.norm(d, axis=1) < np.maximum(self.table[z[i]], self.table[z[j]])
            i, j, d = i[keep], j[keep], d[keep]
        n = len(z)
        volume = abs(np.linalg.det(cell)) if periodic else 1.0
        b = {"z": torch.from_numpy(z), "i": torch.from_numpy(i), "j": torch.from_numpy(j),
             "d": torch.from_numpy(d).to(self.dtype), "edge_frame": torch.zeros(len(i), dtype=torch.int64),
             "ne": torch.tensor([n]), "atom": torch.zeros(n, dtype=torch.int64),
             "volume": torch.tensor([volume], dtype=self.dtype)}
        return {k: v.to(self.device) for k, v in b.items()}, periodic

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        b, periodic = self.graph(self.atoms)
        fused = False if self.backend == "autograd" else self.backend
        e, f, s = evaluate(self.model, b, stress=periodic, fused=fused)
        self.results["energy"] = self.results["free_energy"] = float(e.detach()[0])
        self.results["forces"] = f.detach().double().cpu().numpy()
        if periodic:
            v = s.detach().double().cpu().numpy()[0]
            self.results["stress"] = np.array([v[0, 0], v[1, 1], v[2, 2], v[1, 2], v[0, 2], v[0, 1]])
        if "energies" in properties:
            self.results["energies"] = self.atomic_energies(b)

    @torch.no_grad()
    def atomic_energies(self, b):
        """Per-atom energies (eV) on the autograd path; they sum to the total energy."""
        net = self.model
        e = net(b["z"], b["i"], b["j"], b["d"]).double()
        if hasattr(net, "e0"):
            e = e + net.e0[b["z"]]
        return e.cpu().numpy()
