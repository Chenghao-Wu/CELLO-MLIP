"""Energy, forces and tensile-positive stress from a model of edge vectors.

Production path: differentiate the total energy once with respect to the directed
edge vectors d_e = r_j - r_i + shift_e @ cell. Then F_i = sum_{e: i(e)=i} g_e -
sum_{e: j(e)=i} g_e and W_ab = sum_e g_e,a d_e,b = dE/d(strain_ab), sigma = W / V.
create_graph=True keeps the mixed parameter derivatives needed for training.

Reference path: rebuild every d_e from positions and a strain tensor inside the graph
and differentiate with respect to both. Used only in tests.
"""

import torch


def edge_vectors(pos, cell, i, j, shift, edge_frame, strain=None):
    """d_e = r_j - r_i + shift_e @ cell. Straining positions and lattice rows by
    x -> (I + strain) x maps every d_e to (I + strain[frame]) d_e."""
    d = pos[j] - pos[i] + torch.einsum("ea,eab->eb", shift.to(pos), cell[edge_frame])
    if strain is None:
        return d
    eye = torch.eye(3, dtype=pos.dtype, device=pos.device)
    return torch.einsum("eab,eb->ea", eye + strain[edge_frame], d)


def totals(e_atom, atom_frame, frames):
    return e_atom.new_zeros(frames).index_add(0, atom_frame, e_atom)


def frame_energy(model, z, e_atom, batch):
    """Frame totals; FP64 with per-element reference energies when the model has e0."""
    frames = len(batch["ne"])
    if not hasattr(model, "e0"):
        return totals(e_atom, batch["atom"], frames)
    return totals(e_atom.double() + model.e0[z], batch["atom"], frames)


def evaluate(model, batch, train=False, stress=False, d=None, fused=False):
    """Return (E [B], F [N,3], sigma [B,3,3] or None) for one packed batch.

    batch needs z, i, j, d (or pos/cell/shift), atom (frame of each atom), ne and,
    for stress, edge_frame and volume. Empty edge lists give zero forces.
    fused=True (or "torch") uses the bounded-memory inference operators of cello.fused,
    fused="triton" the GPU kernels of cello.kernels (CUDA, edges sorted by i, every edge with its
    reverse); neither supports training.
    """
    z, i, j = batch["z"], batch["i"], batch["j"]
    if d is None:
        d = batch["d"]
    d = d.detach().requires_grad_()
    if fused:
        from .fused import atomic_energies

        e_atom = atomic_energies(model, z, i, j, d, fused if isinstance(fused, str) else "torch", batch.get("rowptr"))
    else:
        e_atom = model(z, i, j, d)
    energy = frame_energy(model, z, e_atom, batch)
    (g,) = torch.autograd.grad(
        energy.sum(), d, create_graph=train, allow_unused=True, materialize_grads=True
    )
    forces = g.new_zeros(len(z), 3).index_add(0, i, g).index_add(0, j, -g)
    sigma = None
    if stress:
        w = g[:, :, None] * d[:, None, :]
        sigma = w.new_zeros(len(batch["ne"]), 3, 3).index_add(0, batch["edge_frame"], w)
        sigma = sigma / batch["volume"][:, None, None]
    return energy, forces, sigma


def reference(model, batch, strain=None):
    """FP64 test path: E(positions, strain), with F = -dE/dr and sigma = dE/dstrain / V."""
    pos = batch["pos"].detach().requires_grad_()
    if strain is None:
        strain = pos.new_zeros(len(batch["ne"]), 3, 3)
    strain = strain.detach().requires_grad_()
    d = edge_vectors(
        pos, batch["cell"], batch["i"], batch["j"], batch["shift"], batch["edge_frame"], strain
    )
    e_atom = model(batch["z"], batch["i"], batch["j"], d)
    energy = frame_energy(model, batch["z"], e_atom, batch)
    gp, gs = torch.autograd.grad(energy.sum(), (pos, strain), materialize_grads=True)
    return energy, -gp, gs / batch["volume"][:, None, None]
