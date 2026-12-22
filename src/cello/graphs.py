"""Periodic full neighbor lists and packed batches of whole cells."""

import numpy as np
import torch
from vesin import NeighborList


def neighbors(pos, cell, cutoff, periodic=True):
    """Directed edges i -> j (sorted by i) with integer shifts; d = r_j - r_i + shift @ cell (FP64).
    periodic=False: no images (the cell is ignored, shifts are zero)."""
    nl = NeighborList(cutoff=cutoff, full_list=True, sorted=True)
    pos = np.ascontiguousarray(pos, dtype=np.float64)
    cell = np.ascontiguousarray(cell, dtype=np.float64)
    i, j, s, d = nl.compute(pos, cell, periodic, quantities="ijSD")
    rebuilt = pos[j] - pos[i] + s @ cell
    assert np.abs(rebuilt - d).max(initial=0) < 1e-9
    return i.astype(np.int64), j.astype(np.int64), s.astype(np.int64), rebuilt


def collate(structures, cutoff):
    """structures: iterable of (z [n] species indices, pos [n,3], cell [3,3]) in A."""
    z, pos, cells, i, j, shift, d, sizes, edges = [], [], [], [], [], [], [], [], []
    offset = 0
    for species, p, c in structures:
        p = np.asarray(p, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64).reshape(3, 3)
        a, b, s, v = neighbors(p, c, cutoff)
        z.append(np.asarray(species, dtype=np.int64))
        pos.append(p)
        cells.append(c)
        i.append(a + offset)
        j.append(b + offset)
        shift.append(s)
        d.append(v)
        sizes.append(len(p))
        edges.append(len(a))
        offset += len(p)
    frames = torch.arange(len(sizes))
    cell = torch.from_numpy(np.stack(cells))
    return {
        "z": torch.from_numpy(np.concatenate(z)),
        "atom": torch.repeat_interleave(frames, torch.tensor(sizes)),
        "ne": torch.tensor(sizes),
        "pos": torch.from_numpy(np.concatenate(pos)),
        "cell": cell,
        "volume": torch.linalg.det(cell).abs(),
        "i": torch.from_numpy(np.concatenate(i)),
        "j": torch.from_numpy(np.concatenate(j)),
        "shift": torch.from_numpy(np.concatenate(shift)),
        "d": torch.from_numpy(np.concatenate(d)),
        "edge_frame": torch.repeat_interleave(frames, torch.tensor(edges)),
    }
