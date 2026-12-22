import json
from pathlib import Path

import numpy as np
import pytest
import torch
from ase.io import read

import cello

DATA = Path(__file__).parent / "data"
torch.set_num_threads(4)


def rotation(seed, reflect=False):
    g = np.random.default_rng(seed)
    q, r = np.linalg.qr(g.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    if reflect:
        q = q @ np.diag([1.0, 1.0, -1.0])
    return q


@pytest.fixture(scope="session")
def model64():
    return cello.load("CELLO-Mezzo-OAM", "cpu", torch.float64)


@pytest.fixture(scope="session")
def structures():
    return read(DATA / "structures.extxyz", index=":", format="extxyz")


@pytest.fixture(scope="session")
def reference():
    return json.loads((DATA / "reference.json").read_text())


def by_name(frames, name):
    return next(a for a in frames if a.info["name"] == name).copy()
