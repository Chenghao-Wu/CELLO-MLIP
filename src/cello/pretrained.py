"""Released CELLO models shipped with the package."""

import hashlib
from importlib import resources
from pathlib import Path

MODELS = {
    "CELLO-Mezzo-OAM": {
        "file": "CELLO-Mezzo-OAM.pt",
        "sha256": "e965860f7736c6d5376aecc799046b55fa12fe72e90c19e0b5dc3e6d34abde49",
        "parameters": 276_897,
        "description": "277k-parameter universal potential for 89 elements (H to Pu without Po, At, Rn, Fr, Ra), "
                       "trained on OMat24 + sAlex + MPtrj and fine-tuned on MPtrj + sAlex; PBE / PBE+U energies "
                       "on the MPtrj scale.",
    },
}


def available_models():
    """Names of the released models."""
    return list(MODELS)


def model_path(name, verify=True):
    """Path of a released model file (inside the installed package)."""
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; released models: {', '.join(MODELS)}")
    entry = MODELS[name]
    path = Path(str(resources.files("cello") / "weights" / entry["file"]))
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing from the installation")
    if verify:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise RuntimeError(f"{path} has sha256 {digest}, expected {entry['sha256']}")
    return path
