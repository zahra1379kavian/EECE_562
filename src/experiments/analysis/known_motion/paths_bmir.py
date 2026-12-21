"""Local BMIR experiments, published tables and external lab resources."""
from hashlib import sha256
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PAPER_DIR = Path(os.environ.get("BMIR_PAPER_DIR", REPO / "manuscript")).expanduser().resolve()
TABLES = Path(os.environ.get("BMIR_TABLES", REPO / "results/known_motion")).expanduser().resolve()
PROJECT = Path(os.environ.get("FALL_PROJECT", Path.home() / "fall_project")).expanduser().resolve()
SENSORS = PROJECT / "reconstruct_sensors_by_camera"
COURSE = HERE.parents[1]
BIO = COURSE / "biomechanical"
STEPS = COURSE / "alltracker/steps34"
CACHE = BIO / "results/known_motion"
VENDOR = SENSORS / "Code/GVHMR_WIMUSim/dependencies/vendor/GVHMR"
BODY = VENDOR / "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()
