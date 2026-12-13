"""ClaimSense: multimodal, multi-agent auto-insurance claim triage."""
import os as _os

# torch, lightgbm and scikit-learn each ship an OpenMP runtime on macOS; with several loaded in one
# process a multi-threaded OpenMP default can crash. Harmless on Linux/Colab. Set before they import.
if _os.uname().sysname == "Darwin":
    _os.environ.setdefault("OMP_NUM_THREADS", "1")

__version__ = "1.0.0"
