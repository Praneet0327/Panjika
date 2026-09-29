"""
MoonX CLI Root Launcher.
Allows executing registration directly via:
    python register.py --input "<path_to_lunar_product_pair>"
"""

import os
import sys
from pathlib import Path

# Constrain OpenBLAS/OMP thread pools on Windows to prevent memory allocation exhaustion
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

_current = Path(__file__).resolve().parent
_repo_root = _current.parent

if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from MoonX.tools.register_any_pair import main

if __name__ == "__main__":
    main()
