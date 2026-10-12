"""
MoonX Studio Root Launcher.
Allows launching MoonX Studio directly via:
    python moonx_studio.py
"""

import sys
import subprocess
from pathlib import Path

_current = Path(__file__).resolve().parent
_repo_root = _current.parent

if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))
if str(_current) not in sys.path:
    sys.path.insert(0, str(_current))

if __name__ == "__main__":
    target = _current / "app" / "moonx_studio.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(target)]
    print(f"\n[MoonX] Launching MoonX Studio from {target}...\n")
    subprocess.run(cmd)
