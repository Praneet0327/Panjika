"""
Panjika Studio Root Launcher.
Allows launching Panjika Studio directly via:
    python panjika_studio.py
"""

import sys
import subprocess
from pathlib import Path

_current = Path(__file__).resolve().parent

if str(_current) not in sys.path:
    sys.path.insert(0, str(_current))

if __name__ == "__main__":
    target = _current / "app" / "panjika_studio.py"
    cmd = [sys.executable, "-m", "streamlit", "run", str(target)]
    print(f"\n[Panjika] Launching Panjika Studio from {target}...\n")
    subprocess.run(cmd)
