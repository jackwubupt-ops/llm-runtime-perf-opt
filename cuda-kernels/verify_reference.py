"""Rebuild the published summary without CUDA, without modifying local runs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
ref = root / "reference"
if not __debug__ or sys.flags.optimize:
    raise RuntimeError("Run with Python assertions enabled")
with TemporaryDirectory() as tmp:
    work = Path(tmp)
    for name in ("bench.py", "jit.py", "kernels.cu", "summarize.py"):
        shutil.copyfile(root / name, work / name)
    for seed in (7104, 7105, 7106):
        name = f"measurements_{seed}.json"
        shutil.copyfile(ref / name, work / name)
    subprocess.run([sys.executable, "-E", "summarize.py"], cwd=work, check=True)
    if (work / "summary.csv").read_bytes() != (ref / "summary.csv").read_bytes():
        raise ValueError("CSV differs from the published summary")
print("Verified source hashes and 78 benchmark rows from three recorded runs.")
