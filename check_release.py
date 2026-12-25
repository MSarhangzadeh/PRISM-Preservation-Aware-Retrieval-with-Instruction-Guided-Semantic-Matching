"""Check the paper configuration and parser using only the Python standard library."""
from pathlib import Path
import hashlib
import json
import runpy
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "src"))
if not __debug__:
    raise RuntimeError("Run without Python optimisation so test assertions are enabled.")
config = json.loads((root / "configs/prism_v3_frozen.json").read_text(encoding="utf-8"))
for name, digest in config["sha256"].items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
        raise ValueError(f"Frozen file differs: {name}")
tests = runpy.run_path(str(root / "tests/test_intent.py"))
checks = [f for name, f in tests.items() if name.startswith("test_") and callable(f)]
if not checks:
    raise RuntimeError("No parser tests found")
for check in checks:
    check()
print(f"{len(config['sha256'])} frozen file checks and {len(checks)} parser tests passed.")
