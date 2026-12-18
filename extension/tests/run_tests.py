"""Run every test without pytest:  python extension/tests/run_tests.py [name filter]

The files are also valid pytest files (functions named test_*), if pytest is installed.
"""

import importlib.util
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""
    failed, passed = [], 0
    for path in sorted(HERE.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            if pattern and pattern not in f"{path.stem}.{name}":
                continue
            t0 = time.perf_counter()
            try:
                getattr(mod, name)()
                passed += 1
                print(f"PASS  {path.stem}.{name}  ({time.perf_counter() - t0:.1f} s)", flush=True)
            except Exception:
                failed.append(f"{path.stem}.{name}")
                print(f"FAIL  {path.stem}.{name}\n{traceback.format_exc()}", flush=True)
    print(f"\n{passed} passed, {len(failed)} failed")
    if failed:
        print("failed: " + ", ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
