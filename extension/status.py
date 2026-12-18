"""Rebuild study_status.md from every pod's synced results (run on the PC).

    python extension/status.py                       # -> extension_results/final/study_status.md
    python extension/status.py --pod pod1            # only one pod's rows

The pod writes its own copy after every job (pods/<pod>/study_status.md). This one merges all
pods, so it is the one to read when several pods share the work.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ad import status  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="extension_results/final")
    p.add_argument("--pod", nargs="*", default=None)
    args = p.parse_args()
    target = Path(args.out) / "study_status.md"
    status.write(args.out, target, scope="all pods" if not args.pod else "pods " + ", ".join(args.pod), pods=args.pod)
    print(f"written: {target}")


if __name__ == "__main__":
    main()
