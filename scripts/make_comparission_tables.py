import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.comparison_tables import make_all 


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the Task 2 comparison tables")
    parser.add_argument("--base-dir", default=str(REPO_ROOT))
    parser.add_argument("--metrics-dir", default="results/metrics")
    parser.add_argument("--out-dir", default="results/tables")
    parser.add_argument("--only", nargs="*", default=None, help="run names or prefixes to include")
    args = parser.parse_args(argv)

    base = Path(args.base_dir)
    try:
        saved = make_all(base / args.metrics_dir, base / args.out_dir, args.only)
    except ValueError as err:
        sys.exit(str(err))

    print(saved["markdown"].read_text(encoding="utf-8").split("## Recall per emotion")[0])
    for path in saved.values():
        print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
