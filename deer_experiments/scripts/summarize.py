"""Print and export reports from completed experiment runs without loading models."""

import argparse
import json
from pathlib import Path

from experiment_results import print_table, report_row, write_csv


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", default="runs", help="Run directory relative to the project root")
    args = parser.parse_args()
    project = (ROOT / args.project).resolve()
    rows = []
    for path in sorted(project.glob("*/summary.json")):
        try:
            metadata_path = path.parent / "experiment.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
            rows.append(report_row(json.loads(path.read_text(encoding="utf-8")), metadata))
        except (ValueError, KeyError) as exc:
            raise SystemExit(f"Invalid summary {path}: {exc}") from exc
    if not rows:
        print(f"No completed experiment summaries found in {project}")
        return
    output = project / "experiments_summary.csv"
    write_csv(output, rows)
    print_table(rows)
    print(f"\n{len(rows)} runs. Saved: {output}")


if __name__ == "__main__":
    main()
