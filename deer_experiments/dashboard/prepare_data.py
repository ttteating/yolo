"""Build one portable CSV from the existing audited experiment inventory."""
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare():
    source = ROOT / 'reports/current_audit/all_runs.csv'
    with source.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames)
        rows = list(reader)
    for row in rows:
        identity = row.get('original_run_dir') or row['run_dir']
        row['run_id'] = hashlib.sha256(identity.encode()).hexdigest()[:16]
        row['metric_source'] = 'validation at best mAP50-95 epoch'
        row['metric_scale'] = '0-1'
    target = Path(__file__).parent / 'data/experiments.csv'
    target.parent.mkdir(exist_ok=True)
    with target.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['run_id'] + fields + ['metric_source', 'metric_scale'])
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} records -> {target}')
    return target


if __name__ == '__main__':
    prepare()
