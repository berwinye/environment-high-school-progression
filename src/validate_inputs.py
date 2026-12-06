"""Validate the exact indicator panels without inventing upstream raw-source checks."""
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_checks(root=ROOT, check_hashes=True):
    root = Path(root)
    contract = json.loads((root / 'config/input_contract.json').read_text())
    checks = []
    def check(name, ok, **details):
        checks.append({'check': name, 'pass': bool(ok), **details})
    panels = contract['panels']
    check('eight_analysis_ready_input_panels', len(panels) == 8)
    numeric_fields = 0
    for spec in panels:
        rel = spec['file']
        path = root / rel
        safe = path.resolve().is_relative_to(root.resolve()) and path.is_file()
        check('input_exists_' + rel, safe)
        if not safe:
            continue
        if check_hashes:
            check('input_bytes_' + rel, sha(path) == spec['sha256'])
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            header, rows = reader.fieldnames, list(reader)
        schema_ok = header == spec['columns']
        check('input_schema_' + rel, schema_ok)
        if not schema_ok:
            continue
        region = spec['region_column']
        numeric = [c for c in header if c not in [region, 'Year']]
        numeric_fields += len(numeric)
        try:
            keys = [(row[region], int(row['Year'])) for row in rows]
            check('input_keys_' + rel, len(keys) == len(set(keys)) and all(key[0] for key in keys))
            observed = {'rows': len(rows), 'regions': len({key[0] for key in keys}),
                        'year_min': min(key[1] for key in keys), 'year_max': max(key[1] for key in keys)}
            check('input_coverage_' + rel, all(observed[k] == spec[k] for k in observed), **observed)
            missing = {column: sum(row[column] in ['', 'nan', 'NaN'] for row in rows) for column in numeric}
            check('input_missing_positions_' + rel,
                  missing == spec['missing_by_field'] and (not check_hashes or sha(path) == spec['sha256']))
            finite = all(math.isfinite(float(row[column])) for row in rows for column in numeric
                         if row[column] not in ['', 'nan', 'NaN'])
            check('input_numeric_values_' + rel, finite)
        except (ValueError, TypeError, KeyError) as error:
            check('input_parse_' + rel, False, error=str(error))
    check('all_41_retained_numeric_fields', numeric_fields == 41, numeric_fields=numeric_fields)
    if check_hashes:
        manifest = json.loads((root / 'config/integrity_manifest.json').read_text())
        for rel, digest in manifest.items():
            path = root / rel
            safe = path.resolve().is_relative_to(root.resolve()) and path.is_file()
            check('frozen_input_' + rel, safe and sha(path) == digest)
    return checks


def main():
    checks = input_checks()
    failed = [item for item in checks if not item['pass']]
    print(json.dumps({'input_checks_passed': not failed, 'checks': len(checks), 'failures': failed},
                     ensure_ascii=False), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
