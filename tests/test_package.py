"""Checks for portable indicator-level reproduction without altering source data."""
from pathlib import Path
import ast
import csv
import json
import shutil
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from validate_inputs import input_checks


class PackageTests(unittest.TestCase):
    def test_bundled_inputs(self):
        self.assertFalse([c for c in input_checks(ROOT) if not c['pass']])

    def test_only_component_data_and_boundaries(self):
        self.assertEqual(len(list((ROOT / 'data/clean_panel').rglob('*.csv'))), 8)
        self.assertEqual(len(list((ROOT / 'data/geo').glob('*.geojson'))), 2)
        prohibited = {'.xlsx', '.xls', '.nc', '.zip', '.tex', '.bib', '.sty', '.cls', '.bst', '.pdf', '.docx'}
        for path in ROOT.rglob('*'):
            if path.is_file():
                self.assertNotIn(path.suffix.lower(), prohibited, str(path))
        self.assertEqual(sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob('*.md')), ['README.md'])
        self.assertFalse((ROOT / 'results/reproduction_status.json').exists())

    def test_metadata_table_shapes(self):
        tables = json.loads((ROOT / 'config/descriptive_tables.json').read_text())
        self.assertEqual({k:len(v['rows']) for k,v in tables.items()}, {'Table_S1':18,'Table_S2':20,'Table_S3':5})
        numbers = json.loads((ROOT / 'config/paper_numbers.json').read_text())
        self.assertEqual({k:len(v) for k,v in numbers.items()}, {'S4':5,'S5':24,'S6':3,'S7':2})

    def test_python_sources_are_portable(self):
        for path in (ROOT / 'src').glob('*.py'):
            source = path.read_text(encoding='utf-8-sig')
            ast.parse(source, filename=str(path))
            self.assertNotIn('/Users/', source, path.name)
            self.assertNotIn('legacy_bridge', source, path.name)
            self.assertNotIn('source_workbooks', source, path.name)
        for path in ROOT.rglob('*'):
            self.assertFalse(path.is_symlink(), str(path))

    def test_numeric_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            shutil.copytree(ROOT / 'data', target / 'data')
            shutil.copytree(ROOT / 'config', target / 'config')
            rel = 'data/clean_panel/cn_data/economic_clean.csv'
            path = target / rel
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                header, rows = reader.fieldnames, list(reader)
            rows[0]['lnGDPpc'] = str(float(rows[0]['lnGDPpc']) + 0.01)
            with path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=header)
                writer.writeheader()
                writer.writerows(rows)
            checks = input_checks(target)
            self.assertFalse(next(c['pass'] for c in checks if c['check'] == 'input_bytes_' + rel))

    def test_duplicate_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            shutil.copytree(ROOT / 'data', target / 'data')
            (target / 'config').mkdir()
            shutil.copy2(ROOT / 'config/input_contract.json', target / 'config/input_contract.json')
            rel = 'data/clean_panel/cn_data/economic_clean.csv'
            path = target / rel
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                header, rows = reader.fieldnames, list(reader)
            rows[0]['Province'], rows[0]['Year'] = rows[1]['Province'], rows[1]['Year']
            with path.open('w', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=header)
                writer.writeheader()
                writer.writerows(rows)
            checks = input_checks(target, check_hashes=False)
            self.assertFalse(next(c['pass'] for c in checks if c['check'] == 'input_keys_' + rel))


if __name__ == '__main__':
    unittest.main()
