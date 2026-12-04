import csv
import io
import unittest
from pathlib import Path

from app import normalize, parse_data, summarize

BASE = Path(__file__).parent


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.rows = parse_data((BASE / 'data/experiments.csv').read_bytes(), 'data.csv')['rows']

    def test_statistics_match_audit(self):
        selected = [r for r in self.rows if r['selected'] == 'True']
        self.assertEqual(len(self.rows), 59)
        self.assertEqual(len(selected), 53)
        with (BASE.parent / 'reports/current_audit/seed_statistics.csv').open(encoding='utf-8-sig', newline='') as f:
            expected = {r['group']: r for r in csv.DictReader(f)}
        for metric in ['precision', 'recall', 'map50', 'map50-95']:
            actual = summarize(selected, metric)
            self.assertEqual(len(actual), len(expected))
            for group in actual:
                ref = expected[group['group']]
                self.assertAlmostEqual(group['mean'], float(ref[metric + '_mean']))
                if ref[metric + '_std']:
                    self.assertAlmostEqual(group['std'], float(ref[metric + '_std']))
                else:
                    self.assertIsNone(group['std'])

    def test_repeated_seed_has_no_mean(self):
        row = self.rows[0]
        result = summarize([row, dict(row)], 'map50')[0]
        self.assertIsNone(result['mean'])
        self.assertIsNone(result['std'])

    def test_bad_metric_rejected(self):
        for value in ['NaN', 'Infinity', '95', '']:
            with self.assertRaises(ValueError):
                normalize([{**self.rows[0], 'map50': value}])

    def test_duplicate_identity_rejected(self):
        with self.assertRaises(ValueError):
            normalize([self.rows[0], self.rows[0]])

    def test_untrusted_groups_not_pooled(self):
        rows = [dict(r) for r in self.rows[:2]]
        for row in rows:
            del row['group']
        result = normalize(rows)
        self.assertTrue(result['warnings'])
        self.assertNotEqual(result['rows'][0]['group'], result['rows'][1]['group'])

    def test_excel_import(self):
        from openpyxl import Workbook
        book = Workbook()
        headers = list(self.rows[0])
        book.active.append(headers)
        book.active.append([self.rows[0][k] for k in headers])
        book.create_sheet('Empty')
        buffer = io.BytesIO()
        book.save(buffer)
        result = parse_data(buffer.getvalue(), 'example.xlsx')
        self.assertEqual(len(result['rows']), 1)
        self.assertEqual(result['rows'][0]['map50'], self.rows[0]['map50'])


if __name__ == '__main__':
    unittest.main()
