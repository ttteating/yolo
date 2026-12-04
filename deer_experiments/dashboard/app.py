"""Local experiment dashboard. Run: python dashboard/app.py"""
import argparse
import csv
import io
import json
import math
import statistics
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE = Path(__file__).resolve().parent
METRICS = ['map50-95', 'map50', 'precision', 'recall']


def normalize(rows):
    if not rows:
        raise ValueError('表格没有数据行。')
    required = ['实验模型', '场景'] + METRICS
    missing = [k for k in required if k not in rows[0]]
    if missing:
        raise ValueError('缺少列：' + '、'.join(missing))
    cleaned, warnings, seen = [], [], set()
    for index, raw in enumerate(rows, 2):
        row = {str(k).strip(): '' if v is None else str(v).strip() for k, v in raw.items() if k is not None}
        if not row.get('实验模型') or not row.get('场景'):
            raise ValueError(f'第 {index} 行缺少模型或场景。')
        for metric in METRICS:
            try:
                value = float(row[metric])
            except (ValueError, TypeError):
                raise ValueError(f'第 {index} 行 {metric} 不是数字。')
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'第 {index} 行 {metric} 必须在 0–1 范围内。')
            row[metric] = value
        identity = row.get('run_id') or row.get('original_run_dir') or row.get('run_dir')
        if identity and identity in seen:
            raise ValueError(f'第 {index} 行实验编号或来源路径重复，请先整理重复实验。')
        if identity:
            seen.add(identity)
        row['run_id'] = identity or f'import-row-{index}'
        # Without provenance groups, do not silently pool distinct recipes.
        if not row.get('group'):
            row['group'] = 'ungrouped-' + str(index)
        cleaned.append(row)
    if any(r['group'].startswith('ungrouped-') for r in cleaned):
        warnings.append('部分记录缺少配置分组 group，已逐条展示，不跨实验计算均值。')
    if any('selected' not in r for r in cleaned):
        warnings.append('缺少 selected 审计标记的记录可查看，但默认不纳入统计；请补充分组和审核标记。')
    return {'rows': cleaned, 'warnings': warnings}


def parse_data(data, name):
    if name.lower().endswith('.xlsx'):
        from openpyxl import load_workbook
        book = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        try:
            rows = []
            for sheet in book:
                values = iter(sheet.values)
                header = next(values, None)
                if not header or not any(header):
                    continue
                names = [str(v).strip() if v is not None else '' for v in header]
                rows.extend(dict(zip(names, row)) for row in values if any(v is not None for v in row))
        finally:
            book.close()
    elif name.lower().endswith('.csv'):
        try:
            text = data.decode('utf-8-sig')
        except UnicodeDecodeError:
            text = data.decode('gb18030')
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
    else:
        raise ValueError('请选择 .csv 或 .xlsx 文件。')
    return normalize(rows)


def summarize(rows, metric):
    groups = {}
    for row in rows:
        groups.setdefault(row['group'], []).append(row)
    output = []
    for group, items in groups.items():
        # Non-audited repeats cannot be represented as independent seed samples.
        seeds = [r.get('seed', '') for r in items]
        repeated = len(seeds) != len(set(seeds)) or '' in seeds
        values = [float(r[metric]) for r in items]
        best = max(items, key=lambda r: float(r[metric]))
        worst = min(items, key=lambda r: float(r[metric]))
        output.append({'group': group, '实验模型': items[0]['实验模型'], '场景': items[0]['场景'],
                       'optimizer': items[0].get('optimizer', ''), 'lr0': items[0].get('lr0', ''),
                       'requested_epochs': items[0].get('requested_epochs', ''),
                       'n_runs': len(items), 'seeds': ', '.join(seeds),
                       'mean': None if repeated else statistics.mean(values),
                       'std': statistics.stdev(values) if len(values) > 1 and not repeated else None,
                       'best': best[metric], 'worst': worst[metric],
                       'best_run_id': best['run_id'], 'worst_run_id': worst['run_id'],
                       'note': '种子缺失或重复，仅展示极值，不计算均值' if repeated else ''})
    for result in output:
        items = groups[result['group']]
        for name in METRICS:
            values = [float(r[name]) for r in items]
            result[name + '_mean'] = statistics.mean(values) if result['mean'] is not None else None
            result[name + '_std'] = statistics.stdev(values) if result['std'] is not None else None
    return sorted(output, key=lambda r: r['best'], reverse=True)


class Handler(BaseHTTPRequestHandler):
    def send(self, value, code=200, mime='application/json; charset=utf-8'):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() if not isinstance(value, bytes) else value
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            if self.path == '/api/data':
                self.send(parse_data((BASE / 'data/experiments.csv').read_bytes(), 'experiments.csv'))
            elif self.path == '/':
                self.send((BASE / 'index.html').read_bytes(), mime='text/html; charset=utf-8')
            else:
                self.send({'error': 'Not found'}, 404)
        except Exception as e:
            self.send({'error': str(e)}, 400)

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 15 * 1024 * 1024:
                raise ValueError('文件或请求必须小于 15 MB，且不能为空。')
            body = self.rfile.read(length)
            if self.path == '/api/upload':
                self.send(parse_data(body, self.headers.get('X-Filename', 'upload.csv')))
            elif self.path == '/api/summary':
                payload = json.loads(body)
                metric = payload['metric']
                if metric not in METRICS:
                    raise ValueError('不支持的统计指标。')
                self.send(summarize(normalize(payload['rows'])['rows'], metric))
            else:
                self.send({'error': 'Not found'}, 404)
        except Exception as e:
            self.send({'error': str(e)}, 400)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    args = parser.parse_args()
    if not (BASE / 'data/experiments.csv').exists():
        from prepare_data import prepare
        prepare()
    print(f'Open http://127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
