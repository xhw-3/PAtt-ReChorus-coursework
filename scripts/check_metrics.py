"""Export anonymous rank histograms locally or verify the release offline."""
from pathlib import Path
import json
import math
import statistics
import argparse

ROOT = Path(__file__).resolve().parents[1] / 'results'


def load(name):
    return json.loads((ROOT / name).read_text(encoding='utf8'))


def check(export=False):
    summary = load('summary.json')
    runs = summary['records'] + summary['ablations']
    counts = {} if export else load('rank_counts.json')
    for run in runs:
        tag = run['tag']
        raw = load(tag+'.json')
        log = (ROOT/(tag+'.log')).read_text(encoding='utf8')
        logged = [json.loads(line[7:]) for line in log.splitlines() if line.startswith('RESULT ')]
        if logged != [raw] or raw['test'] != run['test']:
            raise ValueError(tag)
        if export:
            import numpy as np
            with np.load(ROOT/(tag+'_predictions.npz')) as saved:
                scores = saved['scores']
                ranks = (scores >= scores[:, :1]).sum(1)
                counts[tag] = np.bincount(ranks, minlength=101)[1:].tolist()
        hist = counts[tag]
        n = sum(hist)
        if len(hist) != 100 or n != raw['n_test'] or min(hist) < 0:
            raise ValueError(tag)
        for k in (5, 10, 20):
            for key, value in [('HR', sum(hist[:k])), ('NDCG', sum(
                    c/math.log2(i+2) for i,c in enumerate(hist[:k])))]:
                if abs(value/n - raw['test'][f'{key}@{k}']) > 1e-12:
                    raise ValueError((tag,key,k))
    for row in summary['aggregate']:
        group = [r for r in summary['records'] if all(r[k] == row[k] for k in ('dataset','model'))]
        for metric in group[0]['test']:
            values = [r['test'][metric] for r in group]
            for suffix, func in [('mean',statistics.mean),('std',statistics.stdev)]:
                if abs(func(values)-row[metric+'_'+suffix]) > 1e-12:
                    raise ValueError(metric)
    if export:
        (ROOT/'rank_counts.json').write_text(json.dumps(counts,indent=2),encoding='utf8')
    print('Verified logs, rank counts and six metrics per run:',len(runs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--export',action='store_true')
    check(parser.parse_args().export)
