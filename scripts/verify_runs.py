"""Read-only replay of all saved test runs, including candidate and metric checks."""
from argparse import Namespace
import hashlib
import importlib
import json
import numpy as np
import torch
from run_experiments import ROOT, SeqReader, BaseRunner
from analyze_results import verify_and_extend, DATASETS


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    torch.set_num_threads(2)
    results = ROOT / 'results'
    summary = read(results / 'summary.json')
    for dataset in DATASETS:
        for phase, digest in read(results / 'data_audit.json')[dataset]['sha256'].items():
            path = ROOT / 'ReChorus/data' / dataset / (phase + '.csv')
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, path
        corpus = None
        for record in summary['records'] + summary['ablations']:
            if record['dataset'] != dataset:
                continue
            tag = record['tag']
            assert verify_and_extend(read(results / (tag+'.json'))) == record, tag
            args = Namespace(**record['config'])
            args.path = str(ROOT / 'ReChorus/data')
            args.device = torch.device('cpu')
            args.buffer = 0
            if corpus is None:
                corpus = SeqReader(args)
            name = record['model']
            cls = getattr(importlib.import_module('models.sequential.'+name), name)
            model = cls(args, corpus)
            model.load_state_dict(torch.load(ROOT/'checkpoints'/(tag+'.pt'), map_location='cpu', weights_only=True))
            model.eval()
            data = cls.Dataset(model, corpus, 'test')
            with np.load(results/(tag+'_predictions.npz')) as saved:
                np.testing.assert_array_equal(saved['users'], data.data['user_id'])
                np.testing.assert_array_equal(saved['candidates'], np.stack([data[i]['item_id'] for i in range(len(data))]))
                scores = BaseRunner(args).predict(data)
                np.testing.assert_allclose(scores, saved['scores'], atol=2e-5, rtol=1e-5)
                rank = (scores >= scores[:, :1]).sum(1)
                for k in (5, 10, 20):
                    np.testing.assert_allclose([(rank<=k).mean(), ((rank<=k)/np.log2(rank+1)).mean()],
                        [record['test'][f'HR@{k}'], record['test'][f'NDCG@{k}']], atol=1e-12, rtol=0)
            print('PASS', tag, flush=True)


if __name__ == '__main__':
    main()
