"""Run actual ReChorus Reader/Dataset/Runner with narrowly imported models."""
from pathlib import Path
import argparse
import importlib
import json
import logging
import os
import platform
import random
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'ReChorus/src'))
from helpers.SeqReader import SeqReader
from helpers.BaseRunner import BaseRunner


def run_one(dataset, model_name, seed, epochs, threads, mode='patt'):
    for folder in ('results', 'checkpoints'):
        (ROOT/folder).mkdir(exist_ok=True)
    torch.set_num_threads(threads)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cls = getattr(importlib.import_module('models.sequential.'+model_name), model_name)
    tag = f'{dataset}__{model_name}{"_"+mode if model_name=="PAtt" else ""}__seed{seed}'
    log = ROOT/'results'/(tag+'.log')
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
        h.close()
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(log, mode='w', encoding='utf8'), logging.StreamHandler(sys.stdout)], format='%(message)s')
    p = argparse.ArgumentParser()
    p = SeqReader.parse_data_args(p)
    p = BaseRunner.parse_runner_args(p)
    p = cls.parse_model_args(p)
    args = p.parse_args([])
    args.path = str(ROOT/'ReChorus/data')
    args.dataset, args.device, args.train = dataset, torch.device('cpu'), 1
    args.epoch, args.early_stop = epochs, 5
    args.history_max, args.emb_size = 10, 64
    args.dropout, args.lr, args.l2 = 0.2, 0.001, 0.00001
    args.batch_size, args.eval_batch_size, args.num_workers = 512, 512, 0
    args.topk, args.metric, args.main_metric = '5,10,20', 'HR,NDCG', 'NDCG@10'
    args.buffer, args.test_all = 1, 0
    args.num_heads = 1
    args.attention_mode = mode
    args.model_path = str(ROOT/'checkpoints'/(tag+'.pt'))
    args.log_file = str(log)
    logging.info('CONFIG '+json.dumps(vars(args), default=str))
    started = time.perf_counter()
    corpus = SeqReader(args)
    model = cls(args, corpus).to(args.device)
    data = {phase: cls.Dataset(model, corpus, phase) for phase in ['train','dev','test']}
    for d in data.values():
        d.prepare()
    runner = BaseRunner(args)
    runner.train(data)
    dev = runner.evaluate(data['dev'], [5,10,20], ['HR','NDCG'])
    test = runner.evaluate(data['test'], [5,10,20], ['HR','NDCG'])
    scores = runner.predict(data['test'])
    # Store scores and candidates for independent metric verification and
    # clearly labelled candidate-conditioned coverage analysis.
    candidates = np.stack([data['test'][i]['item_id'] for i in range(len(data['test']))])
    users = np.array([data['test'][i]['user_id'] for i in range(len(data['test']))])
    np.savez_compressed(ROOT/'results'/(tag+'_predictions.npz'), scores=scores, candidates=candidates, users=users)
    result = {'tag': tag, 'dataset': dataset, 'model': model_name, 'attention_mode': mode if model_name=='PAtt' else None, 'seed': seed, 'epochs_budget': epochs, 'parameters': model.count_variables(), 'seconds': time.perf_counter()-started, 'dev': dev, 'test': test, 'n_train_sequences': len(data['train']), 'n_test': len(data['test']), 'config': vars(args)}
    path = ROOT/'results'/(tag+'.json')
    path.write_text(json.dumps(result, default=str, indent=2), encoding='utf8')
    logging.info('RESULT '+json.dumps(result, default=str))
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['Grocery_and_Gourmet_Food','MovieLens_1M'])
    p.add_argument('--models', nargs='+', default=['SASRec','GRU4Rec','PAtt'])
    p.add_argument('--seeds', nargs='+', type=int, default=[2026,2027,2028])
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--mode', default='patt', choices=['patt','dot','uniform'])
    args=p.parse_args()
    for dataset in args.datasets:
        for model in args.models:
            for seed in args.seeds:
                tag=f'{dataset}__{model}{"_"+args.mode if model=="PAtt" else ""}__seed{seed}'
                existing=ROOT/'results'/(tag+'.json')
                if existing.exists():
                    previous=json.loads(existing.read_text(encoding='utf8'))
                    if 'test' not in previous:
                        raise RuntimeError(f'Incomplete or running experiment: {existing}. Check its log and back up the stale result before retrying.')
                    if previous['epochs_budget'] != args.epochs or not all(
                        path.is_file() for path in [ROOT/'checkpoints'/(tag+'.pt'), ROOT/'results'/(tag+'.log'),
                                                    ROOT/'results'/(tag+'_predictions.npz')]):
                        raise RuntimeError(f'Budget mismatch or missing files for {tag}. Back up previous files before retraining.')
                    print('Already completed:',tag,flush=True)
                    continue
                run_one(dataset,model,seed,args.epochs,args.threads,args.mode)
