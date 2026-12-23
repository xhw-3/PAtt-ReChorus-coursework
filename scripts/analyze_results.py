"""Recalculate saved-test metrics, aggregate seeds, and retain evidence."""
from pathlib import Path
import json
import re
import platform
import sys
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
SEEDS=[2026,2027,2028]
DATASETS=['Grocery_and_Gourmet_Food','MovieLens_1M']
MODELS=['SASRec','GRU4Rec','PAtt']


def category_map(dataset):
    if dataset=='Grocery_and_Gourmet_Food':
        meta=pd.read_csv(ROOT/'ReChorus/data'/dataset/'item_meta.csv',sep='\t')
        return {int(r.item_id):{str(r.i_category)} for r in meta.itertuples()}
    meta=pd.read_csv(ROOT/'ReChorus/data'/dataset/'genres.csv',sep='\t')
    return {int(r.item_id):set(r.genres.split('|')) for r in meta.itertuples()}


def verify_and_extend(record):
    with np.load(ROOT/'results'/(record['tag']+'_predictions.npz')) as z:
        scores,candidates=z['scores'],z['candidates']
    assert np.isfinite(scores).all() and scores.shape==candidates.shape
    rank=(scores>=scores[:,0,None]).sum(1)
    for k in [5,10,20]:
        assert abs(float((rank<=k).mean())-record['test'][f'HR@{k}'])<1e-12
        assert abs(float(((rank<=k)/np.log2(rank+1)).mean())-record['test'][f'NDCG@{k}'])<1e-12
    # Stable deterministic tie handling here is separate from the pessimistic
    # ground-truth rank used for HR/NDCG above.
    idx=np.argsort(-scores,axis=1,kind='stable')[:,:10]
    recommended=np.take_along_axis(candidates,idx,axis=1)
    mapping=category_map(record['dataset'])
    category_counts=[]
    distinct_item_counts=[]
    for row in recommended:
        unique=set(map(int,row))
        distinct_item_counts.append(len(unique))
        category_counts.append(len(set().union(*(mapping[i] for i in unique))))
    log=(ROOT/'results'/(record['tag']+'.log')).read_text(encoding='utf8')
    best=re.search(r'Best Iter\(dev\)=\s*(\d+)',log)
    epochs=re.findall(r'^Epoch\s+(\d+)\s+loss=',log,re.MULTILINE)
    record['best_epoch']=int(best.group(1))
    record['epochs_run']=int(epochs[-1])
    record['candidate_category_count@10']=float(np.mean(category_counts))
    record['candidate_unique_items@10']=float(np.mean(distinct_item_counts))
    record['candidate_catalog_coverage@10']=len(np.unique(recommended))/len(mapping)
    return record


def main():
    records=[]
    for dataset in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                tag=f'{dataset}__{model}{"_patt" if model=="PAtt" else ""}__seed{seed}'
                record=json.loads((ROOT/'results'/(tag+'.json')).read_text(encoding='utf8'))
                assert 'test' in record, f'Run not completed: {tag}'
                records.append(verify_and_extend(record))
    ablations=[]
    for dataset in DATASETS:
        for seed in SEEDS:
            tag=f'{dataset}__PAtt_dot__seed{seed}'
            record=verify_and_extend(json.loads((ROOT/'results'/(tag+'.json')).read_text(encoding='utf8')))
            with np.load(ROOT/'results'/(tag+'_predictions.npz')) as dot, np.load(
                    ROOT/'results'/(tag.replace('_dot__','_patt__')+'_predictions.npz')) as patt:
                for key in ('users','candidates'):
                    np.testing.assert_array_equal(dot[key],patt[key])
            ablations.append(record)
    rows=[]
    for dataset in DATASETS:
        for model in MODELS:
            runs=[r for r in records if r['dataset']==dataset and r['model']==model]
            row={'dataset':dataset,'model':model,'seeds':len(runs),'parameters':runs[0]['parameters']}
            for metric in ['HR@5','NDCG@5','HR@10','NDCG@10','HR@20','NDCG@20']:
                values=[r['test'][metric] for r in runs]
                row[metric+'_mean']=float(np.mean(values))
                row[metric+'_std']=float(np.std(values,ddof=1))
            for metric in ['candidate_category_count@10','candidate_unique_items@10','candidate_catalog_coverage@10','seconds']:
                row[metric+'_mean']=float(np.mean([r[metric] for r in runs]))
            row['best_epochs']=[r['best_epoch'] for r in runs]
            rows.append(row)
    summary={'records':records,'aggregate':rows,'ablations':ablations,'environment':{'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'pandas':pd.__version__,'platform':platform.platform(),'cuda_available':torch.cuda.is_available()},'metric_verification':'All metrics recomputed from saved scores and matched within 1e-12.'}
    previous=ROOT/'results/summary.json'
    if previous.exists():
        old=json.loads(previous.read_text(encoding='utf8'))
        if old.get('records')==records:
            summary['additional_environment']=old.get('additional_environment',summary['environment'])
            summary['additional_tags']=old.get('additional_tags',[r['tag'] for r in ablations if r not in old['ablations']])
            summary['environment']=old['environment']
    (ROOT/'results/summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    pd.DataFrame(rows).to_csv(ROOT/'results/summary.csv',index=False)
    print(pd.DataFrame(rows)[['dataset','model','HR@10_mean','NDCG@10_mean','NDCG@10_std']].to_string(index=False))
    from check_metrics import check
    check(export=True)
    print(summary['metric_verification'])


if __name__=='__main__':
    main()
