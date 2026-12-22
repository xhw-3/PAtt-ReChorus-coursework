"""Check fixed splits, chronology, negative candidates, and data fingerprints."""
from pathlib import Path
import ast
import hashlib
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
audit={}
for name in ['Grocery_and_Gourmet_Food','MovieLens_1M']:
    directory=ROOT/'ReChorus/data'/name
    frames={p:pd.read_csv(directory/(p+'.csv'),sep='\t') for p in ['train','dev','test']}
    train,dev,test=[frames[p] for p in ['train','dev','test']]
    all_df=pd.concat(list(frames.values()))
    assert all_df[['user_id','item_id']].min().min()>=1
    assert not all_df.duplicated(['user_id','item_id','time']).any(), 'Duplicate interaction key would multiply SeqReader joins'
    assert dev.user_id.is_unique and test.user_id.is_unique
    assert set(dev.user_id)==set(test.user_id)==set(train.user_id)
    last_train=train.groupby('user_id').time.max()
    valid_time=dev.set_index('user_id').time.sort_index()
    test_time=test.set_index('user_id').time.sort_index()
    assert (last_train<=valid_time).all() and (valid_time<=test_time).all()
    clicked=all_df.groupby('user_id').item_id.apply(set).to_dict()
    candidate_issues={}
    for phase in ['dev','test']:
        duplicates,overlaps=0,0
        for r in frames[phase].itertuples():
            neg=ast.literal_eval(r.neg_items)
            assert len(neg)==99
            duplicates+=int(len(set(neg))!=99)
            overlaps+=int(bool(set(neg)&clicked[r.user_id]))
            assert min(neg)>=1 and max(neg)<=all_df.item_id.max()
        candidate_issues[phase]={'rows_with_duplicate_negatives':duplicates,'rows_with_user_history_overlap':overlaps}
    if name=='MovieLens_1M':
        assert not any(v for phase in candidate_issues.values() for v in phase.values())
    audit[name]={'passed':True,'users':int(all_df.user_id.nunique()),'items':int(all_df.item_id.nunique()),
                 'rows':{p:len(f) for p,f in frames.items()},'candidate_issues':candidate_issues,
                 'positive_targets_unseen_in_train':{p:int((~frames[p].item_id.isin(set(train.item_id))).sum()) for p in ['dev','test']},
                 'ties_train_dev':int((last_train==valid_time).sum()),'ties_dev_test':int((valid_time==test_time).sum()),
                 'sha256':{p:hashlib.sha256((directory/(p+'.csv')).read_bytes()).hexdigest() for p in frames}}
(ROOT/'results/data_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
print(json.dumps(audit,indent=2))
