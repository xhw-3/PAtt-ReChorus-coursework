"""Prepare framework-supported ML-1M as positive-feedback leave-two-out data."""
from pathlib import Path
import argparse
import json
import urllib.request
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
URL='https://files.grouplens.org/datasets/movielens/ml-1m.zip'


def prepare(archive):
    with zipfile.ZipFile(archive) as z:
        ratings=pd.read_csv(z.open('ml-1m/ratings.dat'),sep='::',engine='python',names=['original_user','original_item','rating','time'])
        movies=pd.read_csv(z.open('ml-1m/movies.dat'),sep='::',engine='python',names=['original_item','title','genres'],encoding='latin1')
    df=ratings[ratings.rating>=4].copy()
    while True:
        n=len(df)
        df=df[df.groupby('original_user').original_user.transform('size')>=5]
        df=df[df.groupby('original_item').original_item.transform('size')>=5]
        if len(df)==n:
            break
    users={int(x):i+1 for i,x in enumerate(sorted(df.original_user.unique()))}
    items={int(x):i+1 for i,x in enumerate(sorted(df.original_item.unique()))}
    df['user_id']=df.original_user.map(users)
    df['item_id']=df.original_item.map(items)
    df=df.sort_values(['user_id','time','original_item'],kind='mergesort')
    df['remaining']=df.groupby('user_id').user_id.transform('size')-df.groupby('user_id').cumcount()
    dest=ROOT/'ReChorus/data/MovieLens_1M'
    dest.mkdir(parents=True,exist_ok=True)
    all_items=np.arange(1,len(items)+1)
    clicked=df.groupby('user_id').item_id.apply(set).to_dict()
    for phase,sel,seed in [('train',df.remaining>2,0),('dev',df.remaining==2,1),('test',df.remaining==1,2)]:
        part=df.loc[sel,['user_id','item_id','time']].copy()
        if phase!='train':
            rng=np.random.default_rng(seed)
            part['neg_items']=[rng.choice(np.setdiff1d(all_items,list(clicked[u])),99,replace=False).tolist() for u in part.user_id]
        part.to_csv(dest/(phase+'.csv'),sep='\t',index=False,lineterminator='\n')
    meta=movies[movies.original_item.isin(items)].copy()
    meta['item_id']=meta.original_item.map(items)
    meta[['item_id','original_item','genres']].to_csv(dest/'genres.csv',sep='\t',index=False,lineterminator='\n')
    (dest/'id_mapping.json').write_text(json.dumps({'users':users,'items':items}),encoding='utf8')
    print(f'Prepared {len(df)} interactions, {len(users)} users, {len(items)} items.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,default=ROOT/'ReChorus/data/MovieLens_1M/ml-1m.zip')
    args=p.parse_args()
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True,exist_ok=True)
        print('Downloading',URL,flush=True)
        urllib.request.urlretrieve(URL,args.archive)
    prepare(args.archive)
