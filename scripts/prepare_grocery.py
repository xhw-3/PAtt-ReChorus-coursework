"""Restore the public ReChorus Grocery files at the coursework revision."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json

root = Path(__file__).resolve().parents[1]
dataset = 'Grocery_and_Gourmet_Food'
folder = root/'ReChorus/data'/dataset
folder.mkdir(exist_ok=True,parents=True)
revision = 'c164ec4303cc20ddcfbd1b57de366a481811d1e5'
base = f'https://raw.githubusercontent.com/THUwangcy/ReChorus/{revision}/data/{dataset}/'
expected = json.loads((root/'results/data_audit.json').read_text(encoding='utf8'))[dataset]['sha256']
for stem in ('train','dev','test','item_meta'):
    path = folder/(stem+'.csv')
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(base+path.name,timeout=90) as response:
            data = response.read()
    if stem in expected and hashlib.sha256(data).hexdigest()!=expected[stem]:
        raise ValueError(f'Unexpected file: {path}')
    if not path.exists():
        path.write_bytes(data)
    print(path.name,len(data))
