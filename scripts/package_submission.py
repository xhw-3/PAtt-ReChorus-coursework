"""Build a source and report release without datasets or per-user predictions."""
from pathlib import Path
import hashlib
import json
import zipfile
import subprocess
import sys
import argparse
import re

ROOT=Path(__file__).resolve().parents[1]
summary=json.loads((ROOT/'results/summary.json').read_text(encoding='utf8'))
metadata=json.loads((ROOT/'report/metadata.json').read_text(encoding='utf8'))
assert len(summary['records'])==18 and len(summary['ablations'])==6
subprocess.run([sys.executable,str(ROOT/'scripts/check_metrics.py')],check=True)
parser=argparse.ArgumentParser()
parser.add_argument('--group', help='Numeric course group number')
group_arg=parser.parse_args().group
number=group_arg if group_arg is not None else metadata.get('group_number')
if number is not None and not re.fullmatch(r'[0-9]+',str(number)):
    raise ValueError('group_number must contain digits only')
if group_arg is not None:
    metadata['group_number']=group_arg
    (ROOT/'report/metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
if group_arg is not None or not (ROOT/'report/报告.pdf').exists():
    subprocess.run([sys.executable, str(ROOT/'scripts/build_report.py')],check=True)
manifest=json.loads((ROOT/'DELIVERY_MANIFEST.json').read_text(encoding='utf8'))
assert hashlib.sha256((ROOT/'report/报告.pdf').read_bytes()).hexdigest()==manifest['report_pdf_sha256']
assert hashlib.sha256((ROOT/'report/metadata.json').read_bytes()).hexdigest()==manifest['metadata_sha256'], 'Rebuild report after editing metadata'
dest=ROOT.parent/'output'
dest.mkdir(exist_ok=True)
group=f'小组编号({number})' if number is not None else '小组编号待填'
members='-'.join(m.get('name') or '姓名待填' for m in metadata['members'])
archive=dest/f'期末作业-{group}-{members}.zip'
def include(path):
    rel=path.relative_to(ROOT)
    if len(rel.parts)==1:
        return rel.name in {'README.md','REPRODUCTION.md','DELIVERY_MANIFEST.json','requirements.txt','LICENSE','.gitignore'}
    if rel.parts[0] not in {'report','results','scripts','tests','references','ReChorus'}:
        return False
    if any(part.startswith('.') for part in rel.parts[:-1]):
        return False
    if rel.parts[:2]==('ReChorus','data'):
        return rel.suffix in {'.md','.ipynb','.py'}
    if rel.parts[0]=='results':
        return rel.suffix in {'.log','.json'} or rel.name=='summary.csv'
    if rel.parts[0]=='report':
        return rel.name in {'报告.pdf','报告.md','accuracy.png','metadata.json','word_count.json'}
    return rel.suffix in {'.py','.sh','.md','.ipynb','.txt','.png'} or rel.name in {'LICENSE','.gitignore'}


files=[p for p in sorted(ROOT.rglob('*')) if p.is_file() and include(p)]
for name in ('ReChorus/src/models/sequential/PAtt.py','report/报告.pdf','README.md'):
    if ROOT/name not in files:
        raise ValueError(name)
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for path in files:
        relative=Path('PAtt-coursework')/path.relative_to(ROOT)
        z.write(path,relative,compress_type=zipfile.ZIP_STORED if path.suffix in ['.npz','.png'] else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(files)
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n',encoding='utf8')
print(f'Created and CRC-verified: {archive}\n{len(files)} files; {archive.stat().st_size/1024**2:.1f} MiB; SHA-256 {digest}')
