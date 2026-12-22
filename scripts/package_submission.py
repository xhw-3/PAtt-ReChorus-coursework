"""Package full local coursework, including data, predictions and checkpoints."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]
summary=json.loads((ROOT/'results/summary.json').read_text())
metadata=json.loads((ROOT/'report/metadata.json').read_text())
assert len(summary['records'])==18 and len(summary['ablations'])==2
for record in summary['records']+summary['ablations']:
    assert (ROOT/'checkpoints'/(record['tag']+'.pt')).is_file()
    assert (ROOT/'results'/(record['tag']+'_predictions.npz')).is_file()
manifest=json.loads((ROOT/'DELIVERY_MANIFEST.json').read_text())
assert hashlib.sha256((ROOT/'report/报告.pdf').read_bytes()).hexdigest()==manifest['report_pdf_sha256']
dest=ROOT.parent/'output'
dest.mkdir(exist_ok=True)
group='小组编号'+str(metadata['group_number']) if metadata.get('group_number') else '小组编号待填'
members='-'.join(m.get('name') or '姓名待填' for m in metadata['members'])
archive=dest/f'期末作业-{group}-{members}.zip'
excluded={'.git','__pycache__','.ipynb_checkpoints'}
files=[p for p in sorted(ROOT.rglob('*')) if p.is_file() and not any(x in excluded for x in p.relative_to(ROOT).parts)]
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for path in files:
        relative=Path(ROOT.name)/path.relative_to(ROOT)
        z.write(path,relative,compress_type=zipfile.ZIP_STORED if path.suffix in ['.npz','.png'] else zipfile.ZIP_DEFLATED)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist())==len(files)
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n',encoding='utf8')
print(f'Created and CRC-verified: {archive}\n{len(files)} files; {archive.stat().st_size/1024**2:.1f} MiB; SHA-256 {digest}')
