"""Compare the submission ZIP to a Git commit without changing either."""
import argparse
import io
import subprocess
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('archive', type=Path)
parser.add_argument('repo', type=Path)
parser.add_argument('--ref',default='origin/main')
args = parser.parse_args()
git = ['git','-C',str(args.repo)]
commit = subprocess.check_output(git+['rev-parse','--verify','--end-of-options',args.ref+'^{commit}']).decode().strip()
tree = subprocess.check_output(git+['archive','--format=zip',commit])


def contents(z, prefix):
    result = {}
    for name in z.namelist():
        if name.endswith('/'):
            continue
        data = z.read(name)
        if not name.endswith(('.png','.pdf')):
            data = data.replace(bytes([13,10]),bytes([10]))
        result[name.removeprefix(prefix)] = data
    return result


with zipfile.ZipFile(args.archive) as z:
    expected = contents(z,'PAtt-coursework/')
with zipfile.ZipFile(io.BytesIO(tree)) as z:
    actual = contents(z,'PAtt-coursework/' if 'PAtt-coursework/README.md' in z.namelist() else '')
changes = sorted(k for k in expected.keys() & actual.keys() if expected[k]!=actual[k])
print('Commit:',commit,'ZIP files:',len(expected))
print('Missing from Git:',sorted(expected.keys()-actual.keys()))
print('Changed:',changes)
print('Git only:',sorted(actual.keys()-expected.keys()))
if changes or expected.keys()!=actual.keys():
    raise SystemExit(1)
print('MATCH')
