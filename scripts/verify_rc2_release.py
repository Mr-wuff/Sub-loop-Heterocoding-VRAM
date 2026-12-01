"""Check all draft asset names and byte sizes before publishing."""
from pathlib import Path
import subprocess,json,os
out=Path('release-assets')
r=json.loads(subprocess.check_output(['gh','release','view','v0.1.0rc2','--repo',os.environ['GITHUB_REPOSITORY'],'--json','isDraft,isPrerelease,assets']))
assert r['isDraft'] and r['isPrerelease']
actual={a['name']:a['size'] for a in r['assets']}
expected={p.name:p.stat().st_size for p in out.iterdir() if p.is_file()}
assert actual==expected,(actual,expected)
print('Draft contains all verified release assets:',len(actual))
