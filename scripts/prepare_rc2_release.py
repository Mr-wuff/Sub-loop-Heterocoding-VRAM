"""Reconstruct reviewed public assets without executing embedded notebook code."""
from pathlib import Path
import base64, hashlib, json, re, shutil, zipfile, io
ROOT=Path.cwd()
OUT=ROOT/'release-assets'
OUT.mkdir(exist_ok=True)
def sha(b): return hashlib.sha256(b).hexdigest()
def extract_notebook(path, expected):
    nb=json.loads(path.read_text())
    code='\n'.join(''.join(c['source']) for c in nb['cells'])
    matches=re.findall(r'[A-Za-z0-9+/]{1000,}={0,2}',code)
    assert len(matches)==1
    data=base64.b64decode(matches[0],validate=True)
    assert sha(data)==expected,(path,sha(data))
    return data
wheel_name='shv_research_runtime-0.1.0rc2-py3-none-any.whl'
wheel=extract_notebook(ROOT/'notebooks/R81B_Installed_Wheel_Smoke.ipynb','d49d10ff44825cad5eec5e056b09e5ecc71ff121710ed26f48d7d5c276355523')
with zipfile.ZipFile(io.BytesIO(wheel)) as z:
    assert z.testzip() is None
    members=[x for x in z.namelist() if x.startswith('shv/') and x.endswith('.py')]
    assert len(members)==8, members
    for n in members:
        p=Path(n)
        assert not p.is_absolute() and '..' not in p.parts
        b=z.read(n)
        compile(b,n,'exec')
        if n=='shv/_frozen/sink.py': assert sha(b)=='89a758a4c41c31135e40151fac15de89ff2ca6d824cbbed04a47302d1f52666e'
        assert not re.search(rb'github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{30,}',b)
        dest=ROOT/'runtime'/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b)
    record=next(n for n in z.namelist() if n.endswith('.dist-info/RECORD'))
    import csv
    for n,digest,size in csv.reader(io.StringIO(z.read(record).decode())):
        if digest:
            h=base64.urlsafe_b64encode(hashlib.sha256(z.read(n)).digest()).decode().rstrip('=')
            assert digest=='sha256='+h and int(size)==len(z.read(n)),n
for nb,digest in [('R77_Capacity.ipynb','547dccd67093beda1af450d1caf0036daf0579531d5fd963a9ddba68b1fd0c72'),('R79_WikiText2_Benchmark.ipynb','8289b3a29a951a451c1851eb9ec494b398d01194045d6d332504eb366f4f9322')]:
    data=extract_notebook(ROOT/'notebooks'/nb,digest)
    with zipfile.ZipFile(io.BytesIO(data)) as z: assert z.testzip() is None
    shutil.copyfile(ROOT/'notebooks'/nb,OUT/nb)
shutil.copyfile(ROOT/'notebooks/R81B_Installed_Wheel_Smoke.ipynb',OUT/'R81B_Installed_Wheel_Smoke.ipynb')
(OUT/wheel_name).write_bytes(wheel)
(OUT/(wheel_name+'.sha256')).write_text(sha(wheel)+'  '+wheel_name+'\n')
for name in ('LICENSE','THIRD_PARTY_NOTICES.md'):
    shutil.copyfile(ROOT/name,OUT/name)
    shutil.copyfile(ROOT/name,ROOT/'runtime'/name)
with zipfile.ZipFile(OUT/'SHV-v0.1.0rc2-licensed-wheel.zip','w',zipfile.ZIP_DEFLATED) as z:
    for n in (wheel_name,wheel_name+'.sha256','LICENSE','THIRD_PARTY_NOTICES.md'):
        z.write(OUT/n,n)
    z.write(ROOT/'releases/v0.1.0rc2.md','RELEASE_NOTES.md')
with zipfile.ZipFile(OUT/'SHV-v0.1.0rc2-runtime-source.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted((ROOT/'runtime').rglob('*')):
        if p.is_file():z.write(p,p.relative_to(ROOT/'runtime').as_posix())
for p in ['benchmarks/R79_repeated_metrics.csv','benchmarks/R81B_smoke_metrics.csv','docs/R81B_GPU_QUALIFICATION.md']:
    shutil.copyfile(ROOT/p,OUT/Path(p).name)
assets=sorted(OUT.iterdir())
(OUT/'SHA256SUMS').write_text(''.join(sha(p.read_bytes())+'  '+p.name+'\n' for p in assets))
print('Verified exact wheel, source and notebooks:',[p.name for p in assets])
