"""Verify the overnight hold and offline run artifacts without touching the GPU."""
import os,ast,subprocess,sys,json
from pathlib import Path
from scripts.common import CODE,ROOT,read,guard,digest
from scripts.overnight import check
from scripts.provenance import check_seed
assert not os.getenv('CUDA_VISIBLE_DEVICES')
assert (ROOT/'STOP').is_file()
assert not any(x.startswith(('nvidia','dri')) for x in os.listdir('/dev'))
assert not any((ROOT/'buffer').iterdir()) and not any((ROOT/'checkpoints').iterdir())
assert read(ROOT/'status.json')['scheduled_start'] is None
try:
    guard()
except SystemExit as e:
    assert e.code==75
else:
    raise AssertionError('guard did not stop')
for script,args in [('run.sh',[]),('evaluate.sh',['0']),('correction/check.sh',['profiled','stock','--task','stack'])]:
    p=subprocess.run([str(CODE/script),*args],text=True,capture_output=True,cwd=CODE,timeout=3)
    assert p.returncode==75 and 'GPU work is on hold' in p.stderr,(script,p)
    print(script,'correctly blocked before launch')
for f in list(CODE.rglob('*.py')):ast.parse(f.read_text())
for f in CODE.rglob('*.sh'):subprocess.run(['bash','-n',str(f)],check=True)
assert check(0)['total']==0 and read(ROOT/'reports/eval-stock-0000.json')['total']==10
assert read(ROOT/'reports/synthetic-cpu.json')['passed']
assert read(ROOT/'reports/synthetic-cuda.json')['passed']
assert read(ROOT/'reports/branch-test.json')['examples']==24
assert read(ROOT/'reports/sweeps.json')['checks']==105
base=check_seed()
assert base['actor']==0
print('Ready, validation intact, zero training data, zero training updates, no GPU devices visible')
