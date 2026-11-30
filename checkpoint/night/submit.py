"""Commit the runner and inputs in an isolated worker checkout and publish a full bundle."""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

def main(config):
    root=Path.cwd()
    repo=root/".runtime/night-worker"
    if not repo.exists():
        subprocess.run(["git","clone","-q","--local",".runtime/prefix-intervention-worker",str(repo)],check=True)
    folder=repo/"checkpoint/night"
    folder.mkdir(exist_ok=True)
    for name in ("__init__.py","runner.py","policies.py","settings.py","worker.py","cases.json"):
        shutil.copyfile(root/"checkpoint/night"/name,folder/name)
    if any(args[0]=="fit-revision" for args in config):
        shutil.copyfile(root/"checkpoint/night/revision.py",folder/"revision.py")
    shutil.copytree(root/"checkpoint/night/states",folder/"states",dirs_exist_ok=True)
    for seed in (37,91):
        rel=Path(f"checkpoint/jobs/t4-15/results/adapted{seed}")
        (repo/rel).mkdir(exist_ok=True,parents=True)
        for f in ("projection.npy","lora.pt"):shutil.copyfile(root/rel/f,repo/rel/f)
    (folder/"worker-job.json").write_text(json.dumps(config))
    (repo/"gpu_job.py").write_text('from checkpoint.night.worker import main\nif __name__=="__main__": main()\n')
    def git(*args):
        return subprocess.check_output(["git","-c","user.name=Codex","-c","user.email=codex@localhost",*args],cwd=repo,text=True)
    git("add","-f","checkpoint/night","checkpoint/jobs/t4-15","gpu_job.py")
    git("commit","--allow-empty","-qm","Run frozen Craftax settings benchmark")
    sha=git("rev-parse","HEAD").strip()
    queue=root/"gpu-queue"
    with tempfile.TemporaryDirectory(dir=queue,prefix=".submit.") as temp:
        bundle=Path(temp)/"source.bundle"
        git("bundle","create",str(bundle),"HEAD")
        bundle.rename(queue/(sha+".bundle"))
    print(sha,flush=True)
if __name__=="__main__":main(json.loads(Path(sys.argv[1]).read_text()))
