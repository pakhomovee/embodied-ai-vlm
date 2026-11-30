"""Fetch and integrity-check the public release in its own directory, then run its evaluator."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve
from .settings import ROOT

REV="5b66c77b497777e4ffdcbf20c3563402e404daf8"
PREFIX="checkpoints/ppo_agents/Craftax-Classic-Symbolic-v1-PPO_RNN-1000M/"
SRC="fabc473c51a0c1b2e1e77f821035877c876e5605"

def verified(file,entry):
    if not file.exists() or file.stat().st_size!=entry['size']:return False
    data=file.read_bytes()
    if entry.get("lfs"):return hashlib.sha256(data).hexdigest()==entry["lfs"]["oid"]
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\x00"+data).hexdigest()==entry["oid"]

def fetch(folder):
    for entry in json.loads((ROOT/"public-tree.json").read_text()):
        if entry["type"]!="file":continue
        rel=entry["path"].removeprefix(PREFIX)
        dest=folder/rel
        if verified(dest,entry):continue
        dest.parent.mkdir(exist_ok=True,parents=True)
        tmp=dest.with_suffix(".part")
        urlretrieve("https://huggingface.co/mathisweil/remdm-craftax/resolve/"+REV+"/"+entry["path"],tmp)
        assert verified(tmp,entry),entry["path"]
        tmp.replace(dest)

def main():
    a=argparse.ArgumentParser()
    a.add_argument("--weights",type=Path,default=Path(".runtime/night-public"))
    a.add_argument("--repo",type=Path,default=Path(".runtime/night-remdm"))
    a.add_argument("--native",action="store_true")
    a=a.parse_args()
    fetch(a.weights)
    if a.native:
        assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=a.repo,text=True).strip()==SRC
        subprocess.run([sys.executable,str(a.repo/"scripts/eval_ppo_expert.py"),"--path",str(a.weights.resolve()),
                        "--env-name","Craftax-Classic-Symbolic-v1","--num-envs","8","--steps","1024",
                        "--seed","0","--temperature","1","--output",str(ROOT/"public-native.json")],check=True)
if __name__=="__main__":main()
