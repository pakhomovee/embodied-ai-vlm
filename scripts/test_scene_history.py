"""Exercise context prefill, token masking and trainer rebuild lookup with real archived images/tokens on CPU.

Only the neural forward pass is replaced. The session, prefill, record, and trainer queue use production code.
"""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from craftax_rl.engine import Engine, Session
from craftax_rl.qwen35.tokens import Chat
from craftax_rl.records import game_rounds
from craftax_rl.scene_history import warm_history
from craftax_rl.train_vl import scan


class HostEngine(Engine):
    def __init__(self):
        self.chat = Chat("/data/models/Qwen3-VL-8B-Thinking")
        self.device = torch.device("cpu")
        self.tok = self.chat.tok
        self.window_rounds, self.window_tokens = 30, None
        self.max_round_tokens, self.prefill_batch, self.prefill_wait = 8800, 1, 0
        self.sessions, self.stats = {}, {"prefills":0}
        self.model = SimpleNamespace(image_embeds=lambda pixels, grid: None)
        self.inbox = SimpleNamespace(put=self.handle)

    def handle(self, cmd):
        _, sid, messages, params, events, prepared = cmd
        if sid not in self.sessions:
            system = self.chat.system(messages[0]["content"])
            self.sessions[sid] = Session(sid,0,len(system),None,None,[],len(system),len(system),0)
            s = self.sessions[sid]
            s.ids.extend(system)
            s.sampled.extend([False]*len(system))
        s = self.sessions[sid]
        s.pending = (prepared,None,params,events)
        self._start_turns()

    def _forward(self, sessions, tokens, pos, embeddings):
        for s, ids in zip(sessions,tokens):
            s.length += len(ids)
        return torch.zeros(len(sessions),1), [], None

    def _sample(self,h,temp):
        n = len(h)
        return torch.zeros(n,dtype=torch.long),torch.zeros(n),torch.zeros(n,32),torch.zeros(n,32)

    def _make_room(self,need,keep):
        return True

    def block_record(self,sid,start):
        return self._record(self.sessions[sid],start)


def main(source):
    meta = json.loads((source/"meta.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        run=Path(tmp)
        (run/source.name).mkdir()
        for filename in ("steps.jsonl","frames"):
            (run/source.name/filename).symlink_to(source/filename)
        for sub in ("data","ready","scored","orphan"):
            (run/"blocks"/sub).mkdir(parents=True)
        for raw in (False,True):
            if raw:
                for p in (source.parent/"blocks"/"data").glob(source.name+"-b00000.pt"):
                    (run/"blocks"/"data"/p.name).symlink_to(p)
            engine=HostEngine()
            gid="g900002" if raw else "g900001"
            n=warm_history(engine,run/gid,source.name,2,meta["system"])
            assert n==2
            records=game_rounds(run,gid,0,2)
            assert records and not any(r["sampled"].any() for r in records)
            assert len(records[0]["pngs"])==2 and len(records[0]["logp"])==0
            name=gid+"-b00000.json"
            info=dict(gid=gid, from_round=0,model_from_round=2,scene={"target":"COLLECT_WOOD"},parts={},rewards=[1.0])
            (run/"blocks"/"ready"/name).write_text(json.dumps(info))
            trainer=SimpleNamespace(position=lambda gid:0)
            assert gid not in scan(run/"blocks",trainer,True)[0]
            scored=dict(input={"annotate":False,"thinking_done":False},parts={},rewards=[1],advantages=[.97])
            (run/"blocks"/"scored"/name).write_text(json.dumps(scored))
            out=scan(run/"blocks",trainer,True)[0][gid]
            assert out["rebuild_from"]==0 and out["advantages"]==[.97]
            print("PASS", "raw tokens" if raw else "transcript", "history, masks, record slicing and trainer admission")


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
