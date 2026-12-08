"""Rebuild the source observation window with the current engine weights, without sampling."""
import json
import queue
import re

from .engine import save_record
from .records import game_rounds, slice_record


def warm_history(engine, session, source, step, system):
    if not (re.fullmatch(r"g\d+", source) and re.fullmatch(r"g\d+", session.name)) or step < 0:
        raise ValueError("invalid curriculum scene")
    if step == 0:
        return 0
    run = session.parent
    records = game_rounds(run, source, max(0, step-engine.window_rounds), step+1)
    if records:
        last = records[-1]
        lo = int(last["window"][step-last["from_round"]])
    else:
        lo = max(0, step-engine.window_rounds)

    def inputs():
        if records:
            for record in records:
                for i in range(max(lo, record["from_round"]), min(step, record["from_round"]+len(record["forced"]))):
                    row = slice_record(record, i, i+1)
                    ids = row["ids"].tolist()
                    if i == 0:
                        ids = ids[row["sys_len"]:]
                    png = row["pngs"][0]
                    pixels, grid = engine.chat.image(png)
                    yield png, ids, pixels, grid
        else:
            # Early runs retained text and frames after their raw training blocks were pruned.
            folder = run / source
            lines = (folder/"steps.jsonl").read_text().splitlines()
            for line in lines[lo:step]:
                row = json.loads(line)
                png = (folder/"frames"/row["frame"]).read_bytes()
                ids, pixels, grid = engine.chat.user(row["user_text"], png)
                reply = row["context_reply"].removeprefix("<think>\n")
                ids.extend(engine.chat.encode(reply))
                ids.extend([engine.chat.im_end, *engine.chat.newline])
                yield png, ids, pixels, grid

    count = 0
    try:
        for png, ids, pixels, grid in inputs():
            messages = [{"role": "system", "content": system}, {"role": "user"}]
            params = dict(turn=count, temperature=1.0, max_think=0, max_reply=1, context_only=True)
            events = queue.Queue()
            engine.inbox.put(("turn", str(session), messages, params, events, (png, ids, pixels, grid)))
            kind, value = events.get()
            if kind != "done":
                raise RuntimeError(f"scene warmup: {value}")
            count += 1
        if count != step-lo:
            raise ValueError("incomplete source window")
        if count:
            record = engine.block_record(str(session), 0)
            if int(record["sampled"].sum()) or len(record["forced"]) != count:
                raise RuntimeError("invalid context-only token record")
            save_record(record, run/"blocks"/"data"/f"{session.name}-bcontext.pt")
    except Exception:
        engine.close_session(str(session), write=False)
        raise
    return count
