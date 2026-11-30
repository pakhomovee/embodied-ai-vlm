"""Time one hosted model on a repeatable sample of saved teacher turns."""
import argparse
import csv
import os
from statistics import median
from pathlib import Path

import numpy as np
from PIL import Image
from pilot import ACTIONS, API, Action, api_move, provider_session

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("provider", choices=API)
p.add_argument("--model")
p.add_argument("--frames", type=int, default=10, help="exact maximum number of sequential API calls")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--data", type=Path, default=Path("results/demo_train/demos.npz"))
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()
if args.provider == "openai" and not os.getenv(API[args.provider][1]):
    p.error(f"Set {API[args.provider][1]} in the VM environment.")
with np.load(args.data) as data:
    labels, ticks, seeds, frames = (data[k] for k in ("action", "turn", "seed", "rgb"))
if not 1 <= args.frames <= min(10, len(labels)):
    p.error("--frames must be between 1 and 10, within the number of saved decisions.")
indices = np.random.default_rng(args.seed).choice(len(labels), size=args.frames, replace=False)
mdl = args.model or API[args.provider][2]
args.out.parent.mkdir(parents=True, exist_ok=True)
valid = 0
completed = []
with args.out.open("x", newline="") as out, provider_session(args.provider, "Craftax matched-frame timing", args.frames) as http:
    wr = csv.writer(out)
    wr.writerow(["call","provider","frame_id","previous_action","demo_seed","turn","requested_model","served_model","status","api_ms","returned_action","teacher_action"])
    for call, i in enumerate(indices, 1):
        previous = Action.NOOP if ticks[i] == 1 else ACTIONS[labels[i - 1]]
        action,status,ms,served,_ = api_move(http,args.provider,mdl,Image.fromarray(frames[i]),previous)
        wr.writerow([call,args.provider,f"{seeds[i]}/{ticks[i]}",previous.name,seeds[i],ticks[i],mdl,served,status,ms,action.name if action else "",ACTIONS[labels[i]].name])
        out.flush()
        if call == 1:
            print("First attempt (ms)", ms, status)
        valid += status == "ok"
        if status in ("ok", "invalid_action"):
            completed.append(ms)
        if status not in ("ok", "invalid_action"):
            break

print(f"Valid {valid}/{args.frames} planned, {call} attempted. Median complete reply (ms):",
      median(completed) if completed else "unavailable")
