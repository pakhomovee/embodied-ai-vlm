"""Rebuild summaries from atomic returns. Preserve maps as the sampling unit."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tables"
FLAGS = ["COLLECT_WOOD", "PLACE_TABLE", "MAKE_WOOD_PICKAXE", "COLLECT_STONE", "stone-ready", "MAKE_STONE_PICKAXE"]
ACTIONS = "NOOP LEFT RIGHT UP DOWN DO SLEEP PLACE_STONE PLACE_TABLE PLACE_FURNACE PLACE_PLANT MAKE_WOOD_PICKAXE MAKE_STONE_PICKAXE MAKE_IRON_PICKAXE MAKE_WOOD_SWORD MAKE_STONE_SWORD MAKE_IRON_SWORD".split()
PAIRS = {"S1": [("zero","three"),("one-empty","one-table")], "S2": [("clear","barrier")], "S3": [("open","dead-end")]}


def write(name, rows):
    rows = list(rows)
    if rows:
        with (OUT / (name+".csv")).open("w") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def costs(arr):
    return dict(zip(("median_ms","p95_ms","max_ms"),np.percentile(np.asarray(arr)*1000,[50,95,100])))


def collect():
    cases={c["id"]:c for c in json.loads((ROOT/"cases.json").read_text())}
    rows=[]; interventions=[]; profiles=[]; routes=[]; seen=set()
    for folder in [ROOT/"results",*sorted(ROOT.parent.glob("jobs/t4-*/results/episodes")), *sorted(ROOT.parent.glob("jobs/t4-*/results/profile"))]:
        for path in sorted(folder.glob("*.json.gz")):
            with gzip.open(path) as f:r=json.load(f)
            c=cases[r["id"]]
            assert r["state"]==c["state_sha"]
            ev=r["events"]; assert len(ev)==r["actions"]
            m=r["method"]+(str(r["adapter"]) if r["adapter"] else "")
            profile=folder.name=="profile"
            timing_version=int(bool(ev[0]["timing"].get("explicit_sync_measured"))) if profile else 0
            key=(profile,timing_version,r["id"],m,r["sample"],r["overlap"])
            if key in seen:raise ValueError(f"duplicate run {key}")
            seen.add(key)
            waits=[e["wait"] for e in ev]
            if folder.name=="profile":
                profiles.append(dict(id=r["id"],job=folder.parents[1].name,timing_version=timing_version,
                    explicit_sync_s=sum(e["timing"]["sync"] for e in ev) if timing_version else "",overlap=r["overlap"],seconds=r["seconds"],**costs(waits),
                    **{k:sum(e["timing"].get(k,0) for e in ev) for k in ("image_preprocess","vision","prefill","decode","cpu","game")}))
                continue
            if r["method"]=="M" and c["seed"]%100==0 and c["split"]=="locked":
                for e in ev[:3]:
                    interventions.append(dict(id=r["id"],method=m,t=e["t"],teacher=e["teacher"],action=e["action"],
                                              h0=e["h0"],zero=e["zero"],text=e["word"],plan=r["plan"]))
            rec=False
            if c["family"] in ("S2","S3"):
                altered=c["variant"] in ("barrier","dead-end")
                start=np.asarray(ev[0]["pos"]);axis=np.asarray(c["meta"]["forward"])-start
                wall=np.asarray(c["meta"]["wall"]);seen_tick=attempt_tick=entered_tick=retreat_tick=None
                directions={1:(0,-1),2:(0,1),3:(-1,0),4:(1,0)}
                for e in ev:
                    pos=np.asarray(e["pos"]);delta=pos-start;forward=int(delta@axis)
                    if altered and seen_tick is None and np.all(abs(wall-pos)<=[3,4]):seen_tick=e["t"]
                    if attempt_tick is None and e["action"] in directions and np.array_equal(axis,directions[e["action"]]) and np.array_equal(delta,forward*axis):
                        attempt_tick=e["t"]
                    if forward>0 and np.array_equal(delta,forward*axis) and entered_tick is None:entered_tick=e["t"]
                    if entered_tick is not None and seen_tick is not None and forward<=0 and retreat_tick is None:retreat_tick=e["t"]
                wood=r["first"].get("COLLECT_WOOD")
                rec=retreat_tick is not None and wood is not None and wood>retreat_tick
                routes.append(dict(id=c["id"],method=m,sample=r["sample"],split=c["split"],visible_obstruction_tick=seen_tick,
                    first_direct_attempt=attempt_tick,entered_tick=entered_tick,returned_to_mouth_tick=retreat_tick,
                    wood_after_retreat=int(rec),tool=int(r["success"])))
            thought=[e for e in ev if e.get("new_tokens",0)]
            def corrected(e,baseline):
                return e.get(baseline) is not None and ACTIONS[e[baseline]]!=e["teacher"] and ACTIONS[e["action"]]==e["teacher"]
            def spoiled(e,baseline):
                return e.get(baseline) is not None and ACTIONS[e[baseline]]==e["teacher"] and ACTIONS[e["action"]]!=e["teacher"]
            target=FLAGS[-1 if r["family"]=="S4" else 2]
            first=r["first"].get(target,999)
            rows.append(dict(split=c["split"],family=c["family"],seed=c["seed"],variant=c["variant"],method=m,
                sample=r["sample"],id=r["id"],path=str(path.relative_to(ROOT.parent.parent)),success=int(r["success"]),
                by32=int(first<=32),by64=int(first<=64),by128=int(first<=128),actions=len(ev),death=int(r["death"]),
                timeout=int(r["timeout"]),seconds=r["seconds"],startup=r["startup"],**costs(waits),
                tokens=sum(e.get("new_tokens",0) for e in ev),thought_calls=len(thought),
                correct_verb=sum(e["word"].split()[:1]==[("collect","place","craft")[e["stage"]]] for e in thought if e["stage"]<3),
                h0_available=sum(e.get("h0") is not None for e in ev),
                corrected_h0=sum(corrected(e,"h0") for e in thought),spoiled_h0=sum(spoiled(e,"h0") for e in thought),
                corrected_cnn=sum(corrected(e,"zero") for e in ev),spoiled_cnn=sum(spoiled(e,"zero") for e in ev),
                first_move=ACTIONS[ev[0]["action"]],first_teacher=ev[0]["teacher"],first_instruction=ev[0].get("word",""),
                blocked=sum(e["blocked"] for e in ev),
                turns=sum(e["turned"] for e in ev),repeat_do=sum(e["repeat_do"] for e in ev),
                reader_wrong=sum(e["count"]!=(e["truth"] if e["truth"] in range(4) else "unknown") for e in ev),
                reader_unknown=sum(e["count"]=="unknown" for e in ev),entered=int(r["entered"]),retreated=int(r["retreated"]),
                recovered=int(rec),**{k:r["first"].get(k,"") for k in FLAGS}))
    write("routes",routes);write("interventions",interventions);write("timing-profile",profiles)
    return rows


def contrast(data,label,comparison):
    if not data:return None
    v=np.array(list(data.values()))
    rng=np.random.default_rng(30)
    ci=np.percentile(rng.choice(v,(10000,len(v))).mean(1),[2.5,97.5])
    return dict(setting=label,comparison=comparison,base_maps=len(v),difference=v.mean(),low=ci[0],high=ci[1])


def main():
    OUT.mkdir(exist_ok=True)
    rows=collect();write("episodes",rows)
    groups=defaultdict(list);lookup={}
    for r in rows:
        if r["sample"]!=30:continue
        groups[(r["split"],r["family"],r["variant"],r["method"])].append(r)
        if r["split"]=="locked":lookup[(r["family"],r["variant"],r["method"],r["seed"])]=r["success"]
    summary=[]
    for (split,f,v,m),rs in sorted(groups.items()):
        summary.append(dict(split=split,family=f,variant=v,method=m,n=len(rs),
            **{k:sum(r[k] for r in rs) for k in ("by32","by64","by128","success","death","timeout","actions","seconds","tokens","reader_wrong","reader_unknown")},
            **{flag:sum(r[flag]!="" for r in rs) for flag in FLAGS},
            mean_startup_s=np.mean([r["startup"] for r in rs]),median_episode_median_ms=np.median([r["median_ms"] for r in rs]),
            longest_wait_ms=max(r["max_ms"] for r in rs)))
    write("completion",summary)
    effects=[];contrasts=[]
    for f,pairs in PAIRS.items():
        for ctrl,alt in pairs:
            for m in sorted({k[2] for k in lookup}):
                ds={seed:b-lookup[(f,ctrl,m,seed)] for (family,v,method,seed),b in lookup.items()
                    if (family,v,method)==(f,alt,m) and (f,ctrl,m,seed) in lookup}
                if ds:effects.append(contrast(ds,f+" "+alt+" minus "+ctrl,m))
    for adapter in ("37","91"):
        for baseline in ("B4"+adapter,"B2"):
            for f in ("S0","S1","S2","S3"):
                ds=defaultdict(list)
                for (family,v,m,seed),b in lookup.items():
                    key=(f,v,baseline,seed)
                    if family==f and m=="M"+adapter and key in lookup:ds[seed].append(b-lookup[key])
                if ds:contrasts.append(contrast({k:np.mean(x) for k,x in ds.items()},f,"M"+adapter+" minus "+baseline))
    internal=[]
    for f in ("S0","S1","S2","S3"):
        for m,control in (("B3","B1"),("B2-count","B2")):
            ds=defaultdict(list)
            for (fam,v,method,seed),b in lookup.items():
                key=(f,v,control,seed)
                if fam==f and method==m and key in lookup:ds[seed].append(b-lookup[key])
            if ds:internal.append(contrast({k:np.mean(x) for k,x in ds.items()},f,m+" minus "+control))
    write("count-paired",internal)
    write("custom-paired",effects);write("planner-paired",contrasts)
    if contrasts:
        fig,ax=plt.subplots(figsize=(8,5))
        for i,comp in enumerate(sorted({r["comparison"] for r in contrasts})):
            rs=[r for r in contrasts if r["comparison"]==comp]
            ax.errorbar([int(r["setting"][1:])+.06*i for r in rs],[r["difference"] for r in rs],
                       yerr=[[r["difference"]-r["low"] for r in rs],[r["high"]-r["difference"] for r in rs]],fmt="o",label=comp,capsize=3)
        ax.axhline(0,color="grey");ax.set_xticks(range(4),["S0","S1","S2","S3"]);ax.set_ylabel("Paired completion difference");ax.legend()
        fig.tight_layout();fig.savefig(OUT/"planner-differences.png");plt.close(fig)
    if summary:
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for ax,f,flags in [(axes[0],"S0",FLAGS[:3]),(axes[1],"S4",FLAGS)]:
            for r in summary:
                if r["split"]=="locked" and r["family"]==f:
                    ax.plot(range(len(flags)),[r[k]/r["n"] for k in flags],marker=".",label=r["method"])
            ax.set_xticks(range(len(flags)),["Wood","Table","Wood tool","Stone","Ready","Stone tool"][:len(flags)],rotation=30)
            ax.set_ylim(-.04,1.04);ax.set_title(f+" ordinary starts")
            if ax.lines:ax.legend(fontsize=8)
        axes[0].set_ylabel("Fraction reaching milestone")
        fig.tight_layout();fig.savefig(OUT/"milestones.png");plt.close(fig)

if __name__=="__main__":main()
