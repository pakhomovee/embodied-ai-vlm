"""Render the course checkpoint and evaluation report from returned episodes."""
import csv
import json
from collections import Counter
from pathlib import Path
import numpy as np
from .analysis import ROOT, OUT


def display(cell):
    value=str(cell)
    for base in ("B4","M","TTAA","TAA","TATA"):
        for suffix in ("37","91","revision"):
            if value==base+suffix:return base+" ("+suffix+")"
    return value

def table(columns, rows):
    return "\n".join(["| "+" | ".join(columns)+" |","|"+"|".join(["---"]*len(columns))+"|",
                      *["| "+" | ".join(map(display,r))+" |" for r in rows]])
def read(name):
    p=OUT/(name+".csv")
    return list(csv.DictReader(p.open())) if p.exists() else []
def fmt(r):
    return f"{r['success']}/{r['n']}" if r else "pending"


def main():
    data=read("completion");episodes=read("episodes")
    rows={(r["family"],r["variant"],r["method"]):r for r in data if r["split"]=="locked"}
    costs={"B1":"RGB, goal, previous action · 714 updates","B2":"same + recurrent memory · 740 cumulative updates",
           "B3":"B1 + pixel wood count · 256 head updates","B2-count":"B2 + count · 256 head updates",
           "PPO":"local symbolic state, survival reward · 1B environment frames"}
    for s in ("37","91"):
        costs["B4"+s]="RGB + count + generated plan · LoRA 480 updates, h0"
        costs["M"+s]="same + generated thought · LoRA 480 updates, 3/3/1 tokens"
    s0=[];custom=[]
    methods=list(costs)
    for m in methods:
        r=rows.get(("S0","ordinary",m))
        s0.append([m,costs[m],*(f"{r[k]}/{r['n']}" if r else "pending" for k in ("by32","by64","by128")),
                   f"{float(r['seconds'])/int(r['n']):.2f}" if r else "—"])
        custom.append([m,*(fmt(rows.get((f,v,m))) for f,v in [("S1","zero"),("S1","three"),("S1","one-empty"),("S1","one-table"),("S2","clear"),("S2","barrier"),("S3","open"),("S3","dead-end")])])
    stats=Counter(r["split"] for r in episodes)
    body=["# Craftax Classic on unused maps",f"Returned primary and repeated-sampling trajectories: {dict(stats)}. Counts below use one sampling key per map. Each denominator is the number of returned eligible starts for that cell.",
          "## Ordinary wooden pickaxe",table(["Policy","Inputs and training","32 actions","64 actions","128 actions","Mean episode s"],s0),
          "Giving the original CNN the wood readout raised ordinary completion from 40/50 to 44/50. The paired 95% map-bootstrap interval for the eight-percentage-point gain is +2 to +16 points. The corresponding GRU change was −2 points (−14 to +10). The stronger effect was on the clear S2 route, where B3 reached 19/20 and B1 reached 0/20. Both scored 0/20 at the barrier. [Inventory-control comparisons](tables/count-paired.csv)",
          "Elapsed times include evaluator work and startup. The rollout cache can favor the second policy on the same map. Use the uncached serial/overlap subset for deployment timing. The game advances on each executed action.",
          "## Controlled wooden tasks",table(["Policy","Zero","Three","One, empty","One, table","Clear","Barrier","Open","Dead end"],custom),
          "All 530 attempted starts were retained. Each custom pair shares a native map, nuisance state, previous NOOP and transition random stream. S1 edits a 5×5 grass patch with three trees. S2 begins with two wood and an enclosed visible tree. Its L-shaped water barrier increases the teacher route from five to eight actions. S3 has a second passage and a mirrored or rotated layout. The teacher takes eight actions on the open route and twelve around the dead end. Entry, visibility of the obstructing tile, retreat, subsequent collection and final crafting are recorded separately. CPU policies B1 and B3 have one previous action of history. B2 carries GRU state. The language arms refresh the current image and carry the initial plan and previous move.",
          "On the 20 locked S3 dead ends, the GRU saw the obstructing location on 14 maps, entered the direct corridor on nine and returned to the mouth after exposure on four. It acquired wood after retreat on zero. The original CNN saw the obstruction and entered the corridor on 15 maps and returned on zero. This identifies where recovery broke down; the remaining starts provide no evidence that the agent ignored a visible dead end.",
          "The S1 inventory and table combinations appeared in adaptation on earlier maps, including previous NOOP after placement. S2/S3 use familiar Craftax movement and collision in constructed layouts. New maps and longer teacher routes support a layout-transfer test. They do not establish a new mechanic.",
          "## Stone progress",table(["Policy","Wood tool","Stone mined","Craft-ready","Stone tool by 256"],[[r['method'],*(f"{r[k]}/{r['n']}" for k in ("MAKE_WOOD_PICKAXE","COLLECT_STONE","stone-ready","success"))] for (f,v,m),r in rows.items() if f=="S4"]),
          "B1 and B2 were trained with wooden and stone goals. The separate late-wood-defer CNN adds 128 updates on stone demonstrations. The language adaptation was trained for wood.",
          "![Native milestones](tables/milestones.png)",
          "## What the planner changes"]
    paired=read("planner-paired")
    controls=[r for r in data if r["split"]=="dev" and r["method"] in ("TATA37","TAA37","TTAA37")]
    if controls:
        body+=["Real-token schedule controls on the first two development maps per family",
               table(["Family","Variant","Schedule","Completion","Generated tokens","Actions"],[
                   [r["family"],r["variant"],r["method"],fmt(r),r["tokens"],r["actions"]] for r in controls])]
    matched={}
    for r in episodes:
        if r["split"]=="locked" and r["family"]=="S0" and r["sample"]=="30":
            matched.setdefault(r["seed"],{})[r["method"]]=int(r["success"])
    for suffix in ("37","91"):
        arms=["B1","B2","B3","B4"+suffix,"M"+suffix]
        valid=[v for v in matched.values() if all(m in v for m in arms)]
        if valid:
            counts=", ".join(f"{display(m)} {sum(v[m] for v in valid)}/{len(valid)}" for m in arms)
            gained=sum(v[arms[-1]]>v[arms[-2]] for v in valid)
            lost=sum(v[arms[-1]]<v[arms[-2]] for v in valid)
            body.append(f"On exactly the same ordinary maps: {counts}. Relative to h0, thought generation gained {gained} completions and lost {lost}.")
    if paired:
        body+=["![Paired map comparisons](tables/planner-differences.png)",
               table(["Family","Comparison","Base maps","Difference (percentage points)","95% map-bootstrap interval"],[[r["setting"],r["comparison"],r["base_maps"],f"{100*float(r['difference']):+.1f}",f"{100*float(r['low']):+.1f} to {100*float(r['high']):+.1f}"] for r in paired])]
    body+=["Two independently fitted adapter/projection pairs share the pretrained model and base CNN. The within-family difference averages variants on each map before resampling maps. A zero-width interval can occur when all observed differences agree.",
           "On pilot barrier map 430000 both M37 and B437 wrote “collect wood; place table; craft wooden pickaxe.” M37 produced “collect wood” on its first two dispatches and used DO twice, then RIGHT on the one-token dispatch. The teacher opens with UP around the barrier. B437 alternated RIGHT and DO. Both exhausted 128 actions. On the matching clear layout both crafted in five actions. The stage was appropriate, but the planner and action interface failed to select the first detour move.",
           "## Reader and inference audit"]
    total=sum(int(r["actions"]) for r in episodes)
    unknown=sum(int(r["reader_unknown"]) for r in episodes)
    wrong=sum(int(r["reader_wrong"]) for r in episodes)
    body+=[f"Across {total:,} observations, the HUD template returned unknown on {unknown:,}. Disagreements with the evaluator contract (exact count at 0–3, unknown above three): {wrong:,}. Only the pixel-derived value entered the readout arms.",
           "An independent CPU replay of the old warm-up found that changing the inventory scalar from weakly typed to explicit int32 triggered a new JAX step compilation taking 7.18 s. Repeating the signature took 1.77 ms. This reproduces a mechanism for large stalls. The historical T4 stall did not record its compiler signature. The current runner warms three steps from a restored state per family. The timing CSV reports component durations including their synchronization. Explicit CUDA barrier time, when measured, is included in the enclosing preprocessing and vision durations. Other synchronous transfers are charged to their producing component."]
    prof=read("timing-profile")
    if prof:
        lookup={(r["job"],r["id"],r["overlap"]):r for r in prof}
        pairs=[(r,lookup[(job,uid,"True")]) for (job,uid,b),r in lookup.items() if b=="False" and (job,uid,"True") in lookup]
        if pairs:
            s,o=zip(*pairs)
            body.append(f"Uncached matched timing on {len(s)} starts: total serial {sum(float(r['seconds']) for r in s):.2f} s, overlapped CPU/GPU {sum(float(r['seconds']) for r in o):.2f} s. Median paired episode saving {np.median([float(x['seconds'])-float(y['seconds']) for x,y in pairs]):.3f} s. Longest dispatch interval {max(float(r['max_ms']) for r in s):.1f} ms serial and {max(float(r['max_ms']) for r in o):.1f} ms overlapped, including startup.")
    measures=[]
    for m in methods:
        rs=[r for r in episodes if r["split"]=="locked" and r["family"]=="S0" and r["method"]==m]
        if rs:
            measures.append([m,len(rs),f"{np.mean([float(r['startup']) for r in rs]):.3f}",
                             f"{np.median([float(r['median_ms']) for r in rs]):.1f}",
                             f"{np.median([float(r['p95_ms']) for r in rs]):.1f}",
                             f"{max(float(r['max_ms']) for r in rs):.1f}",sum(int(r["thought_calls"]) for r in rs),
                             sum(int(r["tokens"]) for r in rs)])
    body+=[table(["Ordinary controller","Episodes","Mean startup s","Typical median ms","Typical p95 ms","Worst wait ms","Thought calls","Tokens"],measures)]
    if paired:
        diag=[]
        for m in ("M37","M91"):
            for fam in ("S0","S1","S2","S3"):
                rs=[r for r in episodes if r["split"]=="locked" and r["method"]==m and r["family"]==fam]
                if rs:diag.append([fam,m,*(sum(int(r[k]) for r in rs) for k in ("thought_calls","corrected_h0","spoiled_h0","corrected_cnn","spoiled_cnn"))])
        body+=["Exact teacher move agreement on visited frames. These counterfactual actions were scored at dispatch. Multiple moves can reach the same milestone.",
               table(["Family","Adapter","Thought dispatches","Gained vs h0","Lost vs h0","Gained vs CNN","Lost vs CNN"],diag)]
    device_hours=Counter()
    for path in ROOT.parent.glob("jobs/t4-*/results/night-ledger.json"):
        entry=json.loads(path.read_text())
        device_hours[entry["gpu"]]+=entry["hours"]
    measured=", ".join(f"{name} {hours:.3f} h" for name,hours in sorted(device_hours.items()))
    body+=[f"Measured worker hours by GPU model: {measured}. Job 18 failed returning its archive and ledger, so its exact additional GPU time is unknown. Its development maps and profiling commands were resubmitted in shards. No RTX 5090 use. The initial pilot-based forecast including shard overhead was 10.30 T4-hours. VM episode-wall time sums to {sum(float(r['seconds']) for r in episodes if r['method'] in ('B1','B2','B3','B2-count','stone-CNN','PPO'))/3600:.3f} hours, exclusive of warm-up, data generation and fitting.",
           "## Public reference",
           "The released 512-wide PPO-RNN has a broad survival objective and one billion environment frames of training. It reads local symbolic state with explicit inventory. The pinned release reports 18.78 first-life reward over 256 environments. The matched tool-completion denominator is independent of that metric."]
    if (ROOT.parents[1]/"gpu-queue/status.json").exists():
        queue=json.loads((ROOT.parents[1]/"gpu-queue/status.json").read_text())
        night=[r for r in queue if r["id"]>=17 and (ROOT.parents[1]/"gpu-queue"/(r["sha"]+".bundle")).exists()]
        ledger=[]
        for r in night:
            p=ROOT.parent/"jobs"/f"t4-{r['id']}"/"results/night-ledger.json"
            ledger.append(dict(id=r["id"],sha=r["sha"],status=r["status"],error=r["error"],
                               measured_worker_hours=json.loads(p.read_text())["hours"] if p.exists() else None))
        (ROOT/"resource-ledger.json").write_text(json.dumps(ledger,indent=2))
    else:
        ledger=json.loads((ROOT/"resource-ledger.json").read_text())
    failed_allocations=[r for r in ledger if r["status"]=="failed" and "'new'" in str(r["error"])]
    if failed_allocations and not any(r["status"] in ("running","verified") for r in ledger):
        body.insert(2,f"**Compute status.** The queue drained after {len(failed_allocations)} T4 allocation failures. The final two requests, jobs 58 and 59, were cancelled before dispatch. The coordinator reported a nonzero exit from Colab session creation. Job 18 separately failed while returning its archive. The tables below include any results subsequently returned by manual runs. [Device ledger](resource-ledger.json) · [Resume commands](RUN.md)")
    if not any(r['method']=='PPO' for r in episodes):
        body+=["Public rollout pending. The pinned release metadata and compatible restore function were retrieved. The VM could not fetch the two Orbax data blobs from the Hugging Face storage CDN. Their SHA-256 digests begin 25bead7246dc and f2e86dd7454e. No public trajectory or native reproduction is available for comparison."]
    body+=["The reset audit found different initial RGB views on all 50 S2 pairs and identical initial views on all 50 S3 pairs. A policy cannot distinguish the two S3 paths from the start frame alone. The route diagnostics count dead-end exposure only once the obstructing location enters the local field of view. All 530 states matched their manifest hashes. The symbolic input was verified as 1,345 float32 values. [Reset audit](validation.json)"]
    revised=[r for r in data if r["split"]=="revision"]
    if revised:
        body+=["## Confirmation after development-guided adaptation",
               table(["Family","Variant","Controller","Success","Actions","Generated tokens"],[
                   [r["family"],r["variant"],r["method"],fmt(r),r["actions"],r["tokens"]] for r in revised])]
    missing=[]
    for f,expected in (("S0",50),("S1",80),("S2",40),("S3",40)):
        for m in ("B437","M37","B491","M91"):
            returned=sum(int(r["n"]) for r in data if (r["split"],r["family"],r["method"])==("locked",f,m))
            if returned<expected:missing.append([f,m,returned,expected])
    if missing:
        body+=["## Outstanding locked trajectories",table(["Setting","Controller","Returned","Declared"],missing),
               "Shards that failed to start or return data have no measured outcome. The table uses all returned maps for each arm. [Queue outcomes and device ledgers](resource-ledger.json)"]
    if any(r["method"]=="Mrevision" for r in revised):
        vs={(r["variant"],r["method"]):int(r["success"]) for r in revised}
        decision=json.loads((ROOT/"revision-decision.json").read_text())
        alt="barrier" if decision["family"]=="S2" else "one-table"
        ctrl="clear" if decision["family"]=="S2" else "one-empty"
        before=vs[alt,"M37"];after=vs[alt,"Mrevision"]
        change=after-before
        choice=("Advance the revised controller to a larger confirmation." if change>0 and vs[ctrl,"Mrevision"]>=vs[ctrl,"M37"] else
                "Retain the frozen reference and keep the route-specific revision experimental.")
        body += [f"**Decision.** {choice} On eight matched reserved {alt} cases the revision completed {after}/8 versus {before}/8 for adapted37. On the paired {ctrl} cases it completed {vs[ctrl,'Mrevision']}/8 versus {vs[ctrl,'M37']}/8. These maps assess the same constructed geometry. The development examples guided training and cannot serve as confirmation."]
    else:
        full=[v for v in matched.values() if "B437" in v and "M37" in v]
        if full and sum(v["B437"] for v in full)>=sum(v["M37"] for v in full):
            body+=["**Current decision.** Use h0 as the simpler language-controller reference and retain the count-conditioned CNN as the ordinary-task baseline. On the returned matched maps extra tokens added no net completions. Keep the 3/3/1 schedule experimental until route-grounded adaptation improves reserved-map outcomes. The revision trainer is implemented; its checkpoint and confirmation scores are pending."]
        else:
            body+=["**Current decision.** Keep the frozen controllers as references and target the observed route-execution failure in development. Reserved-map revision results are pending."]
    body+=["## Artifacts","[Raw episode index](tables/episodes.csv) · [All completion curves](tables/completion.csv) · [Paired custom effects](tables/custom-paired.csv) · [Route diagnostics](tables/routes.csv) · [Replay selection and sources](replays/index.json) · [Model manifest](manifest.json) · [Frozen protocol](protocol.md) · [Run commands](RUN.md)"]
    (ROOT/"REPORT.md").write_text("\n\n".join(body)+"\n")
    course=["# Course checkpoint — grounded thought and action in Craftax Classic",
            "**Team** [Member 1] · [Member 2] · [Member 3] · [Member 4]",
            "We test whether generating a short instruction improves native wooden-pickaxe completion over the same planner at its prompt state. A learned projection adds the adapted SmolVLM state to the 17 logits of a pixel behavior-cloning policy. Our primary schedule generates up to three, three and one new tokens before successive actions. The updated game frame and previous executed action enter each new thought segment.",
            f"We froze 530 native state snapshots and verified custom routes with a teacher. The benchmark has {stats['dev']} returned development and {stats['locked']} returned locked trajectories. Each policy plays from identical restored states. The count reader reports unknown outside its verified range. The local symbolic PPO reference has a different objective and representation.",
            table(["Locked controller","Ordinary wood, 128","Clear route","Blocked route"],[[m,fmt(rows.get(("S0","ordinary",m))),fmt(rows.get(("S2","clear",m))),fmt(rows.get(("S2","barrier",m)))] for m in ("B1","B2","B3","B437","M37","B491","M91")]),
            "On pilot map 430000 the language agent named the correct stage and crafted on the clear route. With the visible barrier it repeatedly interacted or moved toward water for 128 actions. A directional instruction grounded in the current screen is a concrete training target. Both layout variants use standard Craftax mechanics.",
            "**Remaining course schedule.** Week 1 freezes controls and closes the public restoration check. Week 2 evaluates the targeted adapter and refitted projection on reserved maps. Week 3 tests timing and reviews matched failures. Week 4 freezes the final system for official evaluation and presentation.",
            "[Full evaluation, figures and methods](REPORT.md)"]
    if matched:
        common=[v for v in matched.values() if all(m in v for m in ("B3","B437","M37"))]
        if common:
            course.insert(-2,f"On {len(common)} common ordinary maps the count-conditioned CNN crafted {sum(v['B3'] for v in common)} tools, h0 crafted {sum(v['B437'] for v in common)}, and the 3/3/1 schedule crafted {sum(v['M37'] for v in common)}. Keep h0 as the language reference while the matched route comparison is incomplete.")
    (ROOT/"COURSE_CHECKPOINT.md").write_text("\n\n".join(course)+"\n")

if __name__=="__main__":main()
