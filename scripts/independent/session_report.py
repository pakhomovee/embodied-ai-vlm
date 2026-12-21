"""Publish paired center errors and native-resolution comparisons."""

import json
import shutil

import numpy as np

from scripts.geometry_samples import frame
from scripts.paired_arm.common import ROOT

from .overhead_report import summarize
from .session_fit import DEST, SIDES


def main():
    report = json.loads((DEST / "fit.json").read_text())
    base = json.loads((DEST / "control.json").read_text())
    data = json.loads((DEST / "renders.json").read_text())
    assert len(base) == len(data) == 160
    for a, b in zip(data, base, strict=True):
        assert a["file"] == b["file"]
        a["old"] = a["before"]
        a["before"] = b["after"]
        shutil.copyfile(
            frame("sort", a["episode"], a["side"] + "_wrist", a["t"]),
            DEST / ("real-" + a["file"] + ".png"),
        )
    v = np.array([[a["old"], a["before"]] for a in data], float)
    report["control_difference"] = float(np.nanmax(abs(v[:, 0] - v[:, 1])))
    np.testing.assert_allclose(v[:, 0], v[:, 1], atol=0.2)
    assert all(
        x["profile"] == ("sort_A" if x["episode"] < 49 else "sort_B")
        for x in report["sessions"]
    )
    table = ""
    for s in SIDES:
        for p in ["sort_A", "sort_B"]:
            rows = [a for a in data if a["side"] == s and a["profile"] == p]
            x, y, e = np.array(
                [[a["before"], a["after"], a["episode"]] for a in rows], float
            ).T
            d = summarize(x, y, e)
            report[s][p] = d
            print(s, p, d)
            table += (
                "<tr>"
                + "".join(
                    f"<td>{x}</td>"
                    for x in [
                        s,
                        p[-1],
                        d["before"][0],
                        *[
                            f"{d[k][j]:.2f}"
                            for j in (1, 2)
                            for k in ("before", "after")
                        ],
                        d["improved"],
                    ]
                )
                + "</tr>"
            )
    report["frames"] = data
    (ROOT / "experiments/records/sort-session-fit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    page = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>Sort wrist comparison</title><style>
body{max-width:1450px;margin:3% auto;padding:0 2%;font:16px/1.5 system-ui;color:#173b39;background:#faf9f5}
h1{border-top:5px solid #197269;padding-top:12px}table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:7px;border-bottom:1px solid #bfd2ce;text-align:right}
main{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}figure{margin:0}img{width:100%}select,button{padding:6px;margin:15px 3px;background:white;border-radius:4px;border:1px solid #9db4b1;font:inherit}
@media(max-width:750px){main{grid-template-columns:1fr}}
</style><h1>Sort · Fixed wrist calibration</h1>
<p>Overhead A covers episodes 0–48. Overhead B covers 49–99. Each arm uses the same wrist parameters in both sessions. Before uses the unified calibration. After shows the experimental fit.</p>
<div style="overflow:auto"><table><tr><th>Wrist</th><th>Session</th><th>Frames</th><th>Median before</th><th>After</th><th>P90 before</th><th>After</th><th>Episodes improved / 10</th></tr>TABLE</table></div>
<p>Errors measure visible cube center distance in pixels on matched frames. Cube positions are frozen at initialization. Occlusion and actual movement can both affect this measurement.</p>
<select id="arm"><option>left</option><option>right</option></select>
<select id="session"><option>sort_A</option><option>sort_B</option></select>
<button id="prev">←</button><button id="next">→</button><select id="sample"></select>
<main id="panels"></main>
<script>
const data=DATA, el=id=>document.getElementById(id), sel=el('sample');let list;
function show(){let a=list[sel.selectedIndex];el('panels').innerHTML=['real-','base-',''].map((k,i)=>'<figure><figcaption>'+['Original', 'Before · '+(a.before?.toFixed(2)??'missing')+' px','After · '+(a.after?.toFixed(2)??'missing')+' px'][i]+'</figcaption><img src="'+k+a.file+(i===0?'.png':'')+'"></figure>').join('')}
function reset(){list=data.filter(a=>a.side===el('arm').value&&a.profile===el('session').value);sel.innerHTML='';list.forEach(a=>sel.add(new Option('Episode '+a.episode+' · frame '+a.t)));show()}
el('arm').onchange=el('session').onchange=reset;sel.onchange=show;
function move(i){sel.selectedIndex=(sel.selectedIndex+i+list.length)%list.length;show()}
el('prev').onclick=()=>move(-1);el('next').onclick=()=>move(1);reset()
</script>"""
    (DEST / "index.html").write_text(
        page.replace("TABLE", table).replace("DATA", json.dumps(data))
    )


if __name__ == "__main__":
    main()
