"""Always-readable first paint for browser previews, print and script-disabled viewers."""
from html import escape

from .artifacts import number


def label(value):
    return escape(str(value))


def metric(value, percent=False):
    if number(value) is None:
        return "—"
    if percent:
        return f"{value * 100:.1f}".removesuffix(".0") + "%"
    return f"{value:.4g}"


def trend(rows, key):
    values = [r[key] for r in rows if number(r.get(key)) is not None]
    if len(values) < 2:
        return ""
    low, high = min(values), max(values)
    points = " ".join(f"{2 + 96*i/(len(values)-1):.2f},{(23 - 20*(v-low)/(high-low) if high > low else 13):.2f}"
                      for i, v in enumerate(values))
    return ('<svg viewBox="0 0 100 26" width="100" height="26" aria-hidden="true">'
            f'<polyline points="{points}" fill="none" stroke="currentColor" stroke-width="2"/></svg>')


def preview(data):
    """Use actual recorded rates and losses even if no canvas can be created."""
    parts = []
    for task in ("lift", "stack"):
        reports = [r for r in data["evaluations"] if r.get("task") == task]
        runs = [r for r in data["runs"] if r.get("task") == task]
        if not reports and not runs:
            continue
        parts.append(f'<section class="panel"><h2>{task.title()}</h2>')
        # Keep distinct seed blocks and handoffs separate. Prefer autonomous development.
        group = next((g for g in ("development", "confirmation", "test", "pickup_development", "execution",
                                  "validation") if any(r["group"] == g for r in reports)), None)
        if reports:
            group = group or reports[0]["group"]
            rows = [r for r in reports if r["group"] == group]
            if group == "validation":
                rows = list({r.get("run_id") or r["name"]: r for r in rows}.values())
            name = "Latest validation" if group == "validation" else str(group).replace("_", " ").capitalize()
            middle = "Height" if task == "lift" else "Release"
            field = "height_rate" if task == "lift" else "supported_release_rate"
            parts.append(f'<h3>{label(name)}</h3><div class="scroll"><table><thead><tr>'
                         f'<th>Run</th><th>Trials</th><th>Pickup ≤300</th><th>{middle}</th>'
                         '<th>Complete</th></tr></thead><tbody>')
            for row in rows:
                rate = number(row.get("pickup_rate"))
                bar = "" if rate is None else f'<meter min="0" max="1" value="{rate}"></meter>'
                title = label(row["name"])
                if group == "execution":
                    execution = row.get("execution") or {}
                    title += " · " + ("Ensemble" if execution.get("temporal_ensemble")
                                       else "Execute " + label(execution.get("execute", "—")))
                parts.append(f'<tr><td>{title}</td><td>{label(row["total"])}</td>'
                             f'<td>{metric(rate, True)}{bar}</td><td>{metric(row.get(field), True)}</td>'
                             f'<td>{metric(row.get("rate"), True)}</td></tr>')
            parts.append('</tbody></table></div>')
        if runs:
            parts.append('<h3>Training progress</h3>')
            for run in runs:
                rows = run["metrics"]
                if run["stage"] == "ppo":
                    title, fields = "reward", [("reward", "Mean")]
                elif any(number(r.get("train_nll")) is not None for r in rows):
                    title, fields = "NLL", [("train_nll", "Train"), ("validation_nll", "Validation")]
                else:
                    title, fields = "L1", [("train_l1", "Train"), ("validation_l1", "Validation")]
                if any(number(r.get("real_validation_l1")) is not None for r in rows):
                    fields = [("train_l1", "Train"), ("validation_l1", "Sim validation"),
                              ("real_validation_l1", "Real validation")]
                last = rows[-1] if rows else {}
                step = ("Block" if run.get("architecture") == "lerobot_act" else
                        "Update" if run["stage"] == "ppo" else "Epoch")
                parts.append(f'<div class="preview-run"><strong>{label(run["name"])}</strong>'
                             f'<span>{step} {label(last.get("step", "—"))}</span></div><div class="preview-trends">')
                for k, name in fields:
                    parts.append(f'<div>{trend(rows, k)}<span>{name} {title} <b>{metric(last.get(k))}</b></span></div>')
                parts.append("</div>")
        parts.append("</section>")
    if not parts:
        counts = [f'{len(data[k])} {k}' for k in ("checks", "offline", "swaps", "replays", "paired", "history")
                  if data.get(k)]
        parts.append('<p class="panel">' + (" · ".join(counts) or "Waiting for a Lift or Stack run.") + "</p>")
    return "".join(parts)
