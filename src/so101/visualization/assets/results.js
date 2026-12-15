"use strict";

// Shared study data drives the standalone dashboard, live viewer and downloads.
let page = null;
let cohort = null;
let reference = null;
let measure = "pickup_rate";
let selectedProbe = null;
let trialRun = null;
let selectedSeed = null;
const groupNames = {
  development: "Development · task checkpoint", pickup_development: "Development · pickup checkpoint",
  execution: "Execution sweep", validation: "Checkpoint selection", diagnose: "Diagnostic seeds",
  evaluation: "Standalone evaluation", confirmation: "Confirmation", test: "Held-out test",
  "handoff-grasp": "Expert handoff · grasp", "handoff-pickup": "Expert handoff · pickup",
  "handoff-height": "Expert handoff · height",
};
const measures = {
  pickup_rate: "Pickup by step 300", rate: "Task completion", early_pickup: "Pickup by step 225",
  any_pickup_rate: "Pickup at any step", contact_rate: "Contact", grasp_rate: "Grasp", height_rate: "Height by step 300",
  supported_release_rate: "Supported release", clip_rate: "Clipped commands", stalled: "Stalled episodes",
};

function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = element("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

function actionButton(label, fn) {
  const btn = element("button", "action", label);
  btn.type = "button";
  btn.onclick = fn;
  return btn;
}

function saveChartButton(canvas, title, caption, lines = []) {
  return actionButton("Save PNG ↓", () => {
    const out = element("canvas");
    const width = Math.max(1000, canvas.width);
    const scale = width / 1000;
    const h = canvas.height * 1000 / canvas.width;
    const extra = lines.length ? 115 : 93;
    out.width = width;
    out.height = Math.ceil((extra + h + 18) * scale);
    const ctx = out.getContext("2d");
    ctx.scale(scale, scale);
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, 1000, extra + h + 20);
    const [context, note] = caption();
    ctx.fillStyle = color("muted");
    ctx.font = "600 14px system-ui";
    ctx.fillText("SO-101    /    " + context, 24, 26, 952);
    ctx.fillStyle = color("ink");
    ctx.font = "bold 26px system-ui";
    ctx.fillText(title, 24, 58, 952);
    ctx.font = "14px system-ui";
    if (lines.length) {
      let x = 24;
      for (const line of lines) {
        ctx.fillStyle = line.color;
        ctx.fillRect(x, 81, 15, 4);
        ctx.fillStyle = color("muted");
        ctx.fillText(line.label, x + 20, 88);
        x += 42 + ctx.measureText(line.label).width;
      }
    } else {
      ctx.fillStyle = color("muted");
      ctx.fillText(note, 24, 82, 952);
    }
    ctx.drawImage(canvas, 0, extra, 1000, h);
    out.toBlob(blob => download(blob, [context, title].join("-").toLowerCase().replace(/[^a-z0-9]+/g, "-") + ".png"));
  });
}

function csvDownload(rows, name) {
  const fields = [...new Set(rows.flatMap(row => Object.keys(row)))];
  function csv(value) {
    let v = value == null ? "" : typeof value === "object" ? JSON.stringify(value) : String(value);
    if (typeof value === "string" && /^\s*[=+@-]/.test(v)) v = "'" + v;
    return '"' + v.replaceAll('"', '""') + '"';
  }
  const lines = [fields.map(csv).join(","), ...rows.map(row => fields.map(k => csv(row[k])).join(","))];
  download(new Blob(["\ufeff" + lines.join("\r\n")], {type: "text/csv;charset=utf-8"}), name + ".csv");
}

function selector(label, options, value, change) {
  const parent = element("label", "picker", label);
  const select = element("select");
  for (const [key, name] of options) select.add(new Option(name, key));
  select.value = value;
  select.onchange = () => { change(select.value); render(); };
  parent.append(select);
  return parent;
}

function panel(parent, title, caption, ...buttons) {
  const section = element("section", "panel");
  const heading = element("div", "panel-heading");
  const text = element("div");
  text.append(element("h2", "", title));
  if (caption) text.append(element("p", "", caption));
  const actions = element("div", "actions");
  actions.append(...buttons);
  heading.append(text, actions);
  section.append(heading);
  parent.append(section);
  return section;
}

function scrollTable(parent, headers, rows) {
  const scroll = element("div", "scroll");
  scroll.append(table(headers, rows));
  parent.append(scroll);
}

function modeLabel(row) {
  if (row.execution.temporal_ensemble) return "Ensemble";
  return row.execution.execute ? "Execute " + row.execution.execute : "";
}

function rowLabel(row) {
  if (row.group === "execution") return modeLabel(row) || row.name;
  return row.name + (row.step ? " · " + (row.stage === "dagger" ? "round " : "epoch ") + row.step : "");
}

function wilson(rate, count) {
  const z = 1.96, c = z*z/count;
  const mid = (rate + c/2) / (1 + c);
  const spread = z * Math.sqrt((rate*(1-rate) + c/4)/count) / (1+c);
  return [Math.max(0, mid-spread), Math.min(1, mid+spread)];
}

function paired(row, base, field) {
  if (row.handoff || base.handoff || !row.verified || !base.verified ||
      !row.protocol || row.protocol !== base.protocol || row.total !== base.total ||
      row.episodes.length !== row.total || base.episodes.length !== base.total) return null;
  const original = new Map(base.episodes.map(r => [r.seed, r]));
  if (original.size !== base.total || new Set(row.episodes.map(r => r.seed)).size !== row.total) return null;
  let gains = 0, losses = 0;
  const outcome = trial => field === "rate" ? (trial.reason === "unknown" ? null : trial.reason === "success") :
    field === "height_rate" ? trial.height_success_by_300 : trial.pickup_by_300;
  for (const trial of row.episodes) {
    if (!original.has(trial.seed)) return null;
    const a = outcome(trial), b = outcome(original.get(trial.seed));
    if (typeof a !== "boolean" || typeof b !== "boolean") return null;
    if (a && !b) gains++;
    if (b && !a) losses++;
  }
  return {gains, losses, change: (gains-losses)*100/row.total};
}

function pairedCell(row, base, field) {
  if (row === base) return "Reference";
  const pair = paired(row, base, field);
  if (!pair) return "—";
  const value = pair.change;
  const box = element("span", value > 0 ? "positive" : value < 0 ? "negative" : "",
    (value > 0 ? "+" : "") + fmt(value) + " pp");
  box.append(element("small", "", pair.gains + " gained · " + pair.losses + " lost"));
  return box;
}

function bars(canvas, rows, key, base, confidence, label) {
  const narrow = window.matchMedia("(max-width: 600px)").matches;
  const width = narrow ? 380 : 1100, height = 37 + rows.length * (narrow ? 78 : 52);
  const left = narrow ? 17 : 285, w = narrow ? 342 : 580;
  const right = narrow ? width-4 : left+w+24;
  canvas.width = width * 2;
  canvas.height = height * 2;
  const ctx = canvas.getContext("2d");
  ctx.scale(2, 2);
  ctx.font = "13px system-ui";
  ctx.textAlign = "center";
  for (let i=0; i<=4; i++) {
    const x = left + i*w/4;
    ctx.fillStyle = color("muted");
    ctx.fillText(pct(i/4), x, 16);
    ctx.fillStyle = color("grid");
    ctx.fillRect(x, 24, 1, height-24);
  }
  rows.forEach((row, i) => {
    const y = narrow ? 82 + i*78 : 52 + i*52;
    const rate = row[key];
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    if (narrow) {
      ctx.fillStyle = "#fff";
      ctx.fillRect(0,y-57,width,39);
    }
    ctx.fillStyle = color("ink");
    ctx.font = "600 15px system-ui";
    ctx.fillText(label(row), 5, narrow ? y-45 : y-7, narrow ? 290 : left-25);
    ctx.font = "12px system-ui";
    ctx.fillStyle = color("muted");
    ctx.fillText([row.device?.toUpperCase(), row.total + " episodes"].filter(Boolean).join("  ·  "), 5, narrow ? y-28 : y+11);
    ctx.font = "600 15px system-ui";
    if (narrow) ctx.textAlign = "right";
    if (!Number.isFinite(rate)) return ctx.fillText("—", right, narrow ? y-45 : y);
    ctx.fillStyle = color(row === base && rows.length > 1 ? "violet" : "teal");
    ctx.fillRect(left, y-10, w*rate, 20);
    if (confidence) {
      const [a,b] = wilson(rate, row.total).map(p => left + p*w);
      ctx.fillStyle = color("navy");
      ctx.fillRect(a, y-1, b-a, 2);
      for (const x of [a,b]) ctx.fillRect(x-1, y-6, 2, 12);
    }
    ctx.fillStyle = color("ink");
    ctx.fillText(pct(rate), right, narrow ? y-45 : y);
    ctx.fillStyle = color("muted");
    ctx.font = "13px system-ui";
    if (confidence) ctx.fillText(interval(wilson(rate, row.total)), narrow ? right : left+w+103, narrow ? y-28 : y);
  });
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", measures[key] + ". " + rows.map(row => rowLabel(row) + " " + pct(row[key])).join(", "));
}

function showResults(root, all) {
  const available = [...new Set(all.map(r => r.group))];
  const groups = [...new Set([...Object.keys(groupNames), ...available])].filter(k => available.includes(k));
  if (!groups.includes(cohort)) cohort = groups[0];
  const rows = all.filter(row => row.group === cohort);
  const title = groupNames[cohort] || cohort;
  const handoff = cohort.startsWith("handoff");
  const fields = Object.keys(measures).filter(k => (!handoff || ["rate", "clip_rate", "stalled"].includes(k))
    && rows.some(r => Number.isFinite(r[k])));
  if (!fields.includes(measure)) measure = fields[0];
  const id = row => [row.run_id || row.name, row.step, modeLabel(row), row.checkpoint_sha256].join("/");
  const base = rows.find(row => id(row) === reference) ||
    rows.find(row => row.group === "execution" && modeLabel(row) === "Execute 5") ||
    rows.find(row => row.stage === "bc") || rows[0];
  const names = new Map(rows.map(row => [rowLabel(row), 0]));
  for (const row of rows) names.set(rowLabel(row), names.get(rowLabel(row)) + 1);
  const label = row => names.get(rowLabel(row)) > 1 ? row.name + " · " + rowLabel(row) : rowLabel(row);
  const filters = element("div", "filters");
  filters.append(selector("Evaluation", groups.map(key => [key, groupNames[key] || key]), cohort, key => {
    cohort = key;
    reference = null;
  }));
  if (rows.length > 1 && !handoff) {
    filters.append(selector("Reference", rows.map(r => [id(r), label(r)]), id(base), key => { reference = key; }));
  }
  filters.append(actionButton("Summary CSV ↓", () => csvDownload(rows.map(({episodes, ...record}) => record), task+"-"+cohort)));
  root.append(filters);
  if (handoff || cohort === "diagnose") {
    root.append(element("p", "warnings", handoff
      ? "Expert-prefix diagnostic. Success includes a verified expert handoff. Keep these trials separate from autonomous scores."
      : "Selected diagnostic resets. This sample includes known cases and cannot estimate development performance."));
  }
  const canvas = element("canvas");
  const confidence = measure !== "clip_rate";
  const caption = confidence ? "Bars show episode rates. Whiskers show Wilson 95% intervals." :
    "Mean per-episode fraction of commands changed by the limiter.";
  const chart = panel(root, measures[measure], caption,
    selector("Metric", fields.map(key => [key, measures[key]]), measure, key => { measure = key; }),
    saveChartButton(canvas, measures[measure], () => [labels[task] + "  /  " + title, caption]));
  const scroll = element("div", "chart-scroll");
  scroll.append(canvas);
  chart.append(scroll);
  bars(canvas, rows, measure, base, confidence, label);
  watchSize(scroll, () => bars(canvas, rows, measure, base, confidence, label));

  const detail = panel(root, handoff ? "Policy continuation" : "Manipulation stages",
    "Each row uses the same denominator across its stages. Missing measurements appear as a dash.",
    actionButton("Episodes CSV ↓", () => csvDownload(rows.flatMap(r => r.episodes.map(e => ({
      task, group: cohort, run: r.name, step: r.step, checkpoint: r.checkpoint, mode: modeLabel(r), ...e
    }))), task+"-"+cohort+"-episodes")));
  const metrics = handoff ? [] : [["contact_rate","Contact"], ["grasp_rate","Grasp"], ["early_pickup","Pickup ≤225"],
    ["pickup_rate","Pickup ≤300"], task === "lift" ? ["height_rate","Height ≤300"] : ["supported_release_rate","Release"]];
  const compare = rows.length > 1 && !handoff;
  const changes = compare ? [["pickup_rate", "Δ Pickup"], ...(task === "lift" ? [["height_rate", "Δ Height"]] : []),
    ["rate", "Δ Complete"]] : [];
  scrollTable(detail, ["Run", "Trials", ...metrics.map(m => m[1]), "Complete",
    ...changes.map(m => m[1])], rows.map(r => {
    const cell = element("span", "", label(r));
    cell.append(element("small", "", [r.checkpoint, r.selected_epoch ? "epoch " + r.selected_epoch : "",
      r.group === "execution" ? "" : modeLabel(r),
      r.verified ? "" : "Unverified exclusions"].filter(Boolean).join(" · ")));
    return [cell, r.total, ...metrics.map(([k]) => pct(r[k])), r.successes + "/" + r.total,
      ...changes.map(([key]) => pairedCell(r, base, key))];
  }));
  if (compare) detail.append(element("p", "hint",
    "Differences in percentage points use paired seeds against the reference. Dashes indicate incomplete data, unverified exclusions or different protocols."));
  const placement = rows.filter(r => Number.isFinite(r.off_center_episodes));
  if (task === "stack" && placement.length) {
    const corrections = panel(root, "Off-center placements",
      "Off-center trials have red supported on green more than 5 mm from center for at least three consecutive commands after pickup. Current scoring accepts any offset through the stable dwell.");
    scrollTable(corrections, ["Run", "Trials", "Off-center", "Released off-center", "Success among off-center trials", "Stable ≤10 mm", "Task success"],
      placement.map(r => [label(r), r.total, r.off_center_episodes, r.off_center_releases,
        r.off_center_episodes ? r.successes_after_off_center + "/" + r.off_center_episodes + " · " + pct(r.success_given_off_center) : "—",
        Number.isFinite(r.relaxed_stack_rate) ? pct(r.relaxed_stack_rate) : "—", pct(r.rate)]));
  }
  if (!handoff) showEpisodes(root, rows.filter(r => r.episodes.length), label, id);
  if (rows.some(r => [r.clip_rate, r.jitter, r.latency_ms_p95, r.gap].some(Number.isFinite))) {
    const commands = panel(root, "Execution quality", "Latency includes queued calls. Grip gap measures the difference between command and opening.");
    scrollTable(commands, ["Run", "Clipped", "Stalled", "Grip gap (pp)", "Grip losses", "Jitter", "p50 (ms)", "p95 (ms)"],
      rows.map(r => [label(r), pct(r.clip_rate), pct(r.stalled), fmt(r.gap), fmt(r.grip_losses), fmt(r.jitter), fmt(r.latency_ms_p50), fmt(r.latency_ms_p95)]));
  }
}

function showChecks(root, rows) {
  const fits = data.checks.filter(row => row.task === task);
  if (fits.length) {
    scrollTable(panel(root, "One-demonstration check", "The model should reduce the loss by at least 70%."),
      ["Source", "Start", "End", "Reduction", "Result"], fits.map(r => [
        r.name, fmt(r.initial), fmt(r.final), r.initial > 0 && r.final != null ? pct(1-r.final/r.initial) : "—",
        r.passed ? "Passed" : "Failed"]));
  }
  const replays = data.replays.filter(row => row.task === task);
  if (replays.length) {
    const panelNode = panel(root, "Recorded-input replay", "First divergence by field and zero-based control step. Physics replays also compare the simulator against the saved commands.",
      actionButton("Replay CSV ↓", () => csvDownload(replays, task+"-replay")));
    scrollTable(panelNode, ["Source", "Mode", "Seed", "Steps", "First differences", "Max command error"],
      replays.map(r => [r.name, r.mode, r.seed, r.steps, Object.entries(r.first_difference).map(([k,v]) => k+" "+v).join(" · ") || "None", fmt(r.max_abs.issued)]));
    for (const item of data.history.filter(row => row.task === task)) {
      panelNode.append(element("p", "hint", item.name+" · Historical disagreements on "+item.metric+" · "+(item.seeds.join(", ") || "None")));
    }
  }
  const probeKey = r => r.name + (r.epoch ? " · epoch " + r.epoch : "");
  const probes = [...new Set(rows.map(probeKey))];
  if (!probes.length) return;
  if (!probes.includes(selectedProbe)) selectedProbe = probes[probes.length-1];
  const matched = rows.filter(r => probeKey(r) === selectedProbe);
  const subset = matched.filter(r => r.group === "all");
  const offline = panel(root, "Offline command errors", "Mean arm error in degrees across five joints and gripper error in percentage points.",
    selector("Report", probes.map(k => [k,k]), selectedProbe, k => { selectedProbe = k; }),
    actionButton("Offline CSV ↓", () => csvDownload(matched, task+"-offline")));
  const arm = values => values && values.slice(0,5).every(Number.isFinite) ? fmt(values.slice(0,5).reduce((a,b)=>a+b)/5) : "—";
  scrollTable(offline, ["Split", "Horizon", "Starts", "Raw arm", "Limited arm", "Limited grip", "Copy grip", "Clipped", "Direction"],
    subset.map(r => [r.split, r.horizon, r.starts, arm(r.raw_mae), arm(r.limited_mae),
      fmt(r.limited_mae?.[5]), fmt(r.copy_mae?.[5]), pct(r.clip_rate), pct(r.direction_accuracy)]));
  const swaps = data.swaps.filter(r => r.task === task && probeKey(r) === selectedProbe && r.split === "validation");
  if (swaps.length) {
    const sensitivity = panel(root, "Input sensitivity", "Validation chunk L1 after swapping one input between episodes in the same phase. Larger increases suggest greater sensitivity.");
    scrollTable(sensitivity, ["Phase", "Episodes", "Original", "Front swap", "Wrist swap", "Command swap"],
      swaps.map(r => [r.phase.replace("phase/", ""), r.episodes, fmt(r.original), fmt(r.front), fmt(r.wrist), fmt(r.command)]));
  }
}

function showStudy(candidates) {
  const all = data.evaluations.filter(row => row.task === task);
  const probes = data.offline.filter(row => row.task === task);
  const available = [];
  if (all.length) available.push("Results");
  if (candidates.length) available.push("Training");
  if (probes.length || data.checks.some(r => r.task === task) || data.replays.some(r => r.task === task)) available.push("Checks");
  // Follow incoming training data after preflight until a view is explicitly selected.
  const defaultPage = candidates.length && (live || !all.some(r => r.group !== "validation")) ? "Training" : available[0];
  const selected = available.includes(page) ? page : defaultPage;
  byId("pages").replaceChildren(...available.map(name => {
    const btn = element("button", "", name);
    btn.setAttribute("aria-pressed", String(name === selected));
    btn.onclick = () => { page = name; render(); };
    return btn;
  }));
  const root = byId("results");
  root.replaceChildren();
  if (selected === "Training") return false;
  root.hidden = false;
  if (selected === "Results") showResults(root, all);
  else showChecks(root, probes);
  return true;
}

function showEpisodes(root, rows, label, id) {
  if (!rows.length) return;
  const row = rows.find(r => id(r) === trialRun) || rows[0];
  const options = rows.length > 1 ? [selector("Run", rows.map(r => [id(r), label(r)]), id(row), key => { trialRun = key; })] : [];
  const parent = panel(root, "Outcomes by seed", "Select a reset to inspect the furthest recorded stage and timing.", ...options);
  const keys = [
    {label:"No recorded contact", color:"#d1dce7"}, {label:"Contact", color:"#deb06a"},
    {label:"Grasp", color:"#9292cb"}, {label:"Pickup by 300", color:color("violet")},
    {label:"Complete", color:color("teal")}, {label:"No stage data", color:color("slate")},
  ];
  const entries = row.episodes.map(r => {
    const stage = r.reason === "success" ? 4 : r.pickup_by_300 ? 3 :
      r.first_grasp_s != null ? 2 : r.first_contact_s != null ? 1 :
      Number.isFinite(row.contact_rate) ? 0 : 5;
    return {r, stage};
  });
  const tiles = element("div", "tiles");
  const readout = element("div", "trial-readout");
  readout.setAttribute("aria-live", "polite");
  const select = (r, button) => {
    selectedSeed = r.seed;
    tiles.querySelector('[aria-pressed=true]')?.setAttribute("aria-pressed","false");
    button.setAttribute("aria-pressed","true");
    readout.replaceChildren(
      smallMetric("Reset seed", r.seed),
      smallMetric("Outcome", r.reason),
      smallMetric("First contact", unit(r.first_contact_s, "s")),
      smallMetric("First grasp", unit(r.first_grasp_s, "s")),
      smallMetric("First pickup", unit(r.first_pickup_s, "s")),
      task === "lift" ? smallMetric("Longest hold", unit(r.longest_hold_s, "s")) :
        smallMetric("Final offset", unit(r.center_offset_m == null ? null : r.center_offset_m*1000, "mm"))
    );
  };
  const initial = entries.find(e => e.r.seed === selectedSeed) || entries.find(e => e.stage === 4) || entries[0];
  for (const entry of entries) {
    const {r,stage} = entry;
    const button = element("button");
    button.style.backgroundColor = keys[stage].color;
    button.title = "Seed " + r.seed + " · " + keys[stage].label + " · " + r.reason;
    button.setAttribute("aria-label",button.title);
    button.setAttribute("aria-pressed","false");
    button.onclick = () => select(r, button);
    tiles.append(button);
    if (entry === initial) select(r, button);
  }
  const counts = keys.map((k,i) => entries.filter(e => e.stage === i).length);
  parent.append(legend(keys.map((k,i) => ({...k, label: counts[i]+" "+k.label})).filter((k,i)=>counts[i])), tiles, readout);
}
