"use strict";

const byId = id => document.getElementById(id);
const live = document.documentElement.dataset.mode === "live";
// Pre-export servers inject only this script and nest evaluations in each run.
const studyTools = typeof showStudy === "function";
function readStudy(payload) {
  for (const key of ["runs", "evaluations", "offline", "checks", "replays", "swaps", "history", "paired", "warnings"]) {
    if (!Array.isArray(payload[key])) payload[key] = [];
  }
  if (!studyTools || !payload.version) {
    payload.warnings.push(live
      ? "Older viewer detected. Restart only scripts/plot_training.py with the active study directory to see all runs, real validation and downloads. Leave training running."
      : "Older viewer detected. Regenerate this snapshot with the current scripts/plot_training.py for full results.");
  }
  return payload;
}

function trainingRun(run) {
  if (Array.isArray(run.validation)) return run;
  const view = {...run, validation: []};
  for (const row of data.evaluations.filter(row => row.run_id === run.id)) {
    if (row.group === "validation") view.validation.push(row);
    else view[row.group] = row;
  }
  return view;
}

let data = readStudy(JSON.parse(byId("payload").textContent));
let task = null;
let runId = null;
let reportId = null;
let observerList = [];

const theme = getComputedStyle(document.documentElement);
const color = name => theme.getPropertyValue("--" + name).trim();
const outcomeColors = {success: color("teal"), timeout: color("slate"), fall: color("red")};
const labels = {bc: "Behavior cloning", ppo: "PPO", lift: "Lift", stack: "Stack"};
const numeric = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 3});
const percent = new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 1});
const fmt = value => Number.isFinite(value) ? numeric.format(value) : "—";
const pct = value => Number.isFinite(value) ? percent.format(value) : "—";
const unit = (value, units) => Number.isFinite(value) ? fmt(value) + " " + units : "—";
const interval = bounds => bounds ? pct(bounds[0]) + "–" + pct(bounds[1]) : "—";
const axisName = run => run.architecture === "lerobot_act" ? "Block" : run.stage === "bc" ? "Epoch" : "Update";

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function series(key, label, name, dashed = false) {
  return {key, label, color: color(name), dashed};
}

function watchSize(node, draw) {
  if (typeof ResizeObserver === "function") {
    const observer = new ResizeObserver(draw);
    observer.observe(node);
    observerList.push(observer);
  } else {
    window.addEventListener("resize", draw);
    observerList.push({disconnect: () => window.removeEventListener("resize", draw)});
  }
}

function legend(items) {
  const list = element("div", "legend");
  for (const item of items) {
    const swatch = element("span", "swatch");
    if (item.band) swatch.classList.add("band");
    else if (item.dashed) {
      swatch.classList.add("dashed");
      swatch.style.borderColor = item.color;
    } else swatch.style.background = item.color;
    swatch.setAttribute("aria-hidden", "true");
    const entry = element("span", "legend-item");
    entry.append(swatch, element("span", "", item.label));
    list.append(entry);
  }
  return list;
}

function plot(parent, options) {
  const {title, rows, series: lines, yFormat = fmt, range, threshold, band, stacked, select, axis} = options;
  if (!rows.length) {
    parent.append(element("p", "empty", "Waiting for recorded values."));
    return;
  }

  const chart = element("div", "plot");
  const canvas = element("canvas");
  const readout = element("div", "plot-readout");
  const latest = rows[rows.length - 1];
  const values = row => lines.map(line => Number.isFinite(row[line.key])
    ? line.label + " " + yFormat(row[line.key]) : null).filter(Boolean);
  canvas.setAttribute("aria-label", title + ". Latest values. " + values(latest).join(", "));
  canvas.setAttribute("role", "img");
  canvas.tabIndex = 0;
  const tools = element("div", "plot-actions");
  if (studyTools) tools.append(saveChartButton(canvas, title, () => {
    const run = data.runs.find(r => r.id === runId);
    return [labels[task] + "  /  " + run.name, lines.map(line => line.label).join("  ·  ")];
  }, lines));
  chart.append(canvas, readout, tools);
  parent.append(chart);

  const context = canvas.getContext("2d");
  const minX = rows[0].step;
  const maxX = latest.step;
  const plotted = rows.flatMap(row => stacked
    ? [lines.reduce((sum, line) => sum + (row[line.key] || 0), 0)]
    : lines.map(line => row[line.key]).filter(Number.isFinite));
  if (threshold) plotted.push(threshold.value);
  let low = range ? range[0] : Math.min(...plotted);
  let high = range ? range[1] : Math.max(...plotted);
  if (low === high) {
    const pad = Math.abs(low) * .12 || 1;
    low -= pad;
    high += pad;
  } else if (!range) {
    const pad = (high - low) * .09;
    low -= pad;
    high += pad;
  }
  if (stacked) {
    low = 0;
    high = Math.max(4, Math.ceil(high / 4) * 4);
  }

  let active = null;
  let xFor;

  function draw() {
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const ratio = Math.max(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    context.font = "11px system-ui, sans-serif";
    const ticks = Array.from({length: 5}, (_, i) => high - (high - low) * i / 4);
    const left = Math.max(34, ...ticks.map(tick => context.measureText(yFormat(tick)).width + 12));
    const right = width - 18;
    const top = 14;
    const bottom = height - 31;
    xFor = step => minX === maxX ? (left + right) / 2
      : left + 6 + (step - minX) / (maxX - minX) * (right - left - 12);
    const yFor = rate => bottom - (rate - low) / (high - low) * (bottom - top);

    context.lineWidth = 1;
    context.strokeStyle = color("grid");
    context.fillStyle = color("muted");
    context.textBaseline = "middle";
    context.textAlign = "right";
    for (const value of ticks) {
      const y = yFor(value);
      context.beginPath();
      context.moveTo(left, y);
      context.lineTo(right, y);
      context.stroke();
      context.fillText(yFormat(value), left - 7, y);
    }

    context.textAlign = "center";
    const tickCount = width < 410 ? 4 : 7;
    const steps = new Set(Array.from({length: tickCount}, (_, i) =>
      Math.round(minX + (maxX - minX) * i / (tickCount - 1))));
    for (const step of steps) context.fillText(String(step), xFor(step), bottom + 12);
    context.fillText(axis, (left + right) / 2, height - 5);

    if (threshold) {
      const y = yFor(threshold.value);
      context.setLineDash([4, 4]);
      context.strokeStyle = color("orange");
      context.beginPath();
      context.moveTo(left, y);
      context.lineTo(right, y);
      context.stroke();
      context.setLineDash([]);
    }

    if (band) {
      const points = rows.filter(row => row.interval);
      context.fillStyle = color("ribbon");
      context.strokeStyle = color("ribbon");
      if (points.length === 1) {
        const [lo, hi] = points[0].interval;
        context.fillRect(xFor(points[0].step) - 3, yFor(hi), 6, yFor(lo) - yFor(hi));
      } else if (points.length) {
        context.beginPath();
        context.moveTo(xFor(points[0].step), yFor(points[0].interval[1]));
        for (const row of points) context.lineTo(xFor(row.step), yFor(row.interval[1]));
        for (const row of points.slice().reverse()) context.lineTo(xFor(row.step), yFor(row.interval[0]));
        context.closePath();
        context.fill();
      }
    }

    if (stacked) {
      const barWidth = Math.min(24, Math.max(2, (right - left) / rows.length * .62));
      for (const row of rows) {
        let cumulative = 0;
        for (const line of lines) {
          const value = row[line.key] || 0;
          context.fillStyle = line.color;
          context.fillRect(xFor(row.step) - barWidth / 2, yFor(cumulative + value), barWidth,
                           yFor(cumulative) - yFor(cumulative + value));
          cumulative += value;
        }
      }
    } else {
      for (const line of lines) {
        context.strokeStyle = context.fillStyle = line.color;
        context.lineWidth = 2.4;
        context.setLineDash(line.dashed ? [5, 4] : []);
        context.beginPath();
        let started = false;
        for (const row of rows) {
          if (!Number.isFinite(row[line.key])) {
            started = false;
            continue;
          }
          const point = [xFor(row.step), yFor(row[line.key])];
          if (started) context.lineTo(...point);
          else context.moveTo(...point);
          started = true;
        }
        context.stroke();
        context.setLineDash([]);
        if (rows.length <= 40) {
          for (const row of rows) {
            if (!Number.isFinite(row[line.key])) continue;
            context.beginPath();
            context.arc(xFor(row.step), yFor(row[line.key]), row === active ? 5 : 3.2, 0, 2 * Math.PI);
            context.fill();
          }
        }
      }
    }

    if (active) {
      context.lineWidth = 1;
      context.strokeStyle = color("slate");
      context.setLineDash([3, 4]);
      context.beginPath();
      context.moveTo(xFor(active.step), top);
      context.lineTo(xFor(active.step), bottom);
      context.stroke();
      context.setLineDash([]);
    }
    const row = active || latest;
    const entries = [axis + " " + row.step, ...values(row)];
    if (row.total) entries.push(row.successes + "/" + row.total + " successes");
    if (row.interval) entries.push("95% CI " + interval(row.interval));
    readout.textContent = entries.join("  ·  ");
  }

  watchSize(canvas, draw);
  canvas.addEventListener("pointermove", event => {
    if (!xFor) return;
    const x = event.clientX - canvas.getBoundingClientRect().left;
    active = rows.reduce((closest, row) =>
      Math.abs(xFor(row.step) - x) < Math.abs(xFor(closest.step) - x) ? row : closest);
    draw();
  });
  canvas.addEventListener("pointerleave", () => { active = null; draw(); });
  canvas.addEventListener("click", () => { if (select && active) select(active); });
  canvas.addEventListener("keydown", event => {
    if (event.key === "Enter" && select && active) select(active);
    if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    const offset = event.key === "ArrowRight" ? 1 : -1;
    const index = Math.min(rows.length - 1, Math.max(0, rows.indexOf(active || latest) + offset));
    active = rows[index];
    draw();
  });
  draw();
}

function stat(label, value, note, progress) {
  const card = element("div", "stat");
  card.append(element("div", "stat-label", label), element("div", "stat-value", value),
              element("div", "stat-note", note));
  if (progress) {
    const bar = element("progress");
    bar.max = progress[1];
    bar.value = progress[0];
    bar.setAttribute("aria-label", label);
    card.append(bar);
  }
  return card;
}

function median(rows, key, scale = 1) {
  const values = rows.map(row => row[key]).filter(Number.isFinite).sort((a, b) => a - b);
  const mid = Math.floor(values.length / 2);
  if (!values.length) return null;
  return (values.length % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2) * scale;
}

function smallMetric(label, value) {
  const block = element("div");
  block.append(element("div", "metric-label", label), element("strong", "mini-value", value));
  return block;
}

function latestMetrics(parent, run) {
  const row = run.metrics[run.metrics.length - 1];
  if (!row) return;
  const fields = [["train_l1", "Train L1"], ["validation_l1", Number.isFinite(row.real_validation_l1)
    ? "Sim validation L1" : "Validation L1"], ["real_validation_l1", "Real validation L1"],
    ["sim_starts", "Sim starts"], ["real_starts", "Real starts"], ["clean_starts", "Clean starts"],
    ["recovery_starts", "Recovery starts"], ["segment_starts", "Extra segment starts"], ["optimizer_steps", "Optimizer steps"]];
  if (run.dataset.demo_variant === "D2") fields.push(["train_objective", "Weighted L1"]);
  const values = fields.filter(([key]) => Number.isFinite(row[key]));
  if (!values.length) return;
  const strip = element("div", "panel epoch-metrics");
  strip.append(smallMetric("Logged " + axisName(run).toLowerCase(), row.step));
  for (const [key, name] of values) {
    strip.append(smallMetric(name, name.endsWith("L1") ? row[key].toFixed(4) : row[key].toLocaleString()));
  }
  parent.append(strip);
}

function table(headers, rows) {
  const result = element("table");
  const head = result.createTHead().insertRow();
  for (const label of headers) {
    const header = element("th", "", label);
    header.scope = "col";
    head.append(header);
  }
  const body = result.createTBody();
  for (const row of rows) {
    const tr = body.insertRow();
    for (const value of row) {
      const cell = tr.insertCell();
      if (value instanceof Node) cell.append(value);
      else cell.textContent = value;
    }
  }
  return result;
}

function inspect(run) {
  const inspection = byId("inspection");
  const seedsOpen = inspection.querySelector("details")?.open || false;
  inspection.replaceChildren();
  const options = run.validation.map(record => ({id: String(record.step),
    label: "Validation " + axisName(run).toLowerCase() + " " + record.step, record}));
  if (run.development) options.push({id: "development", label: "Development", record: run.development});
  if (run.pickup_development) options.push({id: "pickup_development", label: "Development · pickup checkpoint", record: run.pickup_development});
  if (run.confirmation) options.push({id: "confirmation", label: "Confirmation", record: run.confirmation});
  if (run.test) options.push({id: "test", label: "Held-out test", record: run.test});
  const picker = byId("report");
  byId("report-picker").hidden = !options.length;
  if (!options.length) {
    byId("report-context").textContent = "";
    inspection.append(element("p", "empty", "Waiting for a validation or test report."));
    return;
  }
  const chosen = options.find(option => option.id === reportId) ||
    options.slice().reverse().find(option => option.id !== "test") || options[0];
  picker.replaceChildren(...options.map(option => new Option(option.label, option.id)));
  picker.value = chosen.id;
  const {record} = chosen;
  byId("report-context").textContent = record.step ? "Checkpoint selection seeds" :
    [chosen.label, record.checkpoint].filter(Boolean).join(" · ");
  inspection.append(element("p", "report-number", record.successes + " / " + record.total + " successful"));
  if (record.interval) inspection.append(element("p", "report-interval", "95% Wilson interval  " + interval(record.interval)));
  const lift = run.task === "lift";
  const stages = element("div", "mini-grid");
  for (const [label, rate] of [["Contact", record.contact_rate], ["Grasp", record.grasp_rate],
      ["Pickup by 225", record.early_pickup], ["Pickup by 300", record.pickup_rate],
      lift ? ["5 cm crossing", record.height_rate] : ["Supported release", record.supported_release_rate]]) {
    if (Number.isFinite(rate)) stages.append(smallMetric(label, pct(rate)));
  }
  if (stages.childElementCount) inspection.append(stages);
  if (!record.episodes.length) {
    inspection.append(element("p", "report-note", "Individual episode outcomes unavailable."));
    return;
  }

  const bar = element("div", "outcome-bar");
  const outcomes = new Map([["success", 0], ["timeout", 0], ["fall", 0]]);
  for (const row of record.episodes) outcomes.set(row.reason, (outcomes.get(row.reason) || 0) + 1);
  outcomes.set("success", record.successes);
  const counted = Array.from(outcomes.values()).reduce((a, b) => a + b, 0);
  if (counted < record.total) outcomes.set("unreported", record.total - counted);
  const items = Array.from(outcomes).map(([reason, count]) => {
    const fill = element("span");
    const swatch = Object.hasOwn(outcomeColors, reason) ? outcomeColors[reason] : color("violet");
    fill.style.width = count / record.total * 100 + "%";
    fill.style.background = swatch;
    bar.append(fill);
    return {label: count + " " + reason, color: swatch};
  });
  bar.setAttribute("aria-hidden", "true");
  inspection.append(bar, legend(items));

  const mini = element("div", "mini-grid");
  const thresholds = record.thresholds || {};
  if (lift) {
    mini.append(smallMetric("Median longest hold", unit(median(record.episodes, "longest_hold_s"), "s")));
  } else {
    mini.append(smallMetric("Median final center offset", unit(median(record.episodes, "center_offset_m", 1000), "mm")),
                smallMetric("Median final stable dwell", unit(median(record.episodes, "stable_s"), "s")));
    if (Number.isFinite(record.relaxed_stack_rate)) {
      mini.append(smallMetric("Stable ≤10 mm", Math.round(100 * record.relaxed_stack_rate) + "%"));
    }
    if (Number.isFinite(record.off_center_episodes)) {
      mini.append(smallMetric("Off-center placements", record.off_center_episodes + "/" + record.total),
                  smallMetric("Completed after miss", record.off_center_episodes
                    ? record.successes_after_off_center + "/" + record.off_center_episodes : "—"));
    }
  }
  inspection.append(mini);
  const criteria = lift
    ? (Number.isFinite(thresholds.hold_s) ? ["Hold " + unit(thresholds.hold_s, "s")] : [])
    : [Number.isFinite(thresholds.center_tolerance_m) ? "Center ≤ " + unit(thresholds.center_tolerance_m * 1000, "mm") : null,
       Number.isFinite(thresholds.dwell_s) ? "Dwell " + unit(thresholds.dwell_s, "s") : null].filter(Boolean);
  if (criteria.length) inspection.append(element("p", "report-note", "Success threshold  ·  " + criteria.join("  ·  ")));
  if (lift) {
    const interruptions = new Map();
    for (const row of record.episodes) {
      for (const [reason, count] of Object.entries(row.hold_interruptions || {})) {
        interruptions.set(reason, (interruptions.get(reason) || 0) + count);
      }
    }
    if (interruptions.size) inspection.append(element("p", "report-note", "Hold interruptions  ·  " +
      Array.from(interruptions, ([reason, count]) => reason + " " + count).join("  ·  ")));
  }

  const details = element("details");
  details.open = seedsOpen;
  const scroll = element("div", "seed-table");
  const headers = lift ? ["Seed", "Outcome", "5 cm", "Hold"] : ["Seed", "Outcome", "Offset", "Dwell"];
  scroll.append(table(headers, record.episodes.map(row => [
    row.seed, element("span", "status " + row.reason, row.reason),
    lift ? unit(row.first_crossing_s, "s") : unit(row.center_offset_m === null ? null : row.center_offset_m * 1000, "mm"),
    unit(lift ? row.longest_hold_s : row.stable_s, "s"),
  ])));
  details.append(element("summary", "", "View " + record.episodes.length + " seeds"), scroll);
  inspection.append(details);
}

function metricPanel(parent, run, title, caption, keys, settings = {}) {
  const rows = settings.rows || run.metrics.filter(row => keys.some(key => Number.isFinite(row[key.key])));
  if (!rows.length) return;
  const panel = element("section", settings.full ? "panel full" : "panel");
  const header = element("div", "panel-heading");
  const heading = element("div");
  heading.append(element("h3", "", title), element("p", "", caption));
  header.append(heading);
  panel.append(header);
  if (keys.length > 1) panel.append(legend(keys));
  // Canvas sizing needs a connected, visible panel even on the first frame.
  parent.append(panel);
  plot(panel, {...settings, title, rows, series: keys, axis: axisName(run)});
}

function diagnostics(run) {
  const parent = byId("diagnostics");
  parent.replaceChildren();
  const chunk = run.metrics.some(row => Number.isFinite(row.train_l1) || Number.isFinite(row.validation_l1));
  byId("diagnostics-context").textContent = run.stage === "bc"
    ? (chunk ? "Masked L1 per action chunk" : "Negative log-likelihood per transition")
    : "On-policy rollouts and optimizer updates";
  if (chunk) {
    const mixed = Number.isFinite(run.dataset.real_fraction) || run.metrics.some(row => Number.isFinite(row.real_validation_l1));
    metricPanel(parent, run, "Future command error", run.architecture === "lerobot_act"
      ? "LeRobot ACT uses standardized targets. Validation uses the zero latent."
      : "Normalized absolute L1 after decoding, before limiting. Copy repeats the last command.",
      [series("train_l1", "Train", "teal"), series("validation_l1", mixed ? "Sim validation" : "Validation", "violet"),
       series("copy_l1", mixed ? "Sim copy" : "Copy", "orange", true),
       ...(mixed ? [series("real_validation_l1", "Real validation", "red"),
                    series("real_validation_copy_l1", "Real copy", "slate", true)] : [])], {full: true});
    if (run.representation === "relative" || run.representation === "hybrid") {
      metricPanel(parent, run, "Relative prediction loss",
        "Training uses L1 on offsets from the previous command, scaled by the available motion at each step.",
        [series("train_reconstruction", "Train", "teal"), series("validation_reconstruction", "Validation", "violet")]);
    }
    metricPanel(parent, run, "Acquisition", "Fraction of validation episodes reaching each stage.",
      [series("contact_rate", "Contact", "slate"), series("grasp_rate", "Grasp", "violet"),
       series("early_pickup", "Pickup by 225", "orange"), series("pickup_rate", "Pickup by 300", "teal")],
      {rows: run.validation});
    metricPanel(parent, run, "Command stability", "Clipped control steps and episodes without arm motion.",
      [series("clip_rate", "Clipping", "orange"), series("stalled", "Stalled", "red"),
       series("jitter", "Jitter / slew", "teal")]);
    metricPanel(parent, run, "Grip tracking", "Mean absolute gap between command and measured opening in percentage points.",
      [series("grip_gap_pp", "Gap", "violet")]);
    const phases = run.task === "lift" ? ["approach", "closure", "lift", "hold"] : ["approach", "closure", "lift", "carry", "release"];
    const phaseSeries = prefix => phases.map((key, i) =>
      series(prefix + key, key, ["slate", "teal", "violet", "orange", "red"][i]));
    metricPanel(parent, run, "Gripper error by phase", "First issued command on held-out demonstrations, percentage points.",
      phaseSeries("grip_"));
    metricPanel(parent, run, "Arm error by phase", "First issued command averaged across five arm joints, degrees.",
      phaseSeries("arm_"));
    metricPanel(parent, run, "ACT posterior", "Monitor latent variance and KL divergence for collapse.",
      [series("train_kl", "KL", "violet"), series("train_latent_variance", "Variance", "teal")]);
  } else if (run.stage === "bc") {
    metricPanel(parent, run, "Behavior cloning loss", "Lower means higher demonstrated-action likelihood.",
      [series("train_nll", "Train", "teal"), series("validation_nll", "Validation", "violet", true)], {full: true});
  } else {
    metricPanel(parent, run, "Shaped reward", "Mean reward per collected transition.",
      [series("reward", "Reward", "teal")]);
    metricPanel(parent, run, "Approximate KL", Number.isFinite(run.target_kl)
      ? "Configured target " + fmt(run.target_kl) + " (dashed)." : "Mean estimate per optimizer update.",
      [series("kl", "KL", "violet")],
      {threshold: Number.isFinite(run.target_kl) ? {value: run.target_kl} : null});
    metricPanel(parent, run, "Collection throughput", "Collected transitions per second.",
      [series("collection_steps_s", "Steps/s", "teal")]);
    metricPanel(parent, run, "PPO loss", "Combined policy and value loss.",
      [series("loss", "Loss", "violet")]);
    const outcomes = run.metrics.map(row => ({
      step: row.step, success: row.outcomes.success || 0,
      timeout: row.outcomes.timeout || 0, fall: row.outcomes.fall || 0,
    }));
    if (outcomes.some(row => row.success + row.timeout + row.fall > 0)) {
      metricPanel(parent, run, "Completed training episodes", "Episode outcomes by PPO update.",
        [series("success", "Success", "teal"), series("timeout", "Timeout", "slate"), series("fall", "Fall", "red")],
        {rows: outcomes, stacked: true, full: true});
    }
  }
  if (!parent.childElementCount) parent.append(element("p", "panel empty", "Waiting for the first training metrics."));
}

function render() {
  const interactive = byId("interactive");
  interactive.hidden = false;
  try {
    renderStudy();
    byId("preview").hidden = true;
    byId("head-tools").hidden = false;
  } catch (error) {
    console.error("Could not display the interactive study", error);
    interactive.hidden = true;
    byId("head-tools").hidden = true;
    byId("preview").hidden = false;
    const grid = byId("preview").querySelector(".preview-grid");
    if (!grid.childElementCount || grid.dataset.fallback) {
      grid.dataset.fallback = "true";
      grid.replaceChildren();
      for (const run of data.runs) {
        const panel = element("section", "panel");
        panel.append(element("h2", "", run.name));
        latestMetrics(panel, run);
        grid.append(panel);
      }
    }
    byId("preview").querySelector(".preview-note").textContent =
      "Interactive charts could not load. " + (live ? "Restart only the viewer and reload this page. " : "") + error.message;
  }
}

function renderStudy() {
  for (const observer of observerList) observer.disconnect();
  observerList = [];
  byId("as-of").textContent = "As of " + new Date(data.as_of).toLocaleString(undefined,
    {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", timeZoneName: "short"});
  const warnings = byId("warnings");
  warnings.hidden = !data.warnings.length;
  warnings.textContent = data.warnings.join("\n");

  const sources = [...data.runs, ...data.evaluations, ...data.offline, ...data.checks, ...data.replays, ...data.swaps];
  const tasks = ["lift", "stack"].filter(name => sources.some(row => row.task === name));
  const hasRuns = tasks.length > 0;
  byId("controls").hidden = !hasRuns;
  byId("dashboard").hidden = byId("training-controls").hidden = byId("results").hidden = true;
  byId("empty").hidden = hasRuns;
  byId("summary").replaceChildren();
  if (!hasRuns) return;
  if (!tasks.includes(task)) task = tasks[0];
  const candidates = data.runs.filter(run => run.task === task);


  byId("tasks").replaceChildren(...tasks.map(name => {
    const button = element("button", "", labels[name]);
    button.type = "button";
    button.setAttribute("aria-pressed", String(task === name));
    button.dataset.task = name;
    return button;
  }));
  if (studyTools && showStudy(candidates)) return;
  byId("dashboard").hidden = byId("training-controls").hidden = false;
  const current = candidates.find(row => row.id === runId) || candidates.slice().reverse().find(row => row.stage === "ppo") ||
    candidates[candidates.length - 1];
  runId = current.id;
  const run = trainingRun(current);
  const runSelect = byId("run");
  runSelect.replaceChildren(...candidates.map(row => new Option(row.name, row.id)));
  runSelect.value = runId;
  const meta = [labels[run.stage]];
  if (run.architecture === "lerobot_act") meta.push("LeRobot ACT");
  if (typeof run.device === "string") meta.push(run.device.toUpperCase());
  if (run.seed !== undefined && run.seed !== null) meta.push("seed " + run.seed);
  if (["D5", "D6", "D7"].includes(run.dataset.demo_variant)) {
    meta.push(run.dataset.demo_variant, run.dataset.train + " train clips", run.dataset.validation + " validation demos");
    if (Number.isFinite(run.dataset.removed_steps)) meta.push(run.dataset.removed_steps + " post-placement commands removed");
    if (run.dataset.added_segments) meta.push(run.dataset.added_segments + " extra segments");
    if (run.dataset.demo_variant === "D7") meta.push("Shared acquisition pretraining");
  } else if (run.dataset.demo_variant) {
    meta.push(run.dataset.demo_variant, run.dataset.clean_train + " clean of " + run.dataset.train + " train demos",
      run.dataset.validation + " validation demos");
    if (run.dataset.warmup_epochs) meta.push(run.dataset.warmup_epochs + " clean epochs before recovery");
  } else if (Number.isFinite(run.dataset.real_fraction)) {
    meta.push(run.representation.replaceAll("_", " "), pct(run.dataset.real_fraction) + " real starts",
      run.dataset.train + " sim train demos", run.dataset.real_train_eligible + " eligible real train starts",
      run.dataset.real_validation_eligible + " real validation starts");
  } else {
    if (run.dataset.train) meta.push(run.dataset.train + " train demos");
    if (run.dataset.validation) meta.push(run.dataset.validation + " validation demos");
  }
  byId("run-meta").textContent = meta.join("  ·  ");

  const latest = run.validation[run.validation.length - 1];
  const best = run.best;
  const byPickup = best?.metric === "pickup_rate_by_300";
  const lossNames = {validation_l1: "Validation L1", validation_nll: "Validation NLL", validation_issued_mae: "Issued command MAE"};
  const byLoss = best?.metric in lossNames;
  const bestReport = run.validation.find(row => row.step === best?.step);
  const bestInfo = best?.metric === "height_success_rate_by_300" ? "Height by step 300" :
    byPickup ? "Pickup by step 300" : byLoss ? lossNames[best.metric] :
    "95% CI " + interval(bestReport?.interval);
  const position = Math.max(run.metrics[run.metrics.length - 1]?.step ?? 0, latest?.step ?? 0);
  const count = run.metrics.reduce((sum, row) => sum + (row.transitions || 0), 0);
  const label = axisName(run);
  byId("summary").append(
    stat("Latest validation", pct(latest?.rate), latest
      ? latest.successes + "/" + latest.total + " trials · " + label.toLowerCase() + " " + latest.step
      : "Awaiting seeded evaluation"),
    stat("Best checkpoint", byLoss ? fmt(best.value) : pct(best?.value), best
      ? bestInfo + " · " + label.toLowerCase() + " " + best.step
      : latest ? "Selection unavailable" : "Awaiting seeded evaluation"),
    stat(label + " progress", position + (run.budget ? " / " + run.budget : ""),
      run.stage === "ppo" ? Number(count).toLocaleString() + " transitions collected"
        : run.architecture === "lerobot_act" ? "Completed training blocks" : "Completed epochs",
      run.budget ? [position, run.budget] : null),
  );
  latestMetrics(byId("summary"), run);
  const lead = byId("validation-chart");
  lead.replaceChildren();
  byId("validation-subtitle").textContent = run.task === "lift" ? "Three-second hold and original height crossing" :
    "Centered, released and stable red-on-green stack";
  if (run.validation.length) {
    const keys = [series("rate", run.task === "lift" ? "Hold success" : "Stack success", "teal")];
    if (run.validation.some(row => Number.isFinite(row.pickup_rate))) {
      keys.push(series("pickup_rate", "Pickup by step 300", "violet", true));
    }
    if (run.validation.some(row => Number.isFinite(row.height_rate))) {
      keys.push(series("height_rate", "5 cm crossing", "orange", true));
    }
    const hasInterval = run.validation.some(row => row.interval);
    lead.append(legend(hasInterval ? [...keys, {label: "Full task 95% Wilson interval", band: true}] : keys));
    plot(lead, {title: "Validation success", rows: run.validation, series: keys, yFormat: pct, range: [0, 1],
      band: hasInterval, axis: label, select: row => {
        reportId = String(row.step);
        inspect(run);
      }});
  } else {
    lead.append(element("p", "empty", "Waiting for the first seeded validation."));
  }
  inspect(run);
  diagnostics(run);

}

byId("zip").hidden = !live || !studyTools;
byId("json").hidden = !studyTools;
if (studyTools) byId("json").onclick = () => download(new Blob([JSON.stringify(data, null, 2)], {type:"application/json"}), "results.json");
byId("mode").textContent = live ? "Live · 5 s" : "Snapshot";
byId("tasks").addEventListener("click", event => {
  if (event.target.dataset.task && task !== event.target.dataset.task) {
    task = event.target.dataset.task;
    runId = reportId = null;
    render();
    byId("tasks").querySelector('[aria-pressed="true"]').focus();
  }
});
byId("run").addEventListener("change", event => {
  runId = event.target.value;
  reportId = null;
  render();
});
byId("report").addEventListener("change", event => {
  reportId = event.target.value;
  inspect(trainingRun(data.runs.find(run => run.id === runId)));
});
render();

if (live) {
  const refresh = async () => {
    try {
      const response = await fetch("/data.json", {cache: "no-store"});
      if (!response.ok) throw new Error("Unable to read run data");
      const updated = readStudy(await response.json());
      const changed = JSON.stringify({...updated, as_of: null}) !== JSON.stringify({...data, as_of: null});
      data = updated;
      if (changed) render();
      byId("mode").textContent = "Live · 5 s";
    } catch {
      byId("mode").textContent = "Reconnecting";
    }
    window.setTimeout(refresh, 5000);
  };
  window.setTimeout(refresh, 5000);
}
