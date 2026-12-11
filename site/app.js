// Renders the recorded runs in data/dashboard.js. Plain DOM and SVG, no libraries.
(function () {
  "use strict";
  const D = window.DASHBOARD;
  const $ = (id) => document.getElementById(id);
  if (!D) {
    document.querySelector("main").textContent =
      "No recorded data. Run `mlpl export` to create site/data/dashboard.js.";
    return;
  }

  const pct = (v, digits = 0) => (v == null ? "n/a" : (100 * v).toFixed(digits) + "%");
  const num = (v, digits = 3) => (v == null ? "n/a" : Number(v).toFixed(digits));
  const words = (s) => s.replace(/_/g, " ").replace("average precision", "PR AUC");

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    node.append(...children.filter((c) => c !== null && c !== undefined));
    return node;
  }

  function svg(tag, attrs, ...children) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    node.append(...children);
    return node;
  }

  function table(headers, rows, numeric = []) {
    const cls = (i) => (numeric.includes(i) ? { class: "num" } : {});
    return el("div", { class: "scroll" },
      el("table", {},
        el("thead", {}, el("tr", {}, ...headers.map((h, i) => el("th", cls(i), h)))),
        el("tbody", {}, ...rows.map((row) =>
          el("tr", row.attrs || {}, ...row.cells.map((c, i) => el("td", cls(i), c)))))));
  }

  function tip(node, text) {
    const box = $("tooltip");
    node.addEventListener("pointermove", (event) => {
      box.textContent = text;
      box.hidden = false;
      box.style.left = Math.min(event.clientX + 12, window.innerWidth - 270) + "px";
      box.style.top = event.clientY + 14 + "px";
    });
    node.addEventListener("pointerleave", () => (box.hidden = true));
    return node;
  }

  // Colour goes through the CSS object model: a style attribute would need an unsafe CSP.
  const legend = (items) => el("div", { class: "legend" }, ...items.map(([label, colour]) => {
    const swatch = el("span", { class: "swatch" });
    swatch.style.setProperty("background", `var(${colour})`);
    return el("span", {}, swatch, label);
  }));

  // Simulator ------------------------------------------------------------------
  const FIELDS = [
    ["torque_nm", "Torque (Nm)", 0.1],
    ["rotational_speed_rpm", "Rotational speed (rpm)", 1],
    ["tool_wear_min", "Tool wear (min)", 1],
    ["air_temperature_k", "Air temperature (K)", 0.1],
    ["process_temperature_k", "Process temperature (K)", 0.1],
  ];
  const BASE = {
    type: "L", torque_nm: 40, rotational_speed_rpm: 1500, tool_wear_min: 100,
    air_temperature_k: 300, process_temperature_k: 310,
  };
  const PRESETS = {
    "Ordinary run": {},
    "Worn tool, heavy load": { torque_nm: 62, rotational_speed_rpm: 1350, tool_wear_min: 215 },
    "Poor heat removal": {
      air_temperature_k: 302, process_temperature_k: 310, rotational_speed_rpm: 1320,
    },
    "Very high speed": { torque_nm: 12, rotational_speed_rpm: 2700 },
  };

  function simulator() {
    const model = D.browser_model;
    const form = $("controls");
    form.addEventListener("submit", (event) => event.preventDefault());
    if (!model) {
      form.closest(".sim").replaceChildren(
        el("p", {}, "The recorded model cannot run in a browser."));
      return;
    }
    const reading = { ...BASE };
    const types = el("fieldset", {}, el("legend", {}, "Product quality type"));
    for (const t of model.type_categories) {
      const input = el("input", { type: "radio", name: "type", value: t });
      input.checked = t === reading.type;
      input.addEventListener("change", () => { reading.type = t; draw(); });
      types.append(el("label", {}, input, " " + t));
    }
    form.append(types);
    const inputs = {};
    for (const [name, label, step] of FIELDS) {
      const range = model.training_ranges[name];
      const margin = (range.max - range.min) * 0.1;
      const input = el("input", {
        type: "range", id: name, step,
        min: Math.max(0, Math.floor(range.min - margin)), max: Math.ceil(range.max + margin),
      });
      const output = el("output", { for: name });
      input.addEventListener("input", () => { reading[name] = Number(input.value); draw(); });
      inputs[name] = { input, output };
      form.append(el("div", { class: "field" }, el("label", { for: name }, label, output), input));
    }
    const presets = el("div", { class: "presets" });
    for (const [label, values] of Object.entries(PRESETS)) {
      const button = el("button", { type: "button" }, label);
      button.addEventListener("click", () => {
        Object.assign(reading, BASE, values);
        sync();
        draw();
      });
      presets.append(button);
    }
    form.append(presets);

    function sync() {
      for (const [name] of FIELDS) inputs[name].input.value = reading[name];
      form.querySelector(`input[value="${reading.type}"]`).checked = true;
    }

    let queued = false;
    function draw() {
      for (const [name, , step] of FIELDS) {
        inputs[name].output.textContent = step < 1 ? reading[name].toFixed(1) : reading[name];
      }
      const risk = window.MLPLModel.predict(model, reading);
      const alert = risk >= model.threshold;
      const outside = window.MLPLModel.outsideTraining(model, reading).map(words);
      $("readout").replaceChildren(
        el("span", { class: "risk" }, pct(risk, 1)),
        el("span", { class: `verdict ${alert ? "alert" : "quiet"}` },
          alert ? "▲ Alert" : "● No alert"),
        el("span", {}, `alert threshold ${pct(model.threshold, 1)}`),
        el("span", { class: "warning" }, outside.length
          ? `Outside the training range: ${outside.join(", ")}. Treat the estimate with caution.`
          : ""));
      if (!queued) {
        queued = true;
        requestAnimationFrame(() => { queued = false; surface(model, reading); });
      }
    }

    sync();
    draw();
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
    $("map-caption").textContent =
      "Stronger colour means higher estimated risk, and the orange line is the alert " +
      "threshold. Faded areas hold no training rows, so the model is guessing there: torque " +
      "and speed move together in the data. The circle is your current setting.";
  }

  function surface(model, reading) {
    const canvas = $("surface");
    const ctx = canvas.getContext("2d");
    const style = getComputedStyle(document.documentElement);
    const colour = (name) => style.getPropertyValue(name).trim();
    const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
    const low = rgb(colour("--ramp-low"));
    const high = rgb(colour("--ramp-high"));
    const paper = rgb(colour("--surface"));
    const support = D.support;
    const x0 = support.torque_edges[0], x1 = support.torque_edges.at(-1);
    const y0 = support.speed_edges[0], y1 = support.speed_edges.at(-1);
    const box = { left: 62, top: 10, width: 646, height: 420 };
    const cols = 130, rows = 84;
    const cw = box.width / cols, ch = box.height / rows;
    const bin = (v, edges) => Math.min(edges.length - 2,
      Math.max(0, Math.floor((v - edges[0]) / (edges[1] - edges[0]))));

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const above = [];
    for (let i = 0; i < cols; i++) {
      above.push([]);
      for (let j = 0; j < rows; j++) {
        const torque = x0 + ((i + 0.5) / cols) * (x1 - x0);
        const speed = y1 - ((j + 0.5) / rows) * (y1 - y0);
        const p = window.MLPLModel.predict(model,
          { ...reading, torque_nm: torque, rotational_speed_rpm: speed });
        above[i].push(p >= model.threshold);
        const mix = low.map((c, k) => Math.round(c + (high[k] - c) * p));
        const seen = support.occupied[bin(torque, support.torque_edges)]
          [bin(speed, support.speed_edges)];
        // Fade by blending, not transparency: overlapping cells would show seams.
        const shade = seen ? mix : mix.map((c, k) => Math.round(paper[k] + (c - paper[k]) * 0.35));
        ctx.fillStyle = `rgb(${shade.join(",")})`;
        const left = Math.floor(box.left + i * cw), top = Math.floor(box.top + j * ch);
        ctx.fillRect(left, top, Math.ceil(cw) + 1, Math.ceil(ch) + 1);
      }
    }
    ctx.strokeStyle = colour("--series-2");
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i < cols; i++) {
      for (let j = 0; j < rows; j++) {
        if (i + 1 < cols && above[i][j] !== above[i + 1][j]) {
          ctx.moveTo(box.left + (i + 1) * cw, box.top + j * ch);
          ctx.lineTo(box.left + (i + 1) * cw, box.top + (j + 1) * ch);
        }
        if (j + 1 < rows && above[i][j] !== above[i][j + 1]) {
          ctx.moveTo(box.left + i * cw, box.top + (j + 1) * ch);
          ctx.lineTo(box.left + (i + 1) * cw, box.top + (j + 1) * ch);
        }
      }
    }
    ctx.stroke();

    ctx.fillStyle = colour("--ink-2");
    ctx.font = "14px system-ui, sans-serif";
    ctx.textAlign = "center";
    for (let t = Math.ceil(x0 / 10) * 10; t <= x1; t += 10) {
      ctx.fillText(t, box.left + ((t - x0) / (x1 - x0)) * box.width, box.top + box.height + 18);
    }
    ctx.fillText("Torque (Nm)", box.left + box.width / 2, box.top + box.height + 40);
    ctx.textAlign = "right";
    for (let s = Math.ceil(y0 / 300) * 300; s <= y1; s += 300) {
      ctx.fillText(s, box.left - 6, box.top + box.height - ((s - y0) / (y1 - y0)) * box.height + 4);
    }
    ctx.save();
    ctx.translate(13, box.top + box.height / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText("Rotational speed (rpm)", 0, 0);
    ctx.restore();

    const px = box.left + ((reading.torque_nm - x0) / (x1 - x0)) * box.width;
    const py = box.top + box.height -
      ((reading.rotational_speed_rpm - y0) / (y1 - y0)) * box.height;
    const inside = px >= box.left && px <= box.left + box.width &&
      py >= box.top && py <= box.top + box.height;
    if (inside) {
      for (const [width, stroke] of [[5, "--surface"], [2.5, "--ink"]]) {
        ctx.beginPath();
        ctx.arc(px, py, 8, 0, 2 * Math.PI);
        ctx.lineWidth = width;
        ctx.strokeStyle = colour(stroke);
        ctx.stroke();
      }
    }
  }

  // Charts ---------------------------------------------------------------------
  const W = 420, H = 220, M = { left: 40, right: 12, top: 14, bottom: 28 };
  const innerW = W - M.left - M.right, innerH = H - M.top - M.bottom;
  const yPos = (v, max) => M.top + innerH * (1 - v / max);

  function frame(label, max, format) {
    const root = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label });
    const top = Math.min(max, 1);
    for (let k = 0; k <= 4; k++) {
      const value = (top * k) / 4;
      const y = yPos(value, max);
      root.append(svg("line", { class: "grid", x1: M.left, x2: W - M.right, y1: y, y2: y }));
      write(root, M.left - 6, y + 4, format(value), "end");
    }
    return root;
  }

  function write(root, x, y, text, anchor = "middle") {
    const node = svg("text", { x, y, "text-anchor": anchor });
    node.textContent = text;
    root.append(node);
  }

  function bar(x, width, value, max, colour) {
    const top = yPos(value, max), base = yPos(0, max);
    const r = Math.max(0, Math.min(4, width / 2, base - top));
    return svg("path", {
      d: `M${x},${base}V${top + r}q0,${-r} ${r},${-r}h${width - 2 * r}q${r},0 ${r},${r}V${base}Z`,
      fill: `var(${colour})`,
    });
  }

  function groupedBars(title, groups, series, max, format) {
    const root = frame(title, max, format);
    const slot = innerW / groups.length;
    const width = Math.min(40, (slot - 24) / series.length);
    groups.forEach((group, g) => {
      const used = series.length * width + 2 * (series.length - 1);
      const start = M.left + slot * g + (slot - used) / 2;
      series.forEach(([name, colour], k) => {
        const x = start + k * (width + 2);
        const value = group.values[k];
        root.append(tip(bar(x, width, value, max, colour),
          `${group.name}, ${name}: ${format(value)}`));
        write(root, x + width / 2, yPos(value, max) - 4, format(value));
      });
      write(root, M.left + slot * (g + 0.5), H - 8, group.name);
    });
    return el("figure", { class: "chart" }, el("h4", {}, title), root);
  }

  // Model ----------------------------------------------------------------------
  function modelFacts() {
    const t = D.training, test = t.test[t.selected], ci = t.test_intervals_95;
    const range = (k) => `95% interval ${num(ci[k][0], 2)} to ${num(ci[k][1], 2)}`;
    const fact = (name, value, note) =>
      el("div", {}, el("dt", {}, name), el("dd", {}, value, el("small", {}, note)));
    const body = $("model-facts");
    body.append(
      el("p", {}, `${words(t.selected)} (${t.model_id}), chosen on validation data. The ` +
        `figures below come from ${t.split.test.rows} test rows with only ` +
        `${t.split.test.positives} failures, so the intervals are wide.`),
      el("dl", { class: "facts" },
        fact("Test PR AUC", num(test.average_precision, 2), range("average_precision")),
        fact("Recall", pct(test.recall), range("recall")),
        fact("Precision", pct(test.precision), range("precision")),
        fact("Brier score", num(test.brier, 4), "lower is better"),
        fact("Alert threshold", num(t.threshold, 3),
          `a missed failure costs ${t.protocol.costs.false_negative}, a false alarm ` +
          `${t.protocol.costs.false_positive}`)),
      el("h3", {}, "Models compared"),
      table(
        ["Model", "Validation PR AUC", "Test PR AUC", "Test recall", "Test precision",
          "Missed", "False alarms"],
        Object.keys(t.candidates).map((name) => {
          const v = t.candidates[name].validation, s = t.test[name];
          return {
            attrs: name === t.selected ? { class: "chosen" } : {},
            cells: [words(name) + (name === t.selected ? " (served)" : ""),
              num(v.average_precision), num(s.average_precision), pct(s.recall),
              pct(s.precision), s.confusion_matrix.fn, s.confusion_matrix.fp],
          };
        }), [1, 2, 3, 4, 5, 6]));

    const cv = t.row_order.cross_validation;
    const calChart = frame("Calibration on test rows", 1, (v) => pct(v));
    calChart.append(svg("line", {
      class: "grid", x1: M.left, y1: yPos(0, 1), x2: W - M.right, y2: yPos(1, 1),
      "stroke-dasharray": "4 4",
    }));
    for (const row of t.calibration.test.table) {
      const dot = svg("circle", {
        cx: M.left + innerW * row.mean_predicted, cy: yPos(row.observed_rate, 1), r: 5,
        fill: "var(--series-1)", stroke: "var(--surface)", "stroke-width": 2,
      });
      calChart.append(tip(dot, `${row.n} rows: predicted ${pct(row.mean_predicted, 1)}, ` +
        `observed ${pct(row.observed_rate, 1)}`));
    }
    write(calChart, M.left + innerW / 2, H - 8, "predicted probability, 0% to 100%");

    body.append(
      el("h3", {}, "How much to trust those numbers"),
      el("p", {}, "Neighbouring rows are strongly related. Holding out whole contiguous " +
        "segments is a harder test, and it scores much lower than shuffling rows."),
      el("div", { class: "pair" },
        groupedBars("Cross-validated PR AUC on development rows",
          [["random_rows", "random rows"], ["blocked", "blocks of rows"],
            ["contiguous_segments", "whole segments"]]
            .map(([key, name]) => ({ name, values: [cv[key].pooled_average_precision] })),
          [["PR AUC", "--series-1"]], 1.1, (v) => v.toFixed(2)),
        el("figure", { class: "chart" },
          el("h4", {}, "Calibration on test rows: observed failure rate"), calChart)));
  }

  // Browser inference against the Python model, on fixed inputs stored at export time.
  function parity() {
    const model = D.browser_model, fixed = D.parity;
    if (!model || !fixed) return;
    const browser = fixed.inputs.map((row) => window.MLPLModel.predict(model, row));
    const gaps = browser.map((score, i) => Math.abs(score - fixed.python_probabilities[i]));
    const worst = Math.max(...gaps);
    const agrees = worst < 1e-9;
    const rows = fixed.inputs.map((row, i) => ({
      cells: [row.type, row.torque_nm, row.rotational_speed_rpm, row.tool_wear_min,
        row.air_temperature_k, row.process_temperature_k,
        fixed.python_probabilities[i].toFixed(6), browser[i].toFixed(6)],
    }));
    $("model-facts").append(
      el("h3", {}, "The simulator against the Python model"),
      el("p", {}, `The simulator runs an exported copy of the model's ${model.trees.length} ` +
        `decision trees. Python scored ${fixed.inputs.length} fixed inputs when this page's ` +
        "data was exported; your browser has just scored the same inputs. " +
        (agrees
          ? `Largest difference: ${worst.toExponential(1)}. They agree.`
          : `Largest difference: ${worst.toExponential(1)}. They do NOT agree; do not trust ` +
            "the simulator.")),
      el("details", {}, el("summary", {}, "Show the fixed inputs and both scores"),
        table(["Type", "Torque", "Speed", "Wear", "Air K", "Process K", "Python", "Browser"],
          rows, [1, 2, 3, 4, 5, 6, 7])));
  }

  // Scenarios ------------------------------------------------------------------
  function quality() {
    const rows = Object.entries(D.scenarios.scenarios)
      .filter(([, s]) => s.kind === "data_quality" || s.kind === "stable")
      .map(([name, s]) => {
        const q = s.replay.data_quality;
        const found = [];
        for (const [key, text] of [["missing", "missing"], ["out_of_range", "out of range"],
          ["unknown_categories", "unknown category"]]) {
          for (const [column, n] of Object.entries(q[key])) {
            found.push(`${n} ${text} in ${words(column)}`);
          }
        }
        if (q.missing_columns.length) {
          found.push(`column missing: ${q.missing_columns.join(", ")}`);
        }
        if (q.unexpected_columns.length) {
          found.push(`unexpected column: ${q.unexpected_columns.join(", ")}`);
        }
        return { cells: [words(name), s.description, found.join("; ") || "nothing",
          pct(q.invalid_share, 1), pct(s.alert_rate.data_quality)] };
      });
    $("quality-body").append(
      el("p", {}, `An alert fires when more than ` +
        `${pct(D.scenarios.criteria.quality.max_invalid_share)} of a batch is unusable or the ` +
        `columns change. Each scenario ran ${D.scenarios.repetitions} times with ` +
        `${D.scenarios.batch_rows} rows.`),
      table(["Scenario", "What happened", "Found in one batch", "Unusable rows", "Runs alerting"],
        rows, [3, 4]),
      el("p", {}, "Two problems slip past these checks: corruption below the alert level, and " +
        "a wrong unit whose values still look possible. Only the drift monitor sees the " +
        "second one."));
  }

  function histogram(name, h) {
    const max = Math.max(...h.reference, ...h.current) * 1.08;
    const root = frame(`${words(name)}: reference and current distribution`, max, (v) => pct(v));
    const n = h.reference.length, slot = innerW / n;
    for (let i = 0; i < n; i++) {
      const x = M.left + slot * i;
      const where = `${h.edges[i]} to ${h.edges[i + 1]}`;
      root.append(bar(x + 1, slot - 2, h.reference[i], max, "--series-1"));
      const y = yPos(h.current[i], max);
      root.append(svg("line", {
        x1: x + 1, x2: x + slot - 1, y1: y, y2: y,
        stroke: "var(--series-2)", "stroke-width": 3,
      }));
      root.append(tip(
        svg("rect", { x, y: M.top, width: slot, height: innerH, fill: "transparent" }),
        `${where}: reference ${pct(h.reference[i], 1)}, current ${pct(h.current[i], 1)}`));
    }
    write(root, M.left, H - 8, h.edges[0], "start");
    write(root, W - M.right, H - 8, h.edges.at(-1), "end");
    return el("figure", { class: "chart" }, el("h4", {}, words(name)), root);
  }

  function drift() {
    const select = $("drift-scenario");
    const all = D.scenarios.scenarios;
    for (const name of Object.keys(all)) {
      select.append(el("option", { value: name }, words(name)));
    }
    select.value = "covariate_ambient";

    function show() {
      const s = all[select.value];
      const r = s.replay;
      const body = $("drift-body");
      body.replaceChildren(el("p", {}, s.description));
      if (r.feature_drift.status === "insufficient_sample") {
        body.append(el("p", {}, `No drift verdict: only ${r.feature_drift.sample_size} usable ` +
          `rows, and ${r.feature_drift.min_sample} are required.`));
        return;
      }
      const drifted = r.feature_drift.drifted.map(words);
      body.append(
        el("p", {},
          drifted.length ? `Features flagged: ${drifted.join(", ")}.` : "No feature flagged.",
          ` Prediction drift: ${r.prediction_drift.status === "alert" ? "" : "not "}flagged.`),
        legend([["Training reference (bars)", "--series-1"], ["This batch (lines)", "--series-2"]]),
        el("div", { class: "pair" },
          ...Object.entries(s.replay_histograms).map(([name, h]) => histogram(name, h))),
        el("h3", {}, "Distances"),
        table(["Feature", "PSI", "KS distance", "Flagged"],
          Object.entries(r.feature_drift.features).map(([name, f]) => ({
            cells: [words(name), num(f.psi), f.ks === undefined ? "n/a" : num(f.ks),
              f.alert ? "▲ yes" : "no"],
          })), [1, 2]));
    }
    select.addEventListener("change", show);
    show();
  }

  function performance() {
    const monitors = ["data_quality", "feature_drift", "prediction_drift", "performance"];
    const rows = Object.entries(D.scenarios.scenarios).map(([name, s]) => ({
      cells: [words(name),
        ...monitors.map((m) =>
          pct(s.alert_rate[m]) + (s.expected_monitors.includes(m) ? " (expected)" : "")),
        pct(s.mean_observed.recall), pct(s.mean_observed.precision)],
    }));
    const delayed = D.scenarios.delayed_labels;
    const steps = delayed.steps;
    const chart = frame("Recall over time with delayed labels", 1.05, (v) => pct(v));
    const x = (i) => M.left + (innerW * (i + 0.5)) / steps.length;
    const series = [
      ["--series-1", "matured batches only", (s) => s.matured.recall],
      ["--series-2", "whatever labels exist so far",
        (s) => s.naive_on_partial_labels && s.naive_on_partial_labels.recall],
    ];
    for (const [colour, name, get] of series) {
      const points = steps.map((s, i) => [i, get(s)])
        .filter(([, v]) => v !== null && v !== undefined);
      chart.append(svg("polyline", {
        points: points.map(([i, v]) => `${x(i)},${yPos(v, 1.05)}`).join(" "),
        fill: "none", stroke: `var(${colour})`, "stroke-width": 2,
      }));
      for (const [i, v] of points) {
        chart.append(tip(svg("circle", {
          cx: x(i), cy: yPos(v, 1.05), r: 5, fill: `var(${colour})`,
          stroke: "var(--surface)", "stroke-width": 2,
        }), `Step ${i}, ${name}: recall ${pct(v)}`));
      }
    }
    steps.forEach((s, i) => write(chart, x(i), H - 8, `step ${i}`));
    $("performance-body").append(
      el("p", {}, "Share of simulated batches that raised each alert, with outcomes known at " +
        "once. A change of conditions can hurt the model while its scores barely move, and a " +
        "change in how machines fail is invisible until outcomes arrive."),
      table(["Scenario", "Quality", "Feature drift", "Prediction drift", "Performance",
        "Recall", "Precision"], rows, [1, 2, 3, 4, 5, 6]),
      el("h3", {}, "When outcomes arrive late"),
      el("p", {}, `Failure rules change at step ${delayed.shift_starts_at_step}. Failures are ` +
        `confirmed ${delayed.failure_label_delay_steps} step later, healthy runs ` +
        `${delayed.healthy_label_delay_steps} steps later. The performance alert first fires ` +
        `at step ${delayed.first_performance_alert_step}. Scoring whatever labels exist so ` +
        "far uses a biased sample, because failures are confirmed first. Each blue point is the " +
        "newest batch with every outcome in, so the blue line starts late and trails the change."),
      legend([["Recall, fully labelled batches", "--series-1"],
        ["Recall, partial labels (biased)", "--series-2"]]),
      el("div", { class: "pair" },
        el("figure", { class: "chart" }, el("h4", {}, "Recall by simulation step"), chart)));
  }

  function policy(body) {
    const cases = Object.entries(D.retraining.cases);
    const rules = D.retraining.criteria, first = D.retraining_initial_criteria;
    body.append(
      el("h3", {}, "Latest decisions"),
      table(["Scenario", "Decision", "Checks that failed"], cases.map(([name, c]) => ({
        cells: [words(name),
          c.decision.approved
            ? (c.served_after_promotion ? "approved, promoted, then rolled back" : "approved")
            : "rejected",
          Object.entries(c.decision.checks).filter(([, r]) => !r.passed)
            .map(([check]) => words(check)).join(", ") || "none"],
      }))),
      el("div", { class: "policy" },
        el("h3", {}, "Why the policy is conservative"),
        el("p", {}, "A candidate is approved only if every check passes. On the new data: at " +
          `least ${rules.min_holdout_failures} labelled failures, a PR AUC gain of at least ` +
          `${rules.min_average_precision_gain} that the paired bootstrap shows is not chance, ` +
          `no added expected cost, and a recall loss of at most ${rules.max_recall_loss}. On ` +
          "the original validation data: a PR AUC loss of at most " +
          `${rules.max_reference_average_precision_loss}, a recall loss of at most ` +
          `${rules.max_reference_recall_loss}, and at most ${rules.max_reference_cost_increase} ` +
          "more expected cost per 1,000 rows."),
        el("p", {}, "The last three checks protect what the incumbent already does. A " +
          "candidate that adapts to new conditions but gives up recall or cost on the original " +
          "data is rejected, even when it is clearly better on the new data. That includes a " +
          "lasting change such as the warmer ambient temperature, which this policy does not " +
          "distinguish from a degraded candidate. Approval promotes nothing, and a rejected " +
          "candidate can never be promoted."),
        first ? el("p", {}, "The recall and cost guards were added after the first " +
          "demonstration had been run and seen. Under the first rules " +
          `${Object.values(first).filter((c) => c.approved).length} of ` +
          `${Object.keys(first).length} candidates were approved (` +
          `${Object.entries(first).filter(([, c]) => c.approved).map(([n]) => words(n))
            .join(", ")}). The earlier results are kept in the project repository as ` +
          "retraining_initial_criteria.json. No rule or threshold has been loosened to make " +
          "an adaptation scenario pass.") : null,
        el("p", {}, "Future work, not done here: setting a candidate's threshold on a mix of " +
          "old and new rows, and a way to adapt to a lasting new operating regime.")));
  }

  function retraining() {
    const body = $("retraining-body");
    if (!Object.keys(D.retraining.cases).length) {
      body.append(el("p", {}, "No candidate evaluations were recorded."));
      return;
    }
    body.append(el("p", {}, "Each case files a request, trains a candidate with new labelled " +
      "batches added, and scores both models on rows neither fitted. Every check must pass. " +
      "Approval activates nothing: a person promotes."));
    policy(body);
    body.append(legend([["Incumbent", "--series-1"], ["Candidate", "--series-2"]]));
    const two = [["incumbent", "--series-1"], ["candidate", "--series-2"]];
    for (const [name, c] of Object.entries(D.retraining.cases)) {
      const d = c.decision;
      const group = (metric) => [["new conditions", d.holdout],
        ["original data", d.reference_validation]]
        .map(([title, part]) => ({
          name: title, values: [part.incumbent[metric], part.candidate[metric]],
        }));
      body.append(el("article", { class: "case" },
        el("h3", {}, `${words(name)}: `,
          el("span", { class: d.approved ? "yes" : "no" },
            d.approved ? "✓ approved" : "✕ rejected")),
        el("p", {}, c.description),
        el("div", { class: "pair" },
          groupedBars("PR AUC", group("average_precision"), two, 1.1, (v) => v.toFixed(2)),
          groupedBars("Recall at each model's threshold", group("recall"), two, 1.1,
            (v) => v.toFixed(2))),
        el("ul", { class: "checks" }, ...Object.entries(d.checks).map(([check, r]) => {
          const value = Array.isArray(r.value) ? r.value.map((v) => num(v)).join(" to ")
            : r.value === null ? "n/a"
              : Number.isInteger(r.value) ? String(r.value) : num(r.value);
          return el("li", {},
            el("span", { class: r.passed ? "yes" : "no" }, r.passed ? "✓ " : "✕ "),
            `${words(check)}: ${value} (needs ${r.required})`);
        }))));
    }
  }

  function history() {
    if (!D.retraining.history.length) {
      $("history-body").append(el("p", {}, "No promotions or rollbacks were recorded."));
      return;
    }
    $("history-body").append(
      table(["When (UTC)", "Event", "Model", "Replaced", "Reason"],
        D.retraining.history.map((e) => ({
          cells: [e.created_at.replace("T", " ").slice(0, 19), e.event, e.model_id,
            e.previous_model_id || "", e.reason],
        }))));
  }

  function footer() {
    const d = D.dataset, load = D.load_test;
    const body = $("footer");
    if (load) {
      const one = Object.values(load.scenarios)[0];
      body.append(el("p", {}, "Measured on one laptop running client and server: single " +
        `predictions had a median latency of ${one.latency_ms.p50} ms and a 99th percentile ` +
        `of ${one.latency_ms.p99} ms, at ${one.requests_per_second} requests per second.`));
    }
    body.append(
      el("p", {}, `Data: ${d.title}, ${d.repository}, `,
        el("a", { href: `https://doi.org/${d.doi}` }, `doi:${d.doi}`), ", licensed ",
        el("a", { href: d.license_url }, d.license), `. SHA-256 ${d.sha256.slice(0, 16)}…`),
      el("p", {}, "The model, reference histograms and results shown here are derived from that " +
        "dataset, which is by Stephan Matzka and licensed CC BY 4.0. The project code is MIT."),
      el("p", {}, "The data is synthetic and failures follow published rules. Nothing here is " +
        "evidence of performance on real machines, and a risk estimate is not a real-world " +
        `failure probability. Recorded ${D.exported_at.slice(0, 10)}.`));
  }

  simulator();
  modelFacts();
  parity();
  quality();
  drift();
  performance();
  retraining();
  history();
  footer();
})();
