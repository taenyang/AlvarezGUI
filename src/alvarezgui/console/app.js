// AlvarezGUI console. All dynamic text goes through textContent (h()), never innerHTML.
// Exception: the guide dialog parses the repo README (raw HTML escaped) with DOMParser.

const view = document.getElementById("view");
let pollTimer = null;
let routeToken = 0;

// ---------------------------------------------------------------- helpers

function h(tag, attrs = {}, ...children) {
  const isSvg = ["svg", "defs", "marker", "line", "path", "circle", "rect", "text", "g", "polyline", "polygon"].includes(tag);
  const node = isSvg ? document.createElementNS("http://www.w3.org/2000/svg", tag) : document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.setAttribute("class", value);
    else if (key in node && !isSvg && key !== "list") node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    credentials: "same-origin",
    cache: "no-store",
    ...options,
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
  });
  if (response.status === 401) { location.href = "/console/login"; throw new Error("未登录"); }
  const body = response.headers.get("content-type")?.includes("json") ? await response.json() : null;
  if (!response.ok) {
    const detail = body?.detail;
    const error = new Error(typeof detail === "string" ? detail : JSON.stringify(detail ?? response.statusText));
    error.detail = detail;
    error.code = detail && typeof detail === "object" ? detail.code : undefined;
    throw error;
  }
  return body;
}

const fmt = {
  pct: (v) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(0)}%`),
  num: (v, digits = 2) => (v === null || v === undefined ? "–" : Number(v).toLocaleString(undefined, { maximumFractionDigits: digits })),
  ms: (v) => (v === null || v === undefined ? "–" : `${Math.round(v).toLocaleString()} ms`),
  bytes: (v) => {
    if (v === null || v === undefined) return "–";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
    return `${v.toFixed(i ? 1 : 0)} ${units[i]}`;
  },
  time: (v) => (v ? new Date(v).toLocaleString() : "–"),
  // Hex ids (run_<32 hex>, eval_…) are shortened; readable run ids (algorithm_data_time) stay whole.
  short: (id) => (id ? (id.length > 22 && /[0-9a-f]{32}$/.test(id) ? `${id.slice(0, 14)}…${id.slice(-6)}` : id) : "–"),
};

// Status always ships as dot + text label, never color alone.
const STATUS = {
  SUCCEEDED: ["good", "成功"], success: ["good", "任务完成"], READY: ["good", "在线"], FINISHED: ["good", "已结束"],
  RUNNING: ["running", "运行中"], running: ["running", "运行中"], RUNNING_ENV: ["running", "执行动作"],
  WAITING_MODEL: ["running", "等待模型"], ALLOCATING: ["running", "分配中"], EVALUATING: ["running", "评测中"],
  PAUSED: ["warning", "已暂停"], DIAGNOSING: ["running", "自动诊断中"], DIAGNOSED: ["", "待录制"], RECORDING: ["running", "录制中"], RECORDED: ["warning", "待复核"],
  REVIEWING: ["running", "第二关复核中"], REVIEWED: ["warning", "待抽查/构建"],
  BUILDING: ["running", "构建数据"], BUILT: ["", "待训练"], SUBMITTED: ["running", "训练/合并中"],
  QUEUED: ["", "排队"], queued: ["", "排队"],
  unsuccessful: ["warning", "未完成任务"], max_steps: ["warning", "超过步数"], invalid_output: ["serious", "非法输出"],
  FAILED: ["critical", "失败"], error: ["critical", "运行错误"], UNREACHABLE: ["critical", "失联"],
  PROMOTED: ["good", "已采纳"], ROLLED_BACK: ["warning", "已回滚"],
  CANCELED: ["", "已取消"], canceled: ["", "已取消"], UNKNOWN: ["", "未知"],
};
const MODEL_STATUS = {
  REGISTERED: ["", "已登记"], READY: ["good", "已注册"], RETIRED: ["warning", "待清理"],
};
function badge(status) {
  const [kind, label] = STATUS[status] || ["", status];
  return h("span", { class: `badge ${kind}`, title: status }, label);
}
function modelBadge(status) {
  const [kind, label] = MODEL_STATUS[status] || ["", status];
  return h("span", { class: `badge ${kind}`, title: status }, label);
}
const ADAPTER_HINT = "LoRA adapter 仅含增量权重。用于训练、评测或 RSI 迭代前，请先合并为完整权重。";
// Only full weights can start a new experiment, including when the version is a checkpoint.
function fullWeightModels(models) {
  return models.filter((m) => m.status !== "RETIRED" && !m.adapter);
}

// <option>s grouped as the resources page shows them: models, LoRA adapters, checkpoints.
function modelOptions(models, option) {
  const groups = [["模型", (m) => m.kind !== "checkpoint" && !m.adapter], ["LoRA", (m) => m.kind !== "checkpoint" && m.adapter],
    ["Checkpoint", (m) => m.kind === "checkpoint"]];
  return groups.map(([label, test]) => {
    const rows = models.filter(test);
    return rows.length ? h("optgroup", { label }, rows.map(option)) : null;
  });
}

function modelLabel(m) {
  return m.adapter ? `${m.version}（LoRA adapter）` : m.version;
}

// `expand(row)`, if given, returns content shown in a full-width row right under that row (or null).
function table(columns, rows, onClick, expand) {
  return h("table", {},
    h("thead", {}, h("tr", {}, columns.map((c) => h("th", { class: c.num ? "num" : "" }, c.label)))),
    h("tbody", {}, rows.length
      ? rows.map((row) => {
        const detail = expand ? expand(row) : null;
        return [h("tr", { class: onClick ? "clickable" : "", onclick: onClick ? () => onClick(row) : null },
          columns.map((c) => h("td", { class: c.num ? "num" : "" }, c.render ? c.render(row) : row[c.key] ?? "–"))),
        detail ? h("tr", { class: "expanded" }, h("td", { colSpan: columns.length }, detail)) : null];
      })
      : h("tr", {}, h("td", { colSpan: columns.length, class: "muted" }, "暂无数据"))));
}

function poll(fn, ms) {
  clearInterval(pollTimer);
  const token = routeToken;
  const run = async () => {
    if (token !== routeToken) return;
    try { await fn(); } catch (error) { console.error(error); }
  };
  pollTimer = setInterval(run, ms);
  return run();
}

// Confirmed destructive action; then re-render (or go to `next`) so the result is visible at once.
function actionButton(label, question, request, next, className = "danger") {
  return h("button", { class: className, onclick: async (event) => {
    event.stopPropagation();
    if (!confirm(question)) return;
    try {
      await request();
      if (next && location.hash !== next) location.hash = next; else route();
    } catch (error) { alert(`${label}失败：${error.message}`); }
  } }, label);
}

const CASCADEABLE = new Set(["training_runs", "evaluations", "tasks"]);

// MODEL_IN_USE only by ended runs, evaluations and trials, which ?cascade_training_runs=true deletes too.
function cascadeable(error) {
  const references = error.detail?.references;
  return error.code === "MODEL_IN_USE" && references && Object.keys(references).every((key) => CASCADEABLE.has(key));
}

function referenceText({ references, training_run_ids: ids = [], evaluation_ids: evaluationIds = [] }) {
  const runText = references.training_runs ? `${references.training_runs} 个训练实验` : "";
  const evalText = references.evaluations ? `${references.evaluations} 个评测` : "";
  const taskText = references.tasks ? `${references.tasks} 个 trial` : "";
  const related = [runText, evalText, taskText].filter(Boolean).join("、");
  const listedRuns = ids.length ? `训练实验：${ids.map(fmt.short).join("、")}` : "";
  const listedEvaluations = evaluationIds.length ? `评测：${evaluationIds.map(fmt.short).join("、")}` : "";
  const listed = [listedRuns, listedEvaluations].filter(Boolean).join("；");
  return `被 ${related} 引用${listed ? `（${listed}）` : ""}`;
}

// Deletes one version at a time (cascades lock shared runs): one confirmation up front, one more listing
// versions whose ended runs / evaluations / trials go with them. A version online on H800 is refused
// by the server until it is taken offline there.
async function deleteModels(versions, { what, runId = null }) {
  if (modelUi.busy) return;
  try {
    const run = runId && (await api("/api/v1/training/runs")).find((r) => r.run_id === runId);
    if (run && ["QUEUED", "RUNNING"].includes(run.status)) {
      alert(`实验 ${fmt.short(runId)} 仍在运行，删除它的版本会中断训练；请先在训练实验页取消。`);
      return;
    }
  } catch (error) { alert(`删除失败：${error.message}`); return; }
  if (!confirm(`删除${what}并清理受控 checkpoint？`)) return;
  modelUi.busy = true;
  const inUse = [], failed = [];
  const remove = (version, query = "") =>
    api(`/api/v1/model-versions/${encodeURIComponent(version)}${query}`, { method: "DELETE" });
  try {
    for (const version of versions) {
      try { await remove(version); } catch (error) { (cascadeable(error) ? inUse : failed).push([version, error]); }
    }
    const listed = inUse.map(([version, error]) => `${version} ${referenceText(error.detail)}`).join("\n");
    if (inUse.length && confirm(`${inUse.length} 个版本仍有引用：\n${listed}\n\n确认删除关联的已结束训练实验、评测、trial 和已结束任务及其指标和日志，并继续删除吗？`)) {
      for (const [version] of inUse) {
        try { await remove(version, "?cascade_training_runs=true"); } catch (error) { failed.push([version, error]); }
      }
    }
  } finally { modelUi.busy = false; }
  if (failed.length) alert(`${failed.length} 个版本删除失败：\n${failed.map(([version, error]) => `${version}：${error.detail?.message || error.message}`).join("\n")}`);
  route();
}

function runActions(run, next) {
  const path = `/api/v1/training/runs/${encodeURIComponent(run.run_id)}`;
  return ["QUEUED", "RUNNING"].includes(run.status)
    ? actionButton("取消", "取消该实验？排队中和运行中的 rollout 也会被取消。", () => api(`${path}/cancel`, { method: "POST" }))
    : actionButton("删除", "删除该实验及其 rollout 轨迹和指标？已注册的模型 checkpoint 和评测记录会保留。", () => api(path, { method: "DELETE" }), next);
}

function evalActions(ev, next) {
  const path = `/api/v1/evaluations/${encodeURIComponent(ev.eval_id)}`;
  return ev.status === "RUNNING"
    ? actionButton("取消", "取消该评测？未完成的 trial 会被取消，已完成的结果保留。", () => api(`${path}/cancel`, { method: "POST" }))
    : actionButton("删除", "删除该评测及其全部 trial 轨迹？", () => api(path, { method: "DELETE" }), next);
}

function showError(error) {
  view.replaceChildren(h("div", { class: "card error-text" }, `加载失败：${error.message}`));
}

function idempotencyKey() {
  return crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random()}`;
}

// ---------------------------------------------------------------- charts

// Average consecutive points in chunks of `size`, keyed by each chunk's last step.
function chunkMean(points, size) {
  const out = [];
  for (let i = 0; i < points.length; i += size) {
    const chunk = points.slice(i, i + size);
    out.push([chunk[chunk.length - 1][0], chunk.reduce((sum, p) => sum + p[1], 0) / chunk.length]);
  }
  return out;
}

// Single-series line chart with crosshair tooltip. Small multiples keep one y-axis per chart.
function lineChart(title, points, { format = (v) => fmt.num(v, 4), xLabel = "step" } = {}) {
  const width = 360, height = 180, pad = { l: 46, r: 12, t: 8, b: 22 };
  const wrap = h("div", { class: "card chart" });
  const last = points.length ? points[points.length - 1] : null;
  wrap.append(h("div", { class: "row" }, h("div", { class: "title" }, title), h("div", { class: "spacer" }),
    last ? h("div", { class: "last" }, `最新 ${format(last[1])}`) : null));
  if (!points.length) { wrap.append(h("div", { class: "muted" }, "暂无数据")); return wrap; }
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  let [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  if (y0 === y1) { const d = Math.abs(y0) * 0.1 || 1; y0 -= d; y1 += d; }
  const sx = (x) => pad.l + ((x - x0) / (x1 - x0)) * (width - pad.l - pad.r);
  const sy = (y) => height - pad.b - ((y - y0) / (y1 - y0)) * (height - pad.t - pad.b);
  const svg = h("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": `${title} 折线图` });
  for (let i = 0; i <= 3; i += 1) {
    const value = y0 + ((y1 - y0) * i) / 3;
    svg.append(h("line", { x1: pad.l, x2: width - pad.r, y1: sy(value), y2: sy(value), stroke: "var(--grid)", "stroke-width": 1 }));
    svg.append(h("text", { x: pad.l - 6, y: sy(value) + 4, "text-anchor": "end", class: "tick" }, format(value)));
  }
  svg.append(h("text", { x: pad.l, y: height - 4, class: "tick" }, `${xLabel} ${x0}`));
  svg.append(h("text", { x: width - pad.r, y: height - 4, "text-anchor": "end", class: "tick" }, String(x1)));
  const d = points.map((p, i) => `${i ? "L" : "M"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join("");
  svg.append(h("path", { d, fill: "none", stroke: "var(--series-1)", "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
  if (points.length <= 30) {
    for (const p of points) svg.append(h("circle", { cx: sx(p[0]), cy: sy(p[1]), r: 4, fill: "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2 }));
  }
  const cross = h("line", { y1: pad.t, y2: height - pad.b, stroke: "var(--axis)", "stroke-width": 1, visibility: "hidden" });
  const dot = h("circle", { r: 5, fill: "var(--series-1)", stroke: "var(--surface-1)", "stroke-width": 2, visibility: "hidden" });
  svg.append(cross, dot);
  const tip = h("div", { class: "tooltip" });
  const hit = h("rect", { x: pad.l, y: 0, width: width - pad.l - pad.r, height, fill: "transparent" });
  const hide = () => { cross.setAttribute("visibility", "hidden"); dot.setAttribute("visibility", "hidden"); tip.style.display = "none"; };
  hit.addEventListener("pointermove", (event) => {
    const box = svg.getBoundingClientRect();
    const x = ((event.clientX - box.left) / box.width) * width;
    let best = points[0];
    for (const p of points) if (Math.abs(sx(p[0]) - x) < Math.abs(sx(best[0]) - x)) best = p;
    cross.setAttribute("x1", sx(best[0])); cross.setAttribute("x2", sx(best[0])); cross.setAttribute("visibility", "visible");
    dot.setAttribute("cx", sx(best[0])); dot.setAttribute("cy", sy(best[1])); dot.setAttribute("visibility", "visible");
    tip.replaceChildren(h("strong", {}, format(best[1])), " ", h("span", { class: "muted" }, `${xLabel} ${best[0]}`));
    tip.style.display = "block";
    tip.style.left = `${(sx(best[0]) / width) * box.width + 8}px`;
    tip.style.top = `${(sy(best[1]) / height) * box.height + 20}px`;
  });
  hit.addEventListener("pointerleave", hide);
  svg.append(hit);
  wrap.append(svg, tip);
  return wrap;
}

function actionOverlay(action) {
  if (!action || !["tap", "swipe", "long_press"].includes(action.type)) return null;
  // Model coordinates are normalized 0..999 on both axes, so the overlay stretches with the screenshot.
  const svg = h("svg", { viewBox: "0 0 1000 1000", preserveAspectRatio: "none" });
  if (action.type !== "swipe") {
    svg.append(h("circle", { cx: action.x, cy: action.y, r: 34, fill: "none", stroke: "#fff", "stroke-width": 10, "vector-effect": "non-scaling-stroke" }));
    svg.append(h("circle", { cx: action.x, cy: action.y, r: 34, fill: "rgba(208,59,59,0.25)", stroke: "#d03b3b", "stroke-width": 6, "vector-effect": "non-scaling-stroke" }));
  } else {
    svg.append(h("line", { x1: action.x1, y1: action.y1, x2: action.x2, y2: action.y2, stroke: "#fff", "stroke-width": 14, "stroke-linecap": "round", "vector-effect": "non-scaling-stroke" }));
    svg.append(h("line", { x1: action.x1, y1: action.y1, x2: action.x2, y2: action.y2, stroke: "#d03b3b", "stroke-width": 8, "stroke-linecap": "round", "vector-effect": "non-scaling-stroke" }));
    svg.append(h("circle", { cx: action.x2, cy: action.y2, r: 20, fill: "#d03b3b" }));
  }
  return svg;
}

function describeAction(action) {
  if (!action) return "–";
  switch (action.type) {
    case "tap": return `tap (${action.x}, ${action.y})`;
    case "long_press": return `long_press (${action.x}, ${action.y}) ${action.duration_ms} ms`;
    case "swipe": return `swipe (${action.x1}, ${action.y1}) → (${action.x2}, ${action.y2})`;
    case "text": return `text "${action.text}"`;
    case "wait": return `wait ${action.duration_ms} ms`;
    case "terminate": return `terminate: ${action.reason}`;
    default: return action.type;
  }
}

// ---------------------------------------------------------------- resources

async function resourcesPage() {
  const root = h("div");
  nodeUi.expanded.clear();  // Entering the page loads no sandboxes until a node is clicked.
  view.replaceChildren(pageHeading("SYSTEM OVERVIEW / 01", "资源总览"), root);
  const render = async () => {
    if (root.contains(document.activeElement) && ["SELECT", "INPUT"].includes(document.activeElement.tagName)) return;
    const [data, catalog, sandboxes] = await Promise.all([
      api("/api/v1/overview"),
      api("/api/v1/catalog"),
      // Only expanded nodes: every sandbox costs a health check and a screenshot, which made the page hang.
      // A failed node shows its error in place instead of "加载中…" forever.
      Promise.all([...nodeUi.expanded].map((id) => api(`/api/v1/sandboxes?node_id=${encodeURIComponent(id)}`)
        .then((rows) => { nodeUi.errors.delete(id); return rows; })
        .catch((error) => { nodeUi.errors.set(id, error.message); return []; })))
        .then((lists) => lists.flat()),
    ]);
    root.replaceChildren(
      h("h3", {}, "节点"),
      h("div", { class: "card" }, nodesTable(data.nodes, sandboxes, render)),
      modelSections(catalog.model_versions),
    );
  };
  await poll(render, 5000);
}

// Resources-page state that survives the 5 s re-render: expanded run groups, and a delete in progress.
const modelUi = { expanded: new Set(), busy: false };

// Models: one formal model per training run (plus imported and merged ones); the rest of a run's
// versions are its checkpoints, and any of them can be switched in as the run's model.
// LoRA and Checkpoint share one section folding each run's versions under one row that can delete them all.
function modelSections(versions) {
  const byRun = new Map();
  for (const m of versions) if (m.run_id) byRun.set(m.run_id, [...(byRun.get(m.run_id) || []), m]);
  const models = versions.filter((m) => m.kind !== "checkpoint");
  const box = h("div");
  const section = (title, hint, rows, options = {}) => [
    h("h3", {}, title, h("span", { class: "hint" }, hint)),
    h("div", { class: "card" }, modelTable(rows, byRun, { noun: title, ...options })),
  ];
  box.replaceChildren(
    h("h3", {}, "模型", h("span", { class: "hint" }, "每个训练实验只有一个正式模型，可在 Checkpoint 列切换")),
    h("div", { class: "card" }, ...[["base", "基础模型", (m) => !m.run_id && !m.metrics?.merged_from],
      ["trained", "训练产出", (m) => m.run_id || m.metrics?.merged_from]].map(([key, title, keep]) => {
      const rows = models.filter((m) => !m.adapter && keep(m));
      return h("details", { class: "node-group model-group", open: modelUi.expanded.has(key), ontoggle: (event) => {
        if (event.currentTarget.open) modelUi.expanded.add(key); else modelUi.expanded.delete(key);
      } },
      h("summary", {}, h("span", { class: "group-title" }, title, h("span", { class: "muted" }, ` · ${rows.length} 个模型`))),
      modelTable(rows, byRun));
    })),
    ...section("LoRA / Checkpoint", "按实验分组。训练、评测和 RSI 迭代只接受完整权重；LoRA checkpoint 可先设为正式模型，再合并权重。",
      [...models.filter((m) => m.adapter), ...versions.filter((m) => m.kind === "checkpoint")], { grouped: true, noun: "版本" }),
  );
  return box;
}

function checkpointName(m) {
  return m.checkpoint_uri ? m.checkpoint_uri.split("/").pop() || m.checkpoint_uri : null;
}

function promote(m) {
  return api(`/api/v1/model-versions/${encodeURIComponent(m.version)}/promote`, { method: "POST" });
}

// A run's model row picks which of the run's versions is formal; other rows just show the directory.
// The pick shows the short directory name, underlined like the concurrency values; a click opens the full list.
function checkpointCell(m, siblings) {
  const live = (siblings || []).filter((s) => s.status !== "RETIRED");
  const name = checkpointName(m);
  if (live.length < 2) {
    return name ? h("span", { class: "mono", title: m.checkpoint_uri }, fmt.short(name)) : h("span", { class: "muted" }, "无 checkpoint");
  }
  const value = h("button", { class: "stepper-value pick mono", title: `${m.checkpoint_uri || m.version}\n点击切换该实验的正式模型`,
    onclick: (event) => { event.stopPropagation(); pick(); } }, fmt.short(name || m.version));
  const pick = () => {
    let open = true;
    const close = () => { if (open) { open = false; select.replaceWith(value); } }; // removal can fire blur again
    const select = h("select", { onclick: (event) => event.stopPropagation(), onblur: close,
      onkeydown: (event) => { if (event.key === "Escape") close(); } },
      live.map((s) => h("option", { value: s.version, selected: s.version === m.version }, `${checkpointName(s)} · ${s.version}`)));
    select.addEventListener("change", async () => {
      const chosen = live.find((s) => s.version === select.value);
      close();
      if (!confirm(`把实验 ${fmt.short(m.run_id)} 的正式模型切换为 ${chosen.version}？${m.version} 会移到 LoRA / Checkpoint 栏。`)) return;
      try { await promote(chosen); route(); } catch (error) { alert(`切换失败：${error.message}`); }
    });
    value.replaceWith(select);
    select.focus();
    try { select.showPicker(); } catch { /* No showPicker: the list is focused, one more click opens it. */ }
  };
  return h("span", { class: "stepper" }, value);
}

function modelTable(models, byRun, { grouped = false, noun = "模型" } = {}) {
  const isCheckpoint = (m) => m.kind === "checkpoint";
  const remove = (versions, what, runId) => deleteModels(versions, { what, runId });
  const columns = [
    { label: "版本", render: (m) => h("div", { class: "row" }, h("span", { class: "mono" }, m.version),
      m.adapter ? h("span", { class: "badge warning", title: ADAPTER_HINT }, "LoRA adapter") : null,
      grouped && !isCheckpoint(m) ? h("span", { class: "badge good" }, "正式模型") : null) },
    { label: "基础模型", render: (m) => m.base_model || "–" },
    { label: "来源", render: (m) => (m.run_id ? h("a", { href: `#/runs/${m.run_id}`, onclick: (event) => event.stopPropagation() }, `实验 ${fmt.short(m.run_id)}`)
      : m.metrics?.merged_from ? `合并自 ${m.metrics.merged_from}` : "导入") },
    { label: "注册状态", render: (m) => modelBadge(m.status) },
    { label: "H800", render: (m) => {
      // A resident H800 service the console keeps for this version; evaluations of the version
      // reuse it instead of deploying a pod.
      if (grouped) return h("span", { class: "muted" }, "–");
      if (m.h800_error) return h("span", { class: "badge critical", title: m.h800_error }, "启动失败");
      if (m.h800_endpoint) return h("span", { class: "badge good", title: m.h800_endpoint }, "已上线");
      return h("span", { class: "muted" }, m.h800_requested_at ? "部署中" : "未上线");
    } },
    { label: "Checkpoint", render: (m) => checkpointCell(m, isCheckpoint(m) ? null : byRun.get(m.run_id)) },
    { label: "", render: (m) => {
      const buttons = [];
      if (isCheckpoint(m) && m.status !== "RETIRED") buttons.push(actionButton(
        "设为正式模型", `把 ${m.version} 设为实验 ${fmt.short(m.run_id)} 的正式模型？原正式模型会移到 LoRA / Checkpoint 栏。`,
        () => promote(m), undefined, "primary"));
      // 上线到 H800 keeps a pod of its own: it serves this version's evaluations and rollout rounds.
      // Full checkpoints are served on demand. LoRA adapters must be merged before evaluation.
      if (m.status !== "RETIRED" && !grouped) {
        const deployed = Boolean(m.h800_requested_at);
        buttons.push(actionButton(
          deployed ? "下线 H800" : "上线到 H800",
          deployed ? `下线 ${m.version} 的 H800 常驻服务？正在用它评测的 trial 会失败。`
            : `在 H800 上常驻 ${m.version}？会占一张卡，直到手动下线；之后该版本的评测和 rollout 直接用它。`,
          () => api(`/api/v1/model-versions/${encodeURIComponent(m.version)}/${deployed ? "offline" : "online"}`,
            { method: "POST" }),
          undefined,
          deployed ? "danger" : "",
        ));
      }
      if (m.adapter && !isCheckpoint(m) && m.status !== "RETIRED") {
        buttons.push(h("button", { title: ADAPTER_HINT, onclick: (event) => { event.stopPropagation(); mergeModel(m); } }, "合并完整权重"));
      }
      if (!m.protected) buttons.push(h("button", { class: "danger", onclick: (event) => {
        event.stopPropagation();
        remove([m.version], `${noun} ${m.version}`, m.run_id);
      } }, "删除"));
      return h("div", { class: "row" }, buttons);
    } },
  ];
  if (!grouped) return table(columns, models);
  const deleteAll = (rows) => {
    const versions = rows.filter((m) => !m.protected).map((m) => m.version);
    return versions.length ? h("button", { class: "danger", onclick: (event) => {
      event.preventDefault();  // inside <summary>: don't toggle the group
      event.stopPropagation();
      remove(versions, `实验 ${fmt.short(rows[0].run_id)} 的全部 ${versions.length} 个 ${noun}`, rows[0].run_id);
    } }, "全部删除") : null;
  };
  return groupedTable(columns, models, deleteAll);
}

// Each training run's versions fold under a <details> group (collapsed by default), like the node groups.
function groupedTable(columns, models, deleteAll) {
  // In a group the run is in the summary and H800 is always "–" for these rows.
  const cols = columns.filter((c) => c.label !== "来源" && c.label !== "H800");
  const groups = new Map();
  for (const m of models) {
    const key = m.run_id ? `run:${m.run_id}` : "imported";
    groups.set(key, [...(groups.get(key) || []), m]);
  }
  if (!groups.size) return table(cols, []);
  return h("div", {}, [...groups].map(([key, rows]) => {
    const names = rows.map(checkpointName).filter(Boolean);
    const range = names.length > 1 ? ` · ${names[0]} … ${names[names.length - 1]}` : names.length ? ` · ${names[0]}` : "";
    const runId = rows[0].run_id;
    return h("details", { class: "node-group model-group", open: modelUi.expanded.has(key), ontoggle: (event) => {
      if (event.currentTarget.open) modelUi.expanded.add(key); else modelUi.expanded.delete(key);
    } },
    h("summary", {}, h("span", { class: "group-title" },
      runId ? h("a", { href: `#/runs/${runId}`, onclick: (event) => event.stopPropagation() }, `实验 ${fmt.short(runId)}`) : "导入",
      h("span", { class: "muted" }, ` · ${rows.length} 个版本${range}`)),
    runId ? deleteAll(rows) : null),
    table(cols, rows));
  }));
}

async function mergeModel(m) {
  const target = prompt(
    `把 ${m.version} 的 LoRA adapter 合并进基础模型，注册为新的完整权重模型。\n`
    + "合并在一个 H800 Pod 里进行，排队调度加合并通常几分钟；完成后新模型出现在模型栏。\n"
    + "BF16 合并可能改变输出。合并完成后，请使用新模型训练、评测或进行 RSI 迭代。\n\n新模型名：",
    `${m.version}-merged`);
  if (target === null) return;
  try {
    const merged = await api(`/api/v1/model-versions/${encodeURIComponent(m.version)}/merge`, {
      method: "POST", body: JSON.stringify({ target_version: target.trim() }) });
    alert(`已提交合并 ${merged.version}；完成后出现在模型栏，失败原因见 launcher 日志。`);
    route();
  } catch (error) { alert(`合并失败：${error.message}`); }
}

// Nodes whose started-sandbox list is open; module-level so it survives the 5 s re-render.
const nodeUi = { expanded: new Set(), groups: new Set(), errors: new Map() };

function nodeRoleLabel(role, backend) {
  // OSWorld shares the docker role with the Android Emulator but runs an Ubuntu desktop.
  if (role === "docker" && backend === "osworld") return "OS Docker";
  return { gpu: "GPU 训练/推理", microvm: "Android microVM", docker: "Android Docker" }[role] || role;
}

function nodeGroups(nodes) {
  const groups = new Map();
  for (const node of nodes) {
    const key = `${node.role}:${node.resources.runtime_backend || "unknown"}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(node);
  }
  return groups;
}

// `refresh` re-renders with the expanded nodes' sandboxes, which are fetched only once a node is opened.
function nodesTable(nodes, sandboxes = [], refresh = null) {
  const columns = [
    { label: "节点", render: (n) => h("div", {}, h("div", {}, n.node_id), h("div", { class: "muted" }, n.address || "")) },
    { label: "角色", render: (n) => nodeRoleLabel(n.role, n.resources.runtime_backend) },
    { label: "状态", render: (n) => badge(n.status) },
    { label: "资源", render: (n) => (n.role === "gpu" ? gpuCell(n.resources) : hostCell(n.resources)) },
    { label: "Sandbox", num: true, render: (n) => (n.role === "gpu" ? (n.resources.active_run ? fmt.short(n.resources.active_run) : "空闲") : h("button", { class: "link-count", title: "点击查看该节点已启动的 sandbox", onclick: (event) => {
      const row = event.currentTarget.closest("tr");
      if (nodeUi.expanded.delete(n.node_id)) {
        if (row.nextElementSibling?.classList.contains("expanded")) row.nextElementSibling.remove();
        return;
      }
      nodeUi.expanded.add(n.node_id);
      row.after(h("tr", { class: "expanded" }, h("td", { colSpan: row.children.length, class: "muted" }, "加载中…")));
      refresh?.();
    } }, `${n.active_sandboxes} / ${n.capacity.sandboxes ?? "?"}`)) },
    { label: "集群", render: clusterCell },
    { label: "并发设置", render: concurrencyCell },
    { label: "最近心跳", render: (n) => fmt.time(n.last_heartbeat_at) },
  ];
  const nodeTable = (rows) => table(columns, rows, null, (n) => (!nodeUi.expanded.has(n.node_id) ? null
    : nodeUi.errors.has(n.node_id) ? h("div", { class: "error-text" }, `加载 sandbox 失败：${nodeUi.errors.get(n.node_id)}`)
      : sandboxTable(sandboxes.filter((s) => s.node_id === n.node_id))));
  if (!nodes.length) return nodeTable(nodes);
  return h("div", {}, [...nodeGroups(nodes)].map(([key, rows]) => {
    const first = rows[0], runtime = first.resources.runtime_backend;
    const title = `${nodeRoleLabel(first.role, runtime)}${first.role === "gpu" && !runtime ? "" : ` · ${runtime || "unknown"}`}`;
    return h("details", { class: "node-group", open: nodeUi.groups.has(key), ontoggle: (event) => {
      if (event.currentTarget.open) nodeUi.groups.add(key); else nodeUi.groups.delete(key);
    } },
    h("summary", {}, `${title} · ${rows.length} 个节点 · ${rows.filter((n) => n.status === "READY").length} 在线`),
    nodeTable(rows));
  }));
}

const CONCURRENCY = { sandboxes: "Sandbox", training_runs: "训练", evaluations: "评测推理（每个模型一个 Pod）" };
const CEILING_PARTS = { platform: "平台", cpu: "CPU", memory: "内存", network: "网络地址" };

// Why the ceiling is what it is, so the user knows what raising it would take.
function ceilingReason(node, key) {
  const parts = node.resources.sandbox_ceiling;
  if (key === "sandboxes" && parts) {
    const known = Object.entries(parts).filter(([, v]) => v !== null && v !== undefined);
    return `按每个 sandbox 的配额估算：${known.map(([k, v]) => `${CEILING_PARTS[k] || k} ${v}`).join("、")}，取最小值`;
  }
  return "由节点启动参数设定（H800 为 launcher 的 --max-runs / --max-serving，队列配额无法读取）";
}

// H800 launcher with several kubeconfigs: the choice is stored like a limit and applied on its next heartbeat.
function clusterCell(node) {
  const r = node.resources, max = node.capacity.max_cluster;
  if (typeof max !== "number" || !r.clusters) return h("span", { class: "muted" }, r.cluster || "–");
  // Same look as the concurrency values: an underlined value; a click swaps in the list.
  const value = h("button", { class: "stepper-value pick", title: "点击切换集群", onclick: () => pick() },
    r.clusters[node.capacity.cluster - 1] || r.cluster);
  const pick = () => {
    let open = true;
    const close = () => { if (open) { open = false; select.replaceWith(value); } }; // removal can fire blur again
    const select = h("select", { "aria-label": "切换集群", onblur: close,
      onkeydown: (event) => { if (event.key === "Escape") close(); } },
      r.clusters.map((name, i) => h("option", { value: i + 1, selected: node.capacity.cluster === i + 1 }, name)));
    select.addEventListener("change", async () => {
      const chosen = Number(select.value), name = r.clusters[chosen - 1];
      close();
      if (chosen === node.capacity.cluster) return;
      if (!confirm(`切换到集群 ${name}？\n运行中的训练/评测结束后才会切换；已上线的模型会在新集群重新拉起（期间短暂不可用）。`)) return;
      value.disabled = true;
      try {
        await api(`/api/v1/nodes/${encodeURIComponent(node.node_id)}/limits`, { method: "PUT", body: JSON.stringify({ cluster: chosen }) });
        node.capacity.cluster = chosen;
        value.textContent = name;
      } catch (error) { alert(`切换失败：${error.message}`); }
      value.disabled = false;
    });
    value.replaceWith(select);
    select.focus();
    try { select.showPicker(); } catch { /* No showPicker: the list is focused, one more click opens it. */ }
  };
  return h("div", {}, h("span", { class: "stepper" }, "集群", value),
    r.cluster_pending ? h("div", { class: "muted" }, `待切换到 ${r.cluster_pending}：等运行中的训练/评测结束`) : null);
}

function concurrencyCell(node) {
  const keys = Object.keys(CONCURRENCY).filter((key) => node.capacity[key] !== undefined);
  if (!keys.length) return h("span", { class: "muted" }, "–");
  return h("div", {}, keys.map((key) => {
    const max = node.capacity[`max_${key}`];
    const label = CONCURRENCY[key];
    if (typeof max !== "number") return h("div", { class: "secondary" }, `${label} ${node.capacity[key]}（不可调）`);
    return h("div", { class: "row", title: `${ceilingReason(node, key)}。\n调低不会中断运行中的任务，只是暂停接收新任务；约 10 秒内生效。` },
      h("span", { class: "stepper" }, label, concurrencyStepper(node, key, max)),
      h("span", { class: "muted" }, `上限 ${max}`));
  }));
}

// The current value; clicking it opens a number input (Enter/blur saves, Esc cancels).
function concurrencyStepper(node, key, max) {
  let value = node.capacity[key];
  const num = h("button", { class: "stepper-value", title: "点击修改", onclick: () => edit() }, value);
  const set = async (next) => {
    if (next === value) return;
    if (!Number.isInteger(next) || next < 1 || next > max) { alert(`请输入 1–${max} 的整数`); return; }
    num.disabled = true; // one request at a time so changes can't land out of order
    try {
      const result = await api(`/api/v1/nodes/${encodeURIComponent(node.node_id)}/limits`, {
        method: "PUT", body: JSON.stringify({ [key]: next }) });
      value = result.capacity[key];
      num.textContent = value;
    } catch (error) { alert(`调整失败：${error.message}`); }
    num.disabled = false;
  };
  const edit = () => {
    let done = false;
    const finish = (commit) => {
      if (done) return; // Enter removes the input, which can fire blur again
      done = true;
      input.replaceWith(num);
      if (commit && input.value !== "") set(Number(input.value));
    };
    const input = h("input", { type: "number", min: 1, max, value, class: "stepper-input",
      onkeydown: (event) => { if (event.key === "Enter") finish(true); else if (event.key === "Escape") finish(false); },
      onblur: () => finish(true) });
    num.replaceWith(input);
    input.focus();
    input.select();
  };
  return num;
}

function meter(fraction) {
  return h("div", { class: "meter", role: "meter", "aria-valuenow": Math.round(fraction * 100), "aria-valuemin": 0, "aria-valuemax": 100 },
    h("div", { style: `width:${Math.min(100, Math.max(0, fraction * 100)).toFixed(0)}%` }));
}

function hostCell(r) {
  const memUsed = r.memory_total_bytes - r.memory_available_bytes;
  const diskUsed = r.disk_total_bytes - r.disk_free_bytes;
  return h("div", { style: "min-width:260px" },
    h("div", {}, `CPU ${r.cpu_count} 核 · load ${fmt.num(r.load_1m, 1)} · KVM ${r.kvm_available ? "可用" : "不可用"} · ${r.runtime_backend}`),
    h("div", { class: "secondary" }, `内存 ${fmt.bytes(memUsed)} / ${fmt.bytes(r.memory_total_bytes)}`), meter(memUsed / r.memory_total_bytes),
    h("div", { class: "secondary" }, `磁盘 ${fmt.bytes(diskUsed)} / ${fmt.bytes(r.disk_total_bytes)}`), meter(diskUsed / r.disk_total_bytes));
}

function gpuCell(r) {
  if (!r.gpus?.length) return h("span", { class: "muted" }, "未上报 GPU");
  return h("div", { style: "min-width:260px" }, r.gpus.map((g) => h("div", {},
    h("div", {}, `GPU${g.index} ${g.name} · ${g.temperature_c}°C`),
    h("div", { class: "secondary" }, `利用率 ${g.utilization_percent}%`), meter(g.utilization_percent / 100),
    h("div", { class: "secondary" }, `显存 ${fmt.num(g.memory_used_mib / 1024, 1)} / ${fmt.num(g.memory_total_mib / 1024, 1)} GiB`),
    meter(g.memory_used_mib / g.memory_total_mib))));
}

function sandboxTable(rows) {
  return table([
    { label: "截图", render: (s) => (s.latest_step !== null
      ? h("img", { class: "thumb", src: `/api/v1/sandboxes/${encodeURIComponent(s.sandbox_id)}/screenshot?step=${s.latest_step}`, alt: "最新截图" })
      : h("div", { class: "thumb" })) },
    { label: "Sandbox", render: (s) => h("div", {}, h("div", { class: "mono" }, s.sandbox_id), h("div", { class: "muted" }, s.node_id || "")) },
    { label: "VM 状态", render: (s) => h("div", {}, s.state, s.healthy === false ? h("span", { class: "error-text" }, " 不健康") : "") },
    { label: "任务", render: (s) => h("div", {}, badge(s.task_status), " ", h("a", { href: `#/episodes/${s.episode_id}` }, `${s.task_type} · ${s.policy_version}`),
      h("div", { class: "muted" }, s.eval_id ? `评测 ${fmt.short(s.eval_id)}` : s.run_id ? `训练 ${fmt.short(s.run_id)}` : "手动任务")) },
    { label: "步数", num: true, render: (s) => `${s.current_step} / ${s.max_steps}` },
    { label: "Lease 剩余", num: true, render: (s) => (s.lease_id ? `${s.lease_remaining_seconds}s` : "–") },
    { label: "", render: (s) => h("button", { class: "danger", onclick: async (event) => {
      event.stopPropagation();
      if (!confirm(`销毁 ${s.sandbox_id}？对应任务会被取消。`)) return;
      try { await api(`/api/v1/sandboxes/${encodeURIComponent(s.sandbox_id)}/destroy`, { method: "POST" }); } catch (e) { alert(e.message); }
    } }, "销毁") },
  ], rows);
}

// ---------------------------------------------------------------- training runs

const METRIC_LABELS = {
  "rollout/reward_mean": ["每轮 reward 均值", "round"],
  "rollout/success_rate": ["每轮任务成功率", "round", fmt.pct],
  "rollout/invalid_output_rate": ["每轮非法输出率", "round", fmt.pct],
  "rollout/reward_std": ["每轮 reward 标准差", "round"],
  "rollout/mean_steps": ["每轮平均步数", "round"],
  "rollout/zero_variance_groups": ["零方差组数（终局 reward 相同）", "round"],
  "rollout/adjacent_repeat_rate": ["相邻相同动作比例", "round", fmt.pct],
  "rollout/stuck_episode_rate": ["含无进展重复动作的轨迹比例", "round", fmt.pct],
  "rollout/entropy": ["每轮采样熵 nats/token（按采样 temperature / top-k / top-p）", "round", (v) => fmt.num(v, 3)],
  "train/loss": ["loss（样本步）", "样本步"],
  "train/entropy": ["策略熵 nats/token（样本步）", "样本步", (v) => fmt.num(v, 3)],
  "train/ratio": ["策略比 ratio（样本步，更新窗口内共享同一权重）", "样本步"],
  "train/clipped": ["clip 率（样本步，按更新窗口均值）", "样本步", (v) => `${(v * 100).toFixed(1)}%`],
  "train/advantage": ["advantage（样本步）", "样本步"],
  "train/learning_rate": ["学习率", "样本步", (v) => Number(v).toExponential(1)],
  "gpu/utilization_percent": ["GPU 利用率 %", "秒", (v) => fmt.num(v, 0)],
  "gpu/memory_used_mib": ["显存 MiB", "秒", (v) => fmt.num(v, 0)],
};

const ALGORITHM_LABELS = { sft: "SFT", grpo: "GRPO", dapo: "DAPO", dr_grpo: "Dr. GRPO", gigpo: "GiGPO" };
function algorithmLabel(algorithm) {
  return ALGORITHM_LABELS[algorithm] || algorithm.toUpperCase();
}

// Config knobs each algorithm consumes; the form shows and submits only these.
const SHARED_KNOBS = ["learning_rate", "epochs", "gradient_accumulation", "max_grad_norm", "batch_size", "cache_preprocessed", "gradient_checkpointing", "max_steps", "checkpoint_every", "eval_trials", "seed"];
// Policy-algorithm components (training_agent.ALGORITHM_PRESETS); blank keeps the algorithm's preset.
const COMPONENT_KNOBS = ["advantage_std", "drop_zero_variance_groups", "clip_epsilon_high", "overlong", "overlong_penalty",
  "loss_normalization", "loss_normalization_constant", "step_advantage_omega", "step_advantage_gamma", "invalid_output_reward",
  "stuck_penalty"];
const ALGORITHM_KNOBS = {
  // RL inherits output_format from the sampling checkpoint and keeps rollout order; neither is a free RL knob.
  sft: ["finetuning_method", "output_format", "shuffle", "train_merger_mlp", ...SHARED_KNOBS, "resume_every_updates"],
  grpo: ["finetuning_method", "rounds", "tasks_per_round", "group_size", "mixed_group_resamples", "temperature", "clip_epsilon", ...SHARED_KNOBS, ...COMPONENT_KNOBS],
};
ALGORITHM_KNOBS.dapo = ALGORITHM_KNOBS.dr_grpo = ALGORITHM_KNOBS.gigpo = ALGORITHM_KNOBS.grpo;
// Shown next to each component: what blank means for the chosen algorithm. Mirrors ALGORITHM_PRESETS.
const PRESET_LABELS = {
  advantage_std: { grpo: "除", dapo: "除", dr_grpo: "不除", gigpo: "不除" },
  drop_zero_variance_groups: { grpo: "不舍弃", dapo: "舍弃", dr_grpo: "不舍弃", gigpo: "不舍弃" },
  clip_epsilon_high: { grpo: "同 clip ε", dapo: "0.28", dr_grpo: "同 clip ε", gigpo: "同 clip ε" },
  overlong: { grpo: "当作失败", dapo: "屏蔽", dr_grpo: "当作失败", gigpo: "当作失败" },
  loss_normalization: { grpo: "每条轨迹步数", dapo: "整批总步数", dr_grpo: "常数", gigpo: "整批总步数" },
  step_advantage_omega: { grpo: "0（关）", dapo: "0（关）", dr_grpo: "0（关）", gigpo: "1" },
};
const presetSelect = (options) => h("select", {}, h("option", { value: "" }, "按算法默认"),
  options.map(([value, label]) => h("option", { value }, label)));
const yesNo = (on) => h("select", {}, h("option", { value: "true", selected: on }, "是"), h("option", { value: "false", selected: !on }, "否"));

// Set by "复用配置" on a run detail page and consumed by the next runs page render.
let pendingRecipe = null;

async function runsPage() {
  const catalog = await api("/api/v1/catalog");
  const list = h("div", { class: "card" });
  const form = runForm(catalog);
  view.replaceChildren(
    pageHeading("TRAINING LAB / 03", "训练实验"),
    form,
    h("h3", {}, "实验列表"),
    list,
  );
  if (pendingRecipe) { form.load(pendingRecipe); pendingRecipe = null; }
  await poll(async () => {
    const runs = await api("/api/v1/training/runs");
    list.replaceChildren(table([
      { label: "实验", render: (r) => h("a", { href: `#/runs/${r.run_id}` }, fmt.short(r.run_id)) },
      { label: "算法", render: (r) => algorithmLabel(r.algorithm) },
      { label: "Runtime", render: (r) => r.runtime_backend || "unknown" },
      { label: "基础模型", key: "base_model" },
      { label: "数据", render: (r) => runData(r) || "–" },
      { label: "状态", render: (r) => badge(r.status) },
      { label: "reward 均值", num: true, render: (r) => r.algorithm === "sft" ? "–" : fmt.num(r.metrics["rollout/reward_mean"]) },
      { label: "产出模型", render: (r) => r.metrics.model_version || "–" },
      { label: "创建时间", render: (r) => fmt.time(r.created_at) },
      { label: "", render: (r) => runActions(r) },
    ], runs, (r) => { location.hash = `#/runs/${r.run_id}`; }));
  }, 5000);
}

function runData(run) {
  return run.dataset_version || run.config.train_set || (run.config.tasks || []).map((t) => t.app_image).join(", ");
}

function taskSetLabel(set) {
  return `${set.label}（${set.tasks.length} 题）`;
}

// An evaluation's tasks, short: the task set's name when they are exactly one set, else the first few and a count.
// The full list stays available as the hover title.
// One line in the cell; the full text is in the title.
function truncated(text, full = text) {
  return h("span", { title: full, style: "display:block; max-width:22ch; white-space:nowrap; overflow:hidden; text-overflow:ellipsis" }, text);
}

function taskSummary(tasks, taskSets = [], shown = 3) {
  const images = tasks.map((t) => t.app_image);
  const full = images.join(", ");
  const set = taskSets.find((s) => s.tasks.length === images.length && s.tasks.every((t, i) => t.app_image === images[i]));
  // Tasks of one app share its image name; show it once.
  const apps = new Set(images.map((image) => image.split(":")[0]));
  const app = apps.size === 1 && images[0].includes(":") ? [...apps][0] : null;
  const names = app ? images.map((image) => image.slice(app.length + 1)) : images;
  const listed = names.length <= shown ? names.join(", ") : `${names.slice(0, shown).join(", ")} … 共 ${names.length} 题`;
  const text = set ? taskSetLabel(set) : app ? `${app}: ${listed}` : listed;
  return truncated(text, full);
}

function field(label, input, hint) {
  return h("label", {}, label, input, hint ? h("span", { class: "hint" }, hint) : null);
}

function runtimeLabel(backend) {
  return {
    firecracker: "Firecracker · Android microVM",
    docker_emulator: "Docker Emulator · Camera/SMS",
    osworld: "Docker · OSWorld desktop",
  }[backend] || backend;
}

function runForm(catalog) {
  const models = fullWeightModels(catalog.model_versions);
  const runtimeBackends = catalog.runtime_backends || [catalog.runtime_backend || "firecracker"];
  const defaultBackend = catalog.runtime_backend || runtimeBackends[0];
  const message = h("div");
  const trainSets = catalog.task_sets.filter((s) => s.purpose === "train");
  const evalSets = catalog.task_sets.filter((s) => s.purpose === "eval");
  const onlineSets = h("optgroup", { label: "在线题目集" }, trainSets.map((s) => h(
    "option", { value: `set:${s.name}`, selected: s.name === "android_world-train" }, taskSetLabel(s))));
  const inputs = {
    algorithm: h("select", {},
      h("option", { value: "grpo" }, "GRPO（在线 rollout）"),
      h("option", { value: "dapo" }, "DAPO（动态采样 · clip-higher · 截断过滤）"),
      h("option", { value: "dr_grpo", selected: true }, "Dr. GRPO（去掉 std 与长度归一）"),
      h("option", { value: "gigpo" }, "GiGPO（episode + 相同状态步骤级优势）"),
      h("option", { value: "sft" }, "SFT（离线数据集）")),
    finetuning_method: h("select", {}, h("option", { value: "full" }, "全参数"), h("option", { value: "lora" }, "LoRA（FP32 adapter）")),
    output_format: h("select", {},
      h("option", { value: "action-v1" }, "action-v1（只输出动作）"),
      h("option", { value: "thought-action-v1" }, "thought-action-v1（短 thought + 动作）"),
      h("option", { value: "desktop-action-v1" }, "desktop-action-v1（OSWorld 桌面动作）"),
      h("option", { value: "desktop-thought-action-v1" }, "desktop-thought-action-v1（OSWorld：短 thought + 桌面动作）")),
    shuffle: yesNo(true),
    train_merger_mlp: yesNo(true),
    runtime_backend: h("select", {}, runtimeBackends.map((backend) => h(
      "option", { value: backend, selected: backend === defaultBackend }, runtimeLabel(backend)))),
    base_model: h("select", { required: true }, modelOptions(models, (m) => h("option", { value: m.version }, m.version))),
    model_name: h("input", { type: "text", maxlength: 100, pattern: "[A-Za-z0-9][A-Za-z0-9._-]*", placeholder: "例如 android-world-grpo" }),
    data: h("select", { required: true }, h("option", { value: "" }, "请选择"), onlineSets,
      h("optgroup", { label: "离线轨迹数据集" }, catalog.datasets.map((d) => h(
        "option", { value: `ds:${d.dataset_version}` }, `${d.dataset_version}（${d.sample_count} 条）`)))),
    eval_set: h("select", {}, evalSets.map((s) => h(
      "option", { value: s.name, selected: s.name === "android_world-eval" }, taskSetLabel(s)))),
    eval_step_budget: h("select", {},
      h("option", { value: "official", selected: true }, "官方步数（每题 10 × complexity）"),
      h("option", { value: "fixed" }, "固定步数（SFT 50 步，在线算法同 rollout）")),
    rounds: h("input", { type: "number", min: 1, max: 100, value: 20 }),
    tasks_per_round: h("input", { type: "number", min: 1, max: 16, value: 8 }),
    group_size: h("input", { type: "number", min: 2, max: 16, value: 8 }),
    mixed_group_resamples: h("input", { type: "number", min: 0, max: 3, value: 0 }),
    temperature: h("input", { type: "number", min: 0, max: 2, step: 0.1, value: 1.0 }),
    max_steps: h("input", { type: "number", min: 1, max: 50, value: 50 }),
    learning_rate: h("input", { type: "number", min: 1e-9, max: 1e-3, step: "any", value: 1e-6 }),
    epochs: h("input", { type: "number", min: 1, max: 10, value: 1 }),
    gradient_accumulation: h("input", { type: "number", min: 1, max: 64, value: 16 }),
    batch_size: h("input", { type: "number", min: 1, max: 16, value: 1 }),
    cache_preprocessed: yesNo(true),
    gradient_checkpointing: yesNo(false),
    clip_epsilon: h("input", { type: "number", min: 0.01, max: 1, step: 0.01, value: 0.2 }),
    clip_epsilon_high: h("input", { type: "number", min: 0.01, max: 1, step: 0.01, placeholder: "按算法默认" }),
    max_grad_norm: h("input", { type: "number", min: 0.01, max: 1000, step: "any", placeholder: "不裁剪" }),
    advantage_std: presetSelect([["true", "除以组内 std"], ["false", "不除（只减均值）"]]),
    drop_zero_variance_groups: presetSelect([["true", "舍弃"], ["false", "不舍弃"]]),
    overlong: presetSelect([["fail", "当作失败（reward 0）"], ["mask", "屏蔽（不训练，仍计入基线）"], ["penalty", "惩罚（reward 取下面的值）"]]),
    overlong_penalty: h("input", { type: "number", min: -1, max: 0, step: 0.05, value: -0.1 }),
    loss_normalization: presetSelect([["per_rollout", "每条轨迹步数 |o_i|"], ["batch_steps", "整批总步数 Σ|o_i|"], ["constant", "常数（见下）"]]),
    loss_normalization_constant: h("input", { type: "number", min: 1, max: 1000, placeholder: "默认 = 最大步数" }),
    step_advantage_omega: h("input", { type: "number", min: 0, max: 10, step: 0.1, placeholder: "按算法默认" }),
    step_advantage_gamma: h("input", { type: "number", min: 0.01, max: 1, step: 0.01, placeholder: "默认 0.95" }),
    invalid_output_reward: h("input", { type: "number", min: -1, max: 0, step: 0.05, value: -0.2 }),
    stuck_penalty: h("input", { type: "number", min: -1, max: 0, step: 0.05, value: 0 }),
    eval_trials: h("input", { type: "number", min: 0, max: 50, value: 1 }),
    checkpoint_every: h("input", { type: "number", min: 1, max: 100, value: 5, placeholder: "只保留正式模型" }),
    resume_every_updates: h("input", { type: "number", min: 1, max: 100000, placeholder: "留空 = 仅 epoch 末保存" }),
    seed: h("input", { type: "number", value: 0 }),
  };
  const knobLabels = {};
  const knob = (key, label, hint) => (knobLabels[key] = field(label, inputs[key], hint));
  const presetHints = {};
  const component = (key, label, hint) => {
    presetHints[key] = h("span", { class: "hint" });
    return (knobLabels[key] = h("label", {}, label, inputs[key], presetHints[key], h("span", { class: "hint" }, hint)));
  };
  // Collapsed by default: every blank component keeps the chosen algorithm's preset (README 策略优化算法).
  const components = h("details", { class: "wide" }, h("summary", {}, "高级：算法组件（留空 = 按算法默认）"),
    h("div", { class: "form", style: "margin-top:8px" },
      component("advantage_std", "优势除以组内 std", "GRPO 的 (r − mean) / std；不除就是 Dr. GRPO 的 r − mean，避免 reward 方差小的组被放大"),
      component("drop_zero_variance_groups", "舍弃优势全为 0 的组", "组内 reward 全相同时没有梯度。舍弃后它不再占用长度归一化的分母（DAPO 的动态采样，但不补采）"),
      component("clip_epsilon_high", "clip ε 上界", "比值上界为 1 + 这个值，下界仍是 1 − clip ε。留空：DAPO 0.28，其余同 clip ε（对称）"),
      component("overlong", "超长轨迹（到最大步数）", "当作失败：reward 0；屏蔽：不训练，但计入组内基线（DAPO overlong filtering）；惩罚：reward 改为下面的值"),
      component("overlong_penalty", "超长惩罚 reward", "仅在“超长轨迹 = 惩罚”时生效，−1 到 0；无效输出默认 −0.2，未解出 0"),
      component("loss_normalization", "长度归一化", "每步 loss 的权重分母。每条轨迹步数：每条轨迹权重相同；整批总步数：每步权重相同；常数：Dr. GRPO 的 1 / (常数 × 轨迹数)"),
      component("loss_normalization_constant", "归一化常数", "仅在“长度归一化 = 常数”时生效，留空 = 每条 rollout 最大步数"),
      component("step_advantage_omega", "步级优势权重 ω", "GiGPO 的 A_E + ω · A_S：同组里页面状态相同的步按折扣回报比较。0 关闭；其它算法也可以打开"),
      component("step_advantage_gamma", "步级折扣 γ", "GiGPO 的回报 γ^(T−t) · R，留空 0.95"),
      component("invalid_output_reward", "无效输出 reward", "JSON 不合法或点到按钮以外的轨迹的 reward，−1 到 0，默认 −0.2；只影响训练，评测成功率不变"),
      knob("stuck_penalty", "无进展重复动作惩罚", "连续 3 次相同动作且 UI/画面未变化时，给该步额外负 advantage；成功轨迹不罚。默认 0，只影响训练，评测 reward 不变")));
  const submit = h("button", { class: "primary", type: "submit", disabled: !models.length }, "创建实验");
  const form = h("form", { class: "form", onsubmit: async (event) => {
    event.preventDefault();
    const data = inputs.data.value;
    const backend = inputs.runtime_backend.value;
    const knobs = ALGORITHM_KNOBS[inputs.algorithm.value].filter((key) => !inputs[key].disabled).map((key) => {
      const input = inputs[key];
      if (input.tagName === "SELECT") {
        const v = input.value;
        return [key, v === "true" ? true : v === "false" ? false : v === "" && COMPONENT_KNOBS.includes(key) ? null : v];
      }
      return [key, input.type === "number" ? (input.value === "" ? null : Number(input.value)) : input.value];
    });
    const body = {
      algorithm: inputs.algorithm.value,
      base_model: inputs.base_model.value,
      dataset_version: data.startsWith("ds:") ? data.slice(3) : null,
      environment_version: `android-${backend}-v1`,
      reward_version: "android-task-v1",
      runtime_backend: backend,
      config: { model_name: inputs.model_name.value.trim() || null, ...Object.fromEntries(knobs),
        train_set: data.startsWith("set:") ? data.slice(4) : null, eval_set: inputs.eval_set.value,
        eval_step_budget: inputs.eval_step_budget.value },
    };
    submit.disabled = true;
    try {
      const run = await api("/api/v1/training/runs", { method: "POST", body: JSON.stringify(body), headers: { "Idempotency-Key": idempotencyKey() } });
      location.hash = `#/runs/${run.run_id}`;
    } catch (error) {
      message.replaceChildren(h("p", { class: "error-text" }, `创建失败：${error.message}`));
    } finally { submit.disabled = false; }
  } },
  field("算法", inputs.algorithm, "4 种在线算法共用同一套 rollout，只是 advantage 和每步 loss 权重不同（见使用教程）。默认 Dr. GRPO：多步任务里不按轨迹长度归一，短的成功轨迹不会被压低权重"),
  field("Runtime", inputs.runtime_backend, "rollout 用的 Android 环境。Firecracker：microVM，模板快照克隆约 1 秒就绪；Docker：Redroid 容器，不支持快照，截图与 Firecracker 不完全相同，成功率不能直接比"),
  field("基础模型", inputs.base_model, models.length ? "只选完整权重。LoRA SFT 选择合并版时自动续训原 adapter；全参数训练直接用所选权重。" : "暂无可用的完整权重，请先注册模型或在资源页合并 LoRA。"),
  field("模型产物名称", inputs.model_name, "可选，默认用实验 ID。只允许字母、数字、点、下划线和短横线；每轮自动加后缀，如 -r0、-r11"),
  field("数据集", inputs.data, "在线算法选题目集：每轮从中抽题，在真实 Android 上采样。选轨迹数据集则离线训练。SFT 只能选轨迹数据集"),
  knob("finetuning_method", "微调方式", "全参数：直接训练完整权重。LoRA SFT：原始模型新建 adapter，合并模型续训原 adapter，merger 设置须与原配方一致。在线 RL 从所选完整权重开始，后续轮次沿用本实验的 adapter"),
  knob("output_format", "输出格式", "必须与数据集的 output_format 一致。thought-action-v1 在动作前输出不超过 30 词的观察与意图；在线 RL 自动继承采样 checkpoint 的格式"),
  knob("shuffle", "打乱训练样本", "SFT 每个 epoch 按 seed 重新打乱；在线 RL 保持 rollout 顺序，不提供此开关"),
  knob("train_merger_mlp", "全量训练视觉 merger", "仅 LoRA；额外全量训练视觉-语言投影层（MiniCPM-V：model.merger.mlp.0，约 2,597 万参数；Qwen3-VL：model.visual.merger）"),
  field("评测题目集", inputs.eval_set, "训练结束后自动评测用，只能选评测题目集；选好训练题目集后默认换成同一类的评测集"),
  field("评测步数上限", inputs.eval_step_budget, "训练后自动评测的步数：官方步数按 AndroidWorld 每题 10 × complexity（10–120 步）；固定步数沿用旧口径，便于和旧模型的自动评测对比"),
  knob("rounds", "轮数", "每轮：用上一轮的策略采样、再训练一次，最多 100 轮。每道题练到的次数 = 轮数 × 每轮题目数 ÷ 题目集大小，默认 20 × 8 ÷ 95 ≈ 1.7 次；想多练同一批题就缩小题目集或加轮数。实际耗时随题目和步数变化"),
  knob("tasks_per_round", "每轮题目数", "按 seed 洗牌后依次取题，题目集做完一遍才会重复，最多 16。每轮 rollout 数 = 题目数 × group size，默认 8 × 8 = 64。题少则每次更新只来自几道题、噪声大；题多则每轮更慢、两次采样之间策略改得更多"),
  knob("group_size", "每组 rollout 数 (group size)", "同一道题采样几次，advantage 在组内比较。组内 reward 全相同时这组不参与训练；8 比 4 更容易出现成功和失败混在一组"),
  knob("mixed_group_resamples", "零方差组补采次数", "终局 reward 全相同的组追加一整组新 seed，原轨迹仍留在基线中，避免只保留好结果。0 关闭，最多 3 次；有运行时错误的组不补采"),
  knob("temperature", "采样 temperature", "rollout 的采样温度。组内需要 reward 差异，建议 ≥ 0.7；训练时 logprob 也按这个温度计算"),
  knob("max_steps", "每条 rollout 最大步数", "到步数还没完成记为失败。AndroidWorld 的操作题常见 10–40 步，50 给模型留出试错的余地"),
  knob("learning_rate", "学习率", "全参数默认 1e-6：1e-7 时 BF16 几乎舍掉全部更新（12 轮后与基础模型逐关结果相同），1e-5 曾破坏输出格式"),
  knob("epochs", "epochs", "每轮样本训练几遍。在线算法建议 1：多遍会偏离采样时的策略，clip 比例上升"),
  knob("gradient_accumulation", "梯度累积", "每多少个样本做一次 optimizer 更新（有效 batch = micro-batch × 梯度累积）。默认 16：一轮约 300–500 行，约 20–30 次更新；设成 1 相当于每个样本更新一次"),
  knob("max_grad_norm", "梯度范数裁剪阈值", "每次 optimizer 更新前裁剪梯度 L2 范数，留空不裁剪；图里仍显示裁剪前的值。SFT 可先用 1.0；在线 RL 参考常规梯度的约 3 倍，只削尖峰"),
  knob("clip_epsilon", "clip ε", "PPO-clip 范围：新旧策略概率比超出 1 ± ε 的 token 不再贡献梯度"),

  knob("batch_size", "micro-batch", "一次前向放几个样本。在线算法建议 1：H800 上 batch 4 只快 10%，峰值显存已到 78.7 GB（80 GB 卡），长样本会爆显存。SFT 在 H800 常用 4"),
  knob("cache_preprocessed", "缓存预处理输入", "把截图预处理结果放在 CPU 内存里复用。在线算法的 old_logprob 和训练共用一份，预处理时间减半；SFT 多个 epoch 也只做一遍"),
  knob("gradient_checkpointing", "梯度检查点", "开启后反向时重算前向，省显存但更慢。H800 上关闭训练快约 21%，在线算法 batch 1 显存 20 → 30 GB，远低于 80 GB；大模型显存不够时再开"),
  knob("checkpoint_every", "checkpoint 保存间隔", "在线算法每 N 轮、SFT 每 N 个 epoch 保留一个 checkpoint，其余训练结束后删除；最后一轮总是正式模型。留空只保留正式模型"),
  knob("resume_every_updates", "续训状态保存间隔", "仅 SFT：每 N 次 optimizer update 额外存一份可续训状态（只保留最新一份），pod 被抢占时最多重跑 N 次 update；留空只在每个 epoch 末保存，被抢占最多重跑当前 epoch"),
  knob("eval_trials", "训练后每任务评测次数", "训练成功后在 H800 上评测正式模型，题目集和步数见上，0 表示不评测。自动评测用 temperature 0，同一题重复结果基本相同，所以默认 1"),
  knob("seed", "随机 seed", "决定抽题顺序和采样 seed；同一个 seed 重跑，每轮抽到的题相同"),
  components,
  h("div", { class: "wide row" }, submit, message));
  const syncAlgorithm = () => {
    const visible = new Set(ALGORITHM_KNOBS[inputs.algorithm.value]);
    if (inputs.finetuning_method.value !== "lora") visible.delete("train_merger_mlp");

    // Disabled controls skip validation, so a hidden knob can never block submit.
    for (const [key, label] of Object.entries(knobLabels)) label.hidden = inputs[key].disabled = !visible.has(key);
    components.hidden = inputs.algorithm.value === "sft";
    for (const [key, hint] of Object.entries(presetHints)) {
      const preset = PRESET_LABELS[key]?.[inputs.algorithm.value];
      hint.textContent = preset ? `当前算法默认：${preset}` : "";
    }
    onlineSets.disabled = inputs.algorithm.value === "sft";
    if (inputs.data.selectedOptions[0]?.parentElement.disabled) inputs.data.value = "";
  };
  inputs.algorithm.addEventListener("change", syncAlgorithm);
  inputs.finetuning_method.addEventListener("change", syncAlgorithm);
  inputs.data.addEventListener("change", syncAlgorithm);
  // Default the evaluation set to the pool's counterpart (android_world-train -> android_world-eval).
  inputs.data.addEventListener("change", () => {
    const name = inputs.data.value.startsWith("set:") ? inputs.data.value.slice(4) : null;
    const evalName = name?.replace(/-train$/, "-eval");
    if ([...inputs.eval_set.options].some((option) => option.value === evalName)) inputs.eval_set.value = evalName;
  });
  syncAlgorithm();
  const details = h("details", { class: "card" }, h("summary", {}, "新建训练实验"), h("div", { style: "margin-top:12px" }, form));
  details.load = (run) => {
    // Runs created before task sets stored a single task in config.tasks, used for training and evaluation.
    const legacy = (run.config.tasks || []).length === 1 ? run.config.tasks[0].app_image : null;
    const trainSet = run.config.train_set ?? legacy;
    const wanted = { algorithm: run.algorithm, base_model: run.base_model,
      data: run.dataset_version ? `ds:${run.dataset_version}` : trainSet && `set:${trainSet}`,
      runtime_backend: run.runtime_backend, ...run.config, eval_set: run.config.eval_set ?? legacy,
      eval_step_budget: run.config.eval_step_budget ?? "fixed" };  // runs before 12-16 evaluated at fixed steps
    const missing = [];
    for (const [key, value] of Object.entries(wanted)) {
      if (!inputs[key] || key === "model_name" || value === undefined) continue;
      // Blank is meaningful only where the input says so (placeholder); elsewhere keep the default.
      if (value === null) { if (inputs[key].placeholder) inputs[key].value = ""; continue; }
      const input = inputs[key];
      input.value = typeof value === "boolean" ? String(value) : value;
      if (input.type === "number" ? Number(input.value) !== Number(value) : input.value !== String(value)) {
        missing.push(`${key}=${value}`);
      }
    }
    // A reused name would collide with the earlier run's registered version.
    inputs.model_name.value = "";
    syncAlgorithm();
    message.replaceChildren(h("p", { class: missing.length ? "error-text" : "muted" }, missing.length
      ? `已载入 ${fmt.short(run.run_id)} 的配置，以下项当前不可用，请重新选择：${missing.join("，")}`
      : `已载入 ${fmt.short(run.run_id)} 的配置，模型产物名称已清空`));
    details.open = true;
    details.scrollIntoView({ behavior: "smooth" });
  };
  return details;
}

async function runDetailPage(runId) {
  const root = h("div");
  const open = new Set(); // Collapsed by default; the 4 s re-render keeps whatever the user expanded.
  view.replaceChildren(h("div", { class: "row" }, h("a", { href: "#/runs" }, "← 训练实验")), root);
  await poll(async () => {
    const [run, metrics, rollouts] = await Promise.all([
      api(`/api/v1/training/runs/${runId}`),
      api(`/api/v1/training/runs/${runId}/metrics?max_points=500`),
      api(`/api/v1/training/runs/${runId}/rollouts?actions_only=true`),
    ]);
    const evals = await Promise.all(run.evaluations.map((id) => api(`/api/v1/evaluations/${id}`)));
    const active = ["QUEUED", "RUNNING"].includes(run.status);
    const series = metrics.series;
    // train/clipped is 0/1 per sample (one step each); show the fraction per optimizer update. The server
    // may already have averaged runs of samples (max_points), so chunk by the samples left per update.
    const clipped = series["train/clipped"];
    if (clipped) {
      const perUpdate = (run.config.gradient_accumulation || 1) * (run.config.batch_size || 1);
      const perPoint = (clipped[clipped.length - 1][0] - clipped[0][0] + 1) / clipped.length;
      series["train/clipped"] = chunkMean(clipped, Math.max(1, Math.round(perUpdate / perPoint)));
    }
    const names = Object.keys(METRIC_LABELS).filter((name) => series[name]);
    const extra = Object.keys(series).filter((name) => !METRIC_LABELS[name]);
    root.replaceChildren(
      h("div", { class: "row" }, h("h2", {}, `${algorithmLabel(run.algorithm)} 实验 ${fmt.short(run.run_id)}`), badge(run.status), h("div", { class: "spacer" }),
        runActions(run, "#/runs")),
      h("div", { class: "card" }, h("dl", { class: "kv" },
        h("dt", {}, "基础模型"), h("dd", {}, run.base_model),
        h("dt", {}, "Runtime"), h("dd", {}, run.runtime_backend || "unknown"),
        h("dt", {}, "数据"), h("dd", {}, runData(run) || "–"),
        h("dt", {}, "评测题目"), h("dd", {}, evalTaskList(run.config, open)),
        h("dt", {}, "配置"), h("dd", {}, h("div", { class: "row" },
          h("span", { class: "mono" }, JSON.stringify({ ...run.config, tasks: undefined, eval_tasks: undefined })),
          h("button", { onclick: () => { pendingRecipe = run; location.hash = "#/runs"; } }, "复用配置"))),
        h("dt", {}, "创建 / 更新"), h("dd", {}, `${fmt.time(run.created_at)} / ${fmt.time(run.updated_at)}`),
        h("dt", {}, "产出模型"), h("dd", {}, run.metrics.model_version || "–"),
        h("dt", {}, "checkpoint"), h("dd", { class: "mono" }, run.checkpoint_uri || "–"),
        run.metrics.error ? [h("dt", {}, "错误"), h("dd", { class: "error-text" }, run.metrics.error)] : null)),
      h("h3", {}, "指标监控"),
      names.length + extra.length
        ? (() => {
          const chart = (name) => { const [title, xLabel, format] = METRIC_LABELS[name] || [name]; return lineChart(title, series[name], { xLabel, format }); };
          // update/* metrics duplicate per-sample values on a different x axis and confuse the panel; hide them.
          const visible = (n) => !n.startsWith("update/");
          const sampleNames = names.filter(visible);
          return h("div", {},
            sampleNames.length || extra.length ? h("div", { class: "charts" },
              sampleNames.map(chart), extra.filter(visible).map((name) => lineChart(name, series[name]))) : null);
        })()
        : h("div", { class: "card muted" }, active ? "等待训练 agent 上报指标…" : "该实验没有逐步指标"),
      h("h3", {}, "Rollout 轨迹"),
      rolloutBrowser(rollouts, open),
      h("h3", {}, "实验结果评测"),
      evals.length ? evals.map((ev) => h("div", { class: "card" }, h("a", { href: `#/evaluations/${ev.eval_id}` }, `评测 ${fmt.short(ev.eval_id)}`), " ", badge(ev.status), evalSummary(ev))) : h("div", { class: "card muted" }, "训练成功后会自动评测基础模型与产出模型"),
      h("h3", {}, "训练日志"),
      h("div", { class: "card" }, h("pre", { class: "log" }, run.log_tail || "（暂无日志）")),
    );
    if (!active && !rollouts.some((r) => ["queued", "running"].includes(r.outcome)) && !evals.some((e) => e.status === "RUNNING")) clearInterval(pollTimer);
  }, 4000);
}

// A <details> whose open state lives in `open` under `key`, so a re-render does not collapse it.
const keptDetails = (open, key, attrs, ...children) => h("details", { ...attrs, open: open.has(key),
  ontoggle: (e) => { e.target.open ? open.add(key) : open.delete(key); } }, ...children);

function evalTaskList(config, open) {
  const tasks = (config.eval_tasks?.length ? config.eval_tasks : config.tasks || []).map((t) => t.app_image);
  if (!tasks.length) return config.eval_set || "–";
  return keptDetails(open, "eval-tasks", {}, h("summary", {}, `${config.eval_set ? `${config.eval_set} · ` : ""}${tasks.length} 题`),
    h("div", { class: "mono" }, tasks.join(", ")));
}

function rolloutBrowser(rollouts, open) {
  if (!rollouts.length) return h("div", { class: "card muted" }, "没有在线 rollout（离线数据集训练或尚未开始）");
  const rounds = new Map();
  for (const r of rollouts) {
    if (!rounds.has(r.round)) rounds.set(r.round, new Map());
    const groups = rounds.get(r.round);
    if (!groups.has(r.group_id)) groups.set(r.group_id, []);
    groups.get(r.group_id).push(r);
  }
  return h("div", {}, [...rounds].map(([round, groups]) => keptDetails(open, `round-${round}`, { class: "card" },
    h("summary", {}, `第 ${round} 轮 · ${[...groups.values()].flat().length} 条 rollout · 成功 ${[...groups.values()].flat().filter((r) => r.outcome === "success").length}`),
    [...groups].map(([groupId, members]) => {
      const rewards = members.map((m) => m.reward_total);
      return h("div", { style: "margin-top:10px" },
        h("div", { class: "secondary" }, `${groupId} · ${members[0].task_type}/${members[0].app_image} · policy ${members[0].policy_version}`,
          new Set(rewards).size <= 1 && members.every((m) => !["queued", "running"].includes(m.outcome)) ? h("span", { class: "hint" }, "（组内 reward 相同，不产生梯度）") : null),
        table([
          { label: "seed", num: true, key: "seed" },
          { label: "结果", render: (r) => badge(r.outcome) },
          { label: "reward", num: true, render: (r) => fmt.num(r.reward_total) },
          { label: "步数", num: true, key: "steps" },
          { label: "尝试", num: true, render: (r) => (r.attempts > 1 ? h("span", { title: "运行错误后用同一 seed 重跑" }, `${r.attempts} 次`) : "1") },
          { label: "动作序列", render: (r) => (r.step_records || []).map((s) => describeAction(s.action)).join(" → ") || r.error || "–" },
        ], members, (r) => { location.hash = `#/episodes/${r.episode_id}`; }));
    }))));
}

// ---------------------------------------------------------------- data

// Download through navigation (the response is an attachment); stop the click from opening the row.
const downloadButton = (url) => h("button", { onclick: (event) => { event.stopPropagation(); location.href = url; } }, "下载");

// Table whose last row holds a button, e.g. the upload entry.
function tableWithFooter(columns, rows, onClick, footer) {
  const node = table(columns, rows, onClick);
  node.tBodies[0].append(h("tr", {}, h("td", { colSpan: columns.length }, footer)));
  return node;
}

// Native <dialog> form: POSTs its named fields as multipart to `url`, then re-renders the page.
function uploadDialog(title, url, fields) {
  const message = h("p", { class: "muted", style: "white-space:pre-wrap;max-height:240px;overflow:auto" });
  const submit = h("button", { class: "primary", type: "submit" }, "上传");
  const dialog = h("dialog", { class: "card upload-dialog" });
  const form = h("form", {}, h("h3", {}, title),
    fields.map(([label, input]) => h("label", {}, label, input)), message,
    h("div", { class: "row" }, h("div", { class: "spacer" }),
      h("button", { type: "button", onclick: () => dialog.close() }, "取消"), submit));
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    submit.disabled = true;
    message.textContent = "上传中…";
    try {
      const response = await fetch(url, { method: "POST", body: new FormData(form), credentials: "same-origin" });
      const body = await response.json().catch(() => null);
      if (!response.ok) throw new Error(typeof body?.detail === "string" ? body.detail : JSON.stringify(body?.detail ?? response.statusText));
      dialog.close();
      route();
    } catch (error) {
      message.textContent = `失败：${error.message}`;
      submit.disabled = false;
    }
  });
  dialog.append(form);
  dialog.addEventListener("close", () => dialog.remove());
  document.body.append(dialog);
  dialog.showModal();
}

async function dataPage() {
  const [catalog, policy] = await Promise.all([api("/api/v1/catalog"), api("/api/v1/teacher-data-policy")]);
  const viewer = h("div");
  const enc = encodeURIComponent;
  const namePattern = "[A-Za-z0-9][A-Za-z0-9._\\-]*";
  const uploadDataset = () => uploadDialog("上传数据集", "/api/v1/datasets/upload", [
    ["文件（下载得到的 zip，含 rows.jsonl 与 images/；或图片路径已在本机的 jsonl）",
      h("input", { type: "file", name: "file", accept: ".zip,.jsonl,.ndjson", required: true })],
    ["版本号", h("input", { name: "dataset_version", required: true, pattern: namePattern, placeholder: "字母数字开头，可含 . _ -" })],
    ["schema", h("input", { name: "schema_version", required: true, value: catalog.datasets.at(-1)?.schema_version || "android-sft-v1" })],
  ]);
  const uploadTaskSet = () => uploadDialog("上传题目集", "/api/v1/task-sets/upload", [
    ["文件（下载得到的 JSON，或题目数组 [{task_type, app_image}]）", h("input", { type: "file", name: "file", accept: ".json", required: true })],
    ["", h("p", { class: "muted" }, "仿照已下载的题目改写即可。Android World 的 app_image 是 android_world:<任务名>:<seed>：",
      "任务名保持不变，换一个 seed 就是同类型、参数不同的新题（文件名、金额、日期等随 seed 变化）。",
      "训练用 seed 0–999，评测用 1000000–1000999，超出所选用途的范围会被拒绝，以免评测题混进训练。")],
    ["名称", h("input", { name: "name", required: true, pattern: namePattern })],
    ["说明", h("input", { name: "label", required: true })],
    ["用途", h("select", { name: "purpose" }, h("option", { value: "train" }, "训练"), h("option", { value: "eval" }, "评测"))],
  ]);
  view.replaceChildren(
    pageHeading("DATA REGISTRY / 02", "数据管理"),
    h("h3", {}, "教师数据策略"),
    policyCard(policy),
    h("h3", {}, "离线轨迹数据集"),
    h("div", { class: "card" }, tableWithFooter([
      { label: "版本", render: (d) => h("span", { class: "mono" }, d.dataset_version) },
      { label: "schema", key: "schema_version" },
      { label: "样本数", num: true, render: (d) => fmt.num(d.sample_count, 0) },
      { label: "来源", render: (d) => h("span", { class: "mono" }, d.source) },
      { label: "注册时间", render: (d) => fmt.time(d.created_at) },
      { label: "操作", render: (d) => h("div", { class: "row" },
        downloadButton(`/api/v1/datasets/${enc(d.dataset_version)}/download`),
        actionButton("删除", `删除数据集 ${d.dataset_version}？\n被训练实验引用时会拒绝；通过上传创建的数据集会连同文件一起删除。`,
          () => api(`/api/v1/datasets/${enc(d.dataset_version)}`, { method: "DELETE" }))) },
    ], catalog.datasets, (d) => datasetViewer(viewer, d.dataset_version), h("button", { onclick: uploadDataset }, "上传"))),
    viewer,
    h("h3", {}, "题目集"),
    h("div", { class: "card" },
      h("p", { class: "muted" }, "训练题目集只能用于训练，评测题目集只能用于评测（含训练后的自动评测）；题数不设上限。内置题目集定义在代码中，只有上传的可以删除。"),
      tableWithFooter([
        { label: "名称", render: (s) => h("span", { class: "mono" }, s.name) },
        { label: "说明", key: "label" },
        { label: "用途", render: (s) => (s.purpose === "train" ? "训练" : "评测") },
        { label: "题目", render: (s) => taskSetDetails(s) },
        { label: "操作", render: (s) => h("div", { class: "row" },
          downloadButton(`/api/v1/task-sets/${enc(s.name)}/download`),
          s.custom
            ? actionButton("删除", `删除题目集 ${s.name}？已创建的实验不受影响。`,
              () => api(`/api/v1/task-sets/${enc(s.name)}`, { method: "DELETE" }))
            : h("button", { disabled: true, title: "内置题目集定义在代码中，不能删除" }, "删除")) },
      ], catalog.task_sets, null, h("button", { onclick: uploadTaskSet }, "上传"))),
  );
}

// How teacher trajectories are produced and checked; thresholds come from the same file the audit script reads.
function policyCard(policy) {
  return h("div", { class: "card" },
    h("p", {}, h("span", { class: "mono" }, policy.version), ` · ${policy.updated} · ${policy.summary}`),
    policy.stages.map((stage) => h("details", {},
      h("summary", {}, `${stage.title}`, h("span", { class: "muted" }, ` — ${stage.owner}`)),
      h("ul", {}, stage.rules.map((rule) => h("li", {}, rule))),
      stage.thresholds ? h("dl", { class: "kv" }, Object.entries(stage.thresholds).map(([key, value]) =>
        [h("dt", {}, key), h("dd", { class: "mono" }, String(value))])) : null)));
}

// The build's quality-control report: base, every added episode with its source and gate verdicts, and what was dropped.
async function qcReport(version) {
  let qc;
  try { qc = await api(`/api/v1/datasets/${encodeURIComponent(version)}/qc`); } catch (error) {
    return h("p", { class: "muted" }, error.message.includes("no qc report") ? "该数据集早于教师数据策略，没有质检报告。" : `读取质检报告失败：${error.message}`);
  }
  const count = (rows, key) => Object.entries(rows.reduce((acc, row) => ({ ...acc, [row[key]]: (acc[row[key]] || 0) + 1 }), {}))
    .map(([k, n]) => `${k} ${n}`).join(" · ");
  if (!Array.isArray(qc.dropped)) qc.dropped = Object.entries(qc.dropped || {}).map(([episode_id, reason]) => ({ episode_id, reason }));
  const gate3 = qc.gate3 ? JSON.stringify(qc.gate3) : "待同场成对评测";
  return h("div", { class: "card" },
    h("dl", { class: "kv" },
      h("dt", {}, "策略"), h("dd", { class: "mono" }, qc.policy_version),
      h("dt", {}, "底座"), h("dd", {}, h("span", { class: "mono" }, qc.base.dataset_version), qc.replay_rows != null ? ` 回放 ${qc.replay_rows} 行` : ` 原样 ${fmt.num(qc.base.rows, 0)} 行`),
      h("dt", {}, "新增"), h("dd", {}, `${qc.episodes ?? qc.added.length} 条 episode，${fmt.num(qc.rows - (qc.replay_rows ?? qc.base.rows), 0)} 行；合计 ${fmt.num(qc.rows, 0)} 行`),
      qc.replay_pool ? [h("dt", {}, "晋级历史池"), h("dd", {}, `${qc.replay_pool.lineage.join(" ← ")}：${qc.replay_pool.eligible} 条合格，抽取 ${Object.keys(qc.replay_pool.selected).length} 条，覆盖 ${qc.replay_pool.tasks} 题`),
        h("dt", {}, "待补录老题"), h("dd", {}, qc.replay_pool.missing_tasks.join("、") || "无"),
        h("dt", {}, "历史未收录"), h("dd", {}, Object.entries(qc.replay_pool.excluded).map(([k, v]) => `${k}: ${v}`).join("；") || "无")] : null,
      h("dt", {}, "来源"), h("dd", {}, count(qc.added.map((a) => ({ k: `${a.round}/${a.teacher || a.source}` })), "k")),
      h("dt", {}, "第一关"), h("dd", {}, count(qc.added, "gate1")),
      h("dt", {}, "第二关"), h("dd", {}, count(qc.added, "gate2")),
      h("dt", {}, "未收录"), h("dd", {}, count(qc.dropped, "reason") || "无"),
      h("dt", {}, "第三关"), h("dd", {}, gate3)),
    h("details", {}, h("summary", {}, `新增 episode（${qc.added.length}）`), table([
      { label: "episode", render: (a) => h("span", { class: "mono" }, a.episode_id) },
      { label: "来源", render: (a) => `${a.round} / ${a.teacher || a.source}${a.lane ? ` / ${a.lane}` : ""}` },
      { label: "行数", num: true, key: "rows" },
      { label: "第一关", key: "gate1" },
      { label: "第二关", key: "gate2" },
      { label: "人工 / 重审", render: (a) => `${a.human || "—"} / ${a.post_audit?.verdict || "—"}` },
      { label: "改写 thought", num: true, key: "thought_rewrites" },
    ], qc.added)),
    h("details", {}, h("summary", {}, `未收录（${qc.dropped.length}）`), table([
      { label: "episode", render: (d) => h("span", { class: "mono" }, d.episode_id) },
      { label: "原因", key: "reason" },
      { label: "第一关", render: (d) => d.gate1 || "—" },
      { label: "第二关", render: (d) => d.gate2 || "—" },
      { label: "问题", render: (d) => (d.issues || []).join("；") },
    ], qc.dropped)));
}

// Every field of each sample; the image loads through the control plane, so it works for GPU-host paths.
async function datasetViewer(root, version, offset = 0, limit = 20) {
  root.replaceChildren(h("p", { class: "muted" }, "加载中…"));
  let page;
  try { page = await api(`/api/v1/datasets/${encodeURIComponent(version)}/rows?offset=${offset}&limit=${limit}`); } catch (error) {
    root.replaceChildren(h("div", { class: "card error-text" }, `读取数据集失败：${error.message}`)); return;
  }
  const last = Math.min(offset + limit, page.total);
  const pager = h("div", { class: "row" },
    h("strong", { class: "mono" }, version), h("span", { class: "muted" }, `第 ${page.total ? offset + 1 : 0}–${last} 条 / 共 ${page.total} 条`),
    h("button", { disabled: offset === 0, onclick: () => datasetViewer(root, version, Math.max(0, offset - limit), limit) }, "上一页"),
    h("button", { disabled: last >= page.total, onclick: () => datasetViewer(root, version, offset + limit, limit) }, "下一页"),
    h("button", { onclick: () => root.replaceChildren() }, "收起"));
  const base = `/api/v1/datasets/${encodeURIComponent(version)}/rows`;
  const report = offset === 0 ? [h("h3", {}, "质检报告"), await qcReport(version)] : [];
  root.replaceChildren(...report, h("h3", {}, "数据集内容"), pager, h("div", { class: "samples" }, page.rows.map((row) => {
    const { index, image, conversations, ...rest } = row;
    return h("div", { class: "card step" },
      h("div", { class: "shot" }, image ? h("img", { src: `${base}/${index}/image`, alt: `样本 ${index} 截图`, loading: "lazy", title: image }) : h("div", { class: "thumb" })),
      h("dl", { class: "kv" },
        h("dt", {}, "#"), h("dd", {}, String(index)),
        (conversations || []).map((c) => [h("dt", {}, c.role), h("dd", { class: "mono" }, typeof c.content === "string" ? c.content : JSON.stringify(c.content))]),
        Object.entries(rest).map(([key, value]) => [h("dt", {}, key), h("dd", { class: "mono" },
          typeof value === "object" && value !== null ? JSON.stringify(value) : String(value))]),
        image ? [h("dt", {}, "image"), h("dd", { class: "mono" }, image)] : null));
  })));
  root.scrollIntoView({ behavior: "smooth", block: "start" });
}

// Fetch task details when the set is first opened.
function taskSetDetails(set) {
  const body = h("div", { class: "muted" }, "加载中…");
  let loaded = false;
  return h("details", { ontoggle: async (event) => {
    if (!event.target.open || loaded) return;
    loaded = true;
    try {
      const full = await api(`/api/v1/task-sets/${encodeURIComponent(set.name)}`);
      body.replaceChildren(h("div", { class: "checks" }, full.tasks.map((t, i) => h("div", { class: "card" },
        h("div", { class: "mono" }, t.app_image),
        // The goal without the shared action-format suffix that format_instruction appends.
        t.instruction ? h("div", { style: "white-space:pre-wrap" }, t.instruction.split("\nTap/swipe coordinates")[0]) : null,
        // The task's own images (osworld setup downloads), proxied by the control plane.
        (t.images || []).map((url, j) => h("a", { href: `/api/v1/task-sets/${encodeURIComponent(set.name)}/tasks/${i}/images/${j}`, target: "_blank", title: url },
          h("img", { src: `/api/v1/task-sets/${encodeURIComponent(set.name)}/tasks/${i}/images/${j}`, alt: `题目图片 ${j + 1}：${url.split("/").pop()}`, loading: "lazy",
            style: "display:block; max-width:100%; max-height:240px; margin-top:6px; border:1px solid var(--border); border-radius:5px" })))))));
      body.className = "";
    } catch (error) { body.replaceChildren(`读取失败：${error.message}`); loaded = false; }
  } }, h("summary", {}, `${set.tasks.length} 题`), body);
}

// ---------------------------------------------------------------- evaluations

async function evaluationsPage() {
  const catalog = await api("/api/v1/catalog");
  const list = h("div", { class: "card" });
  view.replaceChildren(pageHeading("EVALUATION DECK / 04", "模型评测"), evalForm(catalog), h("h3", {}, "评测记录"), list);
  await poll(async () => {
    const rows = await api("/api/v1/evaluations");
    list.replaceChildren(table([
      { label: "评测", render: (e) => h("div", {},
        h("a", { href: `#/evaluations/${e.eval_id}` }, e.name || fmt.short(e.eval_id)),
        h("div", { class: "muted mono" }, fmt.short(e.eval_id))) },
      { label: "Runtime", render: (e) => e.runtime_backend || "unknown" },
      { label: "推理", render: (e) => inferenceLabel(e) },
      { label: "模型", render: (e) => truncated(e.model_versions.join(", ")) },
      { label: "任务", render: (e) => taskSummary(e.task_set, catalog.task_sets) },
      { label: "状态", render: (e) => badge(e.status) },
      { label: "成功 / trial", num: true, render: (e) => `${e.successes} / ${e.trials}` },
      { label: "来源", render: (e) => (e.run_id ? h("a", { href: `#/runs/${e.run_id}` }, "训练后自动评测") : "手动") },
      { label: "创建时间", render: (e) => fmt.time(e.created_at) },
      { label: "", render: (e) => evalActions(e) },
    ], rows, (e) => { location.hash = `#/evaluations/${e.eval_id}`; }));
  }, 5000);
}

function evalForm(catalog) {
  const message = h("div");
  const runtimeBackends = catalog.runtime_backends || [catalog.runtime_backend || "firecracker"];
  const defaultBackend = catalog.runtime_backend || runtimeBackends[0];
  const models = fullWeightModels(catalog.model_versions);
  const name = h("input", { type: "text", maxlength: 100, placeholder: "例如 android-world-baseline" });
  const runtimeBackend = h("select", {}, runtimeBackends.map((backend) => h(
    "option", { value: backend, selected: backend === defaultBackend }, runtimeLabel(backend))));
  const formal = models.filter((m) => m.kind !== "checkpoint");
  const modelBoxes = models.map((m) => h("input", { type: "checkbox", value: m.version, checked: m === formal[formal.length - 1] }));
  const boxes = (rows) => h("div", { class: "checks" }, rows.map((m) => h("label", {}, modelBoxes[models.indexOf(m)], modelLabel(m))));
  const checkpoints = models.filter((m) => m.kind === "checkpoint");
  const evalSets = catalog.task_sets.filter((s) => s.purpose === "eval");
  const preferredSet = (backend) => backend === "docker_emulator"
    ? "android_world-docker-emulator-eval" : backend === "osworld" ? "osworld-eval" : "android_world-eval";
  const taskSelect = h("select", {}, evalSets.map((s) => h(
    "option", { value: s.name, selected: s.name === preferredSet(defaultBackend) }, taskSetLabel(s))));
  const selectedTasks = () => evalSets.find((s) => s.name === taskSelect.value).tasks;
  const instruction = h("textarea", {});
  const updateInstruction = () => {
    const type = selectedTasks()[0]?.task_type;
    instruction.disabled = type === "android_world";
    instruction.placeholder = instruction.disabled ? "每题按自己的任务和 seed 生成指令" : "";
    instruction.value = instruction.disabled ? "" : catalog.tasks.find((t) => t.task_type === type)?.instruction || "";
  };
  updateInstruction();
  taskSelect.addEventListener("change", updateInstruction);
  runtimeBackend.addEventListener("change", () => {
    const target = preferredSet(runtimeBackend.value);
    // An empty osworld set is not offered; leave the current selection rather than pick an invalid one.
    if (evalSets.some((s) => s.name === target)) taskSelect.value = target;
    else if (taskSelect.value === "android_world-docker-emulator-eval") taskSelect.value = "android_world-eval";
    updateInstruction();
  });
  const trials = h("input", { type: "number", min: 1, max: 50, value: 1 });
  const maxSteps = h("input", { type: "number", min: 1, max: 80, value: 50 });
  // AndroidWorld only: "official" gives each task upstream's budget (10 x complexity, 10-120 steps).
  const stepBudget = h("select", {},
    h("option", { value: "official", selected: true }, "官方步数（每题 10 × complexity）"),
    h("option", { value: "fixed" }, "固定步数"));
  // One control: the step count is only asked for under 固定步数. Under 官方步数 max_steps still goes out
  // (50) for non-AndroidWorld tasks, which have no official budget.
  const syncSteps = () => {
    maxSteps.hidden = stepBudget.value === "official";
    if (maxSteps.hidden) maxSteps.value = 50;
  };
  stepBudget.addEventListener("change", syncSteps);
  taskSelect.addEventListener("change", syncSteps);
  const temperature = h("input", { type: "number", min: 0, max: 2, step: 0.1, value: 0 });
  const seed = h("input", { type: "number", value: 0 });
  const submit = h("button", { class: "primary", type: "submit", disabled: !models.length }, "开始评测");
  const form = h("form", { class: "form", onsubmit: async (event) => {
    event.preventDefault();
    const versions = modelBoxes.filter((b) => b.checked).map((b) => b.value);
    if (!versions.length) { message.replaceChildren(h("p", { class: "error-text" }, "至少选择一个模型")); return; }
    const body = {
      model_versions: versions,
      tasks: selectedTasks().map((t) => ({ task_type: t.task_type, app_image: t.app_image, instruction: instruction.value.trim() || null })),
      trials_per_task: Number(trials.value), max_steps: Number(maxSteps.value), step_budget: stepBudget.value,
      temperature: Number(temperature.value), seed: Number(seed.value),
      name: name.value.trim() || null,
      runtime_backend: runtimeBackend.value,
    };
    submit.disabled = true;
    try {
      const created = await api("/api/v1/evaluations", { method: "POST", body: JSON.stringify(body), headers: { "Idempotency-Key": idempotencyKey() } });
      location.hash = `#/evaluations/${created.eval_id}`;
    } catch (error) {
      message.replaceChildren(h("p", { class: "error-text" }, `创建失败：${error.message}`));
    } finally { submit.disabled = false; }
  } },
  h("div", { class: "wide" }, h("div", { class: "secondary" }, "完整权重模型 / checkpoint（最多 6 个；多选即对比评测，所有模型用相同的题目和 seed）"),
    models.length ? boxes(formal) : h("p", { class: "muted" }, "暂无可用的完整权重，请先注册模型或在资源页合并 LoRA。"),
    checkpoints.length ? h("details", {}, h("summary", { class: "secondary" }, `Checkpoint（${checkpoints.length} 个）`), boxes(checkpoints)) : null),
  field("评测名称", name, "可选，不填时自动生成"),
  field("Runtime", runtimeBackend, "Firecracker：Android microVM；Docker：Redroid；Docker Emulator：官方 Emulator，Camera/SMS 9 题，每实例串行，可多实例扩展。不同 runtime 的截图和成功率不能直接比"),
  field("题目集", taskSelect, "只能选评测题目集，每题都会跑。选择 Docker Emulator 时自动切到 Camera/SMS 9 题；切回 Firecracker 时恢复原 97 题"),
  field("每题 trial 次数", trials, "temperature 0 时同一题重复结果基本相同，默认 1；要更多样本就换更大的题目集。temperature > 0 时才值得重复，对比成功率建议每模型总 trial ≥ 20"),
  field("步数上限", h("div", { style: "display:flex; gap:8px; align-items:center" }, stepBudget, maxSteps),
    "官方步数：AndroidWorld 每题按上游 10 × complexity（10–120 步，与官方榜单同口径）；固定步数：每题用同一个上限，填 50 与 12-16 之前的评测一致。两种口径的成功率不能直接比"),
  field("temperature", temperature, "0 为贪心解码，结果可复现，模型之间可以直接比较；> 0 时按采样评估，需要多次 trial"),
  field("起始 seed", seed, "第 n 次 trial（从 0 数）用 起始 seed + n；temperature 0 时不影响结果"),
  h("label", { class: "wide" }, "指令（可修改，默认是该任务类型的标准指令；改了之后和其他评测的结果不能直接比）", instruction),
  h("div", { class: "wide row" }, submit, message));
  syncSteps();
  return h("details", { class: "card" }, h("summary", {}, "新建模型评测"), h("div", { style: "margin-top:12px" }, form));
}

function inferenceLabel(ev) {
  if (ev.accelerator !== "h800") return ev.accelerator;  // Evaluations from before H800-only serving.
  if (ev.model_ready) return "H800（模型已就绪）";
  if (ev.status !== "RUNNING") return "H800";
  // One pod per model: each model's trials start once its own pod is ready.
  const ready = (ev.ready_models || []).length;
  return ready ? `H800（${ready} / ${ev.model_versions.length} 个模型就绪）` : "H800（部署中）";
}

// `open` (detail page only): which models and tasks are expanded, kept across polls; `rerender` redraws.
function evalSummary(ev, open, rerender) {
  const rows = ev.summary;
  const smallSample = rows.some((r) => r.scored < 20);
  const toggle = open && ((r) => {
    open.models.has(r.model_version) ? open.models.delete(r.model_version) : open.models.add(r.model_version);
    rerender();
  });
  const expand = open && ((r) => open.models.has(r.model_version) ? modelTrials(ev, r, open) : null);
  return h("div", {},
    table([
      { label: "模型", render: (r) => open ? `${open.models.has(r.model_version) ? "▾" : "▸"} ${r.model_version}` : r.model_version },
      { label: "成功率", num: true, render: (r) => `${fmt.pct(r.success_rate)}（${r.successes}/${r.scored}）` },
      ...(ev.trials_per_task > 1 ? [{ label: `pass@${ev.trials_per_task}`, num: true, render: (r) => `${fmt.pct(r.pass_at_k)}（${r.tasks_passed}/${r.tasks_scored}）` }] : []),
      { label: "平均 reward", num: true, render: (r) => fmt.num(r.mean_reward) },
      { label: "平均步数", num: true, render: (r) => fmt.num(r.mean_steps, 1) },
      { label: "动作格式合法率", num: true, render: (r) => fmt.pct(r.format_rate) },
      { label: "非法输出", num: true, key: "invalid_outputs" },
      { label: "推理 p50 / p95", num: true, render: (r) => `${fmt.ms(r.latency_p50_ms)} / ${fmt.ms(r.latency_p95_ms)}` },
      { label: "进度", num: true, render: (r) => `${r.finished} / ${r.trials}` },
    ], rows, toggle, expand),
    open ? h("p", { class: "hint" }, "点击模型行展开每道题，再展开题目查看每次 trial。") : null,
    smallSample ? h("p", { class: "hint" }, "提示：每个模型的有效 trial 少于 20 次，成功率差异可能只是采样波动。") : null);
}

function taskLabel(spec) {
  if (spec.app_image.startsWith("android_world:")) return spec.app_image.split(":")[1];
  if (spec.app_image.startsWith("osworld:")) return spec.app_image.slice("osworld:".length);
  return `${spec.task_type} · ${spec.app_image}`;
}

// One model's tasks, each a <details> listing its trials in seed order ("第 n 次" = n-th seed of the evaluation).
function modelTrials(ev, row, open) {
  const trials = ev.trials.filter((t) => t.policy_version === row.model_version);
  return h("div", { class: "task-trials" }, row.tasks.map((spec) => {
    const key = `${row.model_version}|${spec.task_type}|${spec.app_image}`;
    const own = trials.filter((t) => t.task_type === spec.task_type && t.app_image === spec.app_image)
      .sort((a, b) => ev.seeds.indexOf(a.seed) - ev.seeds.indexOf(b.seed));
    const passed = own.some((t) => t.outcome === "success");
    return h("details", { open: open.tasks.has(key), ontoggle: (e) => { e.target.open ? open.tasks.add(key) : open.tasks.delete(key); } },
      h("summary", {}, h("span", { class: passed ? "good-text" : "muted" }, passed ? "✓ " : "✗ "), taskLabel(spec),
        h("span", { class: "muted" }, `  ${spec.successes}/${spec.scored} 成功${spec.finished < spec.trials ? ` · 进度 ${spec.finished}/${spec.trials}` : ""}`)),
      table([
        { label: "trial", render: (t) => `第 ${ev.seeds.indexOf(t.seed) + 1} 次${t.attempts > 1 ? `（重跑 ${t.attempts - 1} 次）` : ""}` },
        { label: "seed", num: true, key: "seed" },
        { label: "结果", render: (t) => badge(t.outcome) },
        { label: "reward", num: true, render: (t) => fmt.num(t.reward_total) },
        { label: "步数", num: true, key: "steps" },
        { label: "说明", render: (t) => t.error || "–" },
      ], own, (t) => { location.hash = `#/episodes/${t.episode_id}`; }));
  }));
}

async function evaluationDetailPage(evalId) {
  const root = h("div");
  const live = h("div");
  view.replaceChildren(h("div", { class: "row" }, h("a", { href: "#/evaluations" }, "← 模型评测")), root, live);
  let liveEpisode = null;
  const taskSets = (await api("/api/v1/catalog")).task_sets;
  const open = { models: new Set(), tasks: new Set() };
  let ev;
  const render = () => root.replaceChildren(
      h("div", { class: "row" }, h("h2", {}, ev.name || `评测 ${fmt.short(ev.eval_id)}`), badge(ev.status), h("div", { class: "spacer" }),
        ev.status !== "RUNNING" && ev.summary.some((r) => r.outcomes.error)
          ? actionButton("重跑出错的 trial", "用相同 seed 重跑基础设施出错（error）的 trial？结果按最后一次计。",
            () => api(`/api/v1/evaluations/${encodeURIComponent(ev.eval_id)}/retry`, { method: "POST" }), null, "")
          : null,
        evalActions(ev, "#/evaluations")),
      h("div", { class: "card" },
        h("div", { class: "secondary" }, `Runtime ${ev.runtime_backend || "unknown"} · 推理 ${inferenceLabel(ev)} · 任务 `,
          taskSummary(ev.task_set, taskSets), ` · 每模型 ${ev.trials_per_task} 次 · ${ev.step_budget === "official" ? "官方步数（每题 10 × complexity）" : `最多 ${ev.max_steps} 步`} · temperature ${ev.temperature} · seeds ${ev.seeds.length > 4 ? `${ev.seeds.slice(0, 4).join(", ")} … 共 ${ev.seeds.length} 个` : ev.seeds.join(", ")}`),
        ev.daily_regression ? h("p", { class: "muted" }, `日常回归（第二个模型对第一个，不晋级）：${ev.daily_regression.verdict}；`
          + `可比 ${ev.daily_regression.tasks.compared} 题，涨 ${ev.daily_regression.tasks.up} / 掉 ${ev.daily_regression.tasks.down} / 持平 ${ev.daily_regression.tasks.same}`) : null,
        evalSummary(ev, open, render)),
    );
  await poll(async () => {
    const first = !ev;
    ev = await api(`/api/v1/evaluations/${evalId}`);
    if (first && ev.summary.length === 1) open.models.add(ev.summary[0].model_version);  // Nothing to choose.
    render();
    // A single trial is the "try the model" flow: watch the episode inline.
    if (ev.trials.length === 1 && liveEpisode !== ev.trials[0].episode_id) {
      liveEpisode = ev.trials[0].episode_id;
    }
    if (liveEpisode) live.replaceChildren(h("h3", {}, "执行过程"), await episodeView(liveEpisode));
    if (ev.status !== "RUNNING") clearInterval(pollTimer);
  }, 3000);
}

// ---------------------------------------------------------------- episodes

function modelOutput(raw, invalid) {
  if (invalid) return raw ? `${raw}（非法输出，未执行）` : "（非法输出，模型服务未返回原文）";
  if (!raw) return "（固定策略）";
  return raw;
}

async function episodeView(episodeId) {
  const ep = await api(`/api/v1/episodes/${episodeId}`);
  const base = `/api/v1/episodes/${encodeURIComponent(episodeId)}`;
  const finalReward = ep.result?.final_reward;
  return h("div", { "data-active": ["queued", "running"].includes(ep.outcome) ? "1" : "0" },
    h("div", { class: "card" },
      h("div", { class: "row" }, badge(ep.outcome), h("strong", {}, `${ep.task_type} · ${ep.policy_version}`),
        h("span", { class: "muted" }, `seed ${ep.seed ?? "–"} · temperature ${ep.temperature} · ${ep.steps.length} / ${ep.max_steps} 步`)),
      h("dl", { class: "kv", style: "margin-top:8px" },
        h("dt", {}, "Runtime"), h("dd", {}, `${ep.runtime_backend || "unknown"} → ${ep.actual_runtime_backend || "未执行"}`),
        h("dt", {}, "指令"), h("dd", {}, ep.instruction),
        h("dt", {}, "最终结果"), h("dd", {}, finalReward
          ? `reward ${fmt.num(finalReward.total)} · ${finalReward.success ? "任务完成" : "任务未完成"} · 前台 ${finalReward.foreground_package || "–"}${finalReward.termination_requested ? " · 模型主动结束" : ""}`
          : ep.result?.error || (ep.outcome === "success" ? "成功" : "进行中")),
        ep.sandbox_id ? [h("dt", {}, "sandbox"), h("dd", { class: "mono" }, ep.sandbox_id)] : null)),
    h("div", { class: "steps" },
      ep.steps.map((s) => h("div", { class: "card step" },
        h("div", { class: "shot" }, s.observation?.has_screenshot ? h("img", { src: `${base}/steps/${s.step_id}/screenshot`, alt: `第 ${s.step_id} 步截图`, loading: "lazy" }) : h("div", { class: "thumb" }), actionOverlay(s.action)),
        h("dl", { class: "kv" },
          h("dt", {}, "步骤"), h("dd", {}, String(s.step_id)),
          h("dt", {}, "动作"), h("dd", {}, describeAction(s.action)),
          h("dt", {}, "模型输出"), h("dd", { class: "mono" }, modelOutput(s.model_output?.raw_output, s.model_output?.invalid)),
          h("dt", {}, "延迟"), h("dd", {}, fmt.ms(s.model_output?.latency_ms)),
          s.model_output?.entropy != null ? [h("dt", {}, "采样熵"), h("dd", {}, `${fmt.num(s.model_output.entropy, 3)} nats/token`)] : null,
          h("dt", {}, "reward"), h("dd", {}, `${fmt.num(s.reward.total)}${s.reward.success ? " · 成功" : ""}${s.done ? " · 结束" : ""}`),
          h("dt", {}, "前台应用"), h("dd", {}, s.reward.foreground_package || s.observation?.foreground_package || "–")))),
      ep.has_final_screenshot ? h("div", { class: "card step" },
        h("div", { class: "shot" }, h("img", { src: `${base}/final-screenshot`, alt: "最终截图" })),
        h("dl", { class: "kv" }, h("dt", {}, "最终画面"), h("dd", {}, finalReward?.success ? "任务完成" : "任务未完成"))) : null,
      !ep.steps.length ? h("div", { class: "card muted" }, ep.outcome === "queued" ? "排队中，等待空闲 sandbox…" : ep.outcome === "running" ? "Android sandbox 启动中，首张截图稍后出现…" : "没有执行步骤") : null));
}

async function episodePage(episodeId) {
  const root = h("div");
  view.replaceChildren(h("div", { class: "row" }, h("a", { href: "javascript:history.back()" }, "← 返回")), h("h2", {}, "轨迹回放"), root);
  await poll(async () => {
    const node = await episodeView(episodeId);
    root.replaceChildren(node);
    if (node.dataset.active === "0") clearInterval(pollTimer);
  }, 3000);
}

// ---------------------------------------------------------------- device lab

const DEVICE_STATUS = { idle: ["", "空闲"], running: ["running", "模型运行中"], stopped: ["good", "已结束"], error: ["critical", "出错"] };
function deviceBadge(status) {
  const [kind, label] = DEVICE_STATUS[status] || ["", status];
  return h("span", { class: `badge ${kind}` }, label);
}
function deviceSourceBadge(source) {
  return h("span", { class: "badge" }, source === "user" ? "手动" : "模型");
}

function elide(text, max) {
  if (!text) return "–";
  return text.length <= max ? text : h("span", { title: text }, `${text.slice(0, max)}…`);
}

function deviceCreateForm(catalog) {
  const message = h("div");
  const id = h("input", { type: "text", maxlength: 64, pattern: "[A-Za-z][A-Za-z0-9_.-]*", placeholder: "留空自动生成" });
  const taskSelect = h("select", {},
    h("option", { value: "free|" }, "自由模式（无判分，可随便点）"),
    catalog.tasks.map((t) => h("option", { value: `${t.task_type}|${t.app_image}` }, t.label)),
    h("option", { value: "android_world|" }, "Android World 题目（填任务名:seed）"));
  const awTask = h("input", { type: "text", maxlength: 90, placeholder: "例如 MarkorCreateNote:0（seed 省略则为 0）" });
  const instruction = h("textarea", { placeholder: "可选；仅启动手机可留空，运行模型前必填" });
  const awRow = h("label", {}, "AW 任务:seed", awTask, h("span", { class: "hint" }, "任务名见模型评测页题目集；seed 决定题目内容，换 seed 重开即换题"));
  const instructionRow = h("label", { class: "wide" }, "指令", instruction);
  const syncFields = () => {
    const [taskType] = taskSelect.value.split("|");
    awRow.hidden = taskType !== "android_world";
    // AW goals are decided by the task itself (read back from the device), so the box has no effect there.
    instructionRow.hidden = taskType === "android_world";
    const preset = catalog.tasks.find((t) => `${t.task_type}|${t.app_image}` === taskSelect.value);
    if (preset) instruction.value = preset.instruction;
    else if (taskType === "free") instruction.value = "";
  };
  taskSelect.addEventListener("change", syncFields);
  syncFields();
  const submit = h("button", { class: "primary", type: "submit" }, "启动手机");
  const form = h("form", { class: "form", onsubmit: async (event) => {
    event.preventDefault();
    const [taskType, appImage] = taskSelect.value.split("|");
    let image = appImage;
    if (taskType === "android_world") {
      const raw = awTask.value.trim();
      if (!raw) { message.replaceChildren(h("p", { class: "error-text" }, "填 Android World 任务名，如 MarkorCreateNote:0")); return; }
      image = `android_world:${raw.includes(":") ? raw : `${raw}:0`}`;
    }
    const body = { sandbox_id: id.value.trim(),
                   task_type: taskType, app_image: image, instruction: instruction.value.trim() };
    submit.disabled = true;
    submit.textContent = "启动中（首帧最长约 1 分钟）…";
    message.replaceChildren();
    try {
      const created = await api("/api/v1/devices", { method: "POST", body: JSON.stringify(body) });
      location.hash = `#/devices/${encodeURIComponent(created.sandbox_id)}`;
    } catch (error) {
      message.replaceChildren(h("p", { class: "error-text" }, `启动失败：${error.message}`));
      submit.disabled = false;
      submit.textContent = "启动手机";
    }
  } },
    field("Sandbox ID", id, "本节点唯一；字母开头，可含数字、. - _"),
    field("任务", taskSelect, "固定任务带判分（完成后 reward=1）；自由模式不判分，适合手工试任何界面"),
    awRow, instructionRow,
    h("div", { class: "wide row" }, submit,
      h("span", { class: "hint" }, "microVM 冷启动 + 首帧约 10–60 秒；Android World 还要初始化 app 数据。")));
  message.classList.add("wide");
  form.append(message);
  return h("details", { class: "card", open: true }, h("summary", {}, "启动一台手机"), h("div", { style: "margin-top:12px" }, form));
}

async function devicesPage() {
  const root = h("div");
  view.replaceChildren(pageHeading("DEVICE LAB / 05", "真机实测"), root);
  const catalog = await api("/api/v1/catalog");
  const render = async () => {
    // Never rebuild the form under a field the operator is filling in (same guard as resourcesPage).
    if (root.contains(document.activeElement) && ["SELECT", "INPUT", "TEXTAREA"].includes(document.activeElement.tagName)) return;
    let devices, failure = null;
    try { devices = await api("/api/v1/devices"); } catch (error) { devices = []; failure = error; }
    root.replaceChildren(
      deviceCreateForm(catalog),
      failure ? h("p", { class: "error-text" }, `读取设备列表失败：${failure.message}（服务过旧时重启 alvarez-platform）`) : "",
      h("h3", {}, "进行中的会话"),
      devices.length ? table([
        { label: "画面", render: (d) => h("img", { class: "thumb", loading: "lazy", alt: "当前画面", src: deviceScreenUrl(d.sandbox_id, d.screen_hash), onerror: (e) => { e.target.style.visibility = "hidden"; } }) },
        { label: "Sandbox", render: (d) => h("a", { href: `#/devices/${encodeURIComponent(d.sandbox_id)}`, class: "mono" }, d.sandbox_id) },
        { label: "任务", render: (d) => d.task_kind === "free" ? "自由模式" : d.task_kind },
        { label: "状态", render: (d) => h("div", {}, deviceBadge(d.status), d.error ? h("div", { class: "error-text" }, elide(d.error, 40)) : null) },
        { label: "步数", num: true, render: (d) => `${d.step_count} / ${d.max_steps}` },
        { label: "模型", render: (d) => d.model_version || "–" },
        { label: "指令", render: (d) => elide(d.instruction, 60) },
        { label: "", render: (d) => h("div", { class: "row" },
          h("a", { class: "action-link", href: `#/devices/${encodeURIComponent(d.sandbox_id)}` }, "操作"),
          actionButton("销毁", `销毁 ${d.sandbox_id}？`, () => api(`/api/v1/devices/${encodeURIComponent(d.sandbox_id)}/destroy`, { method: "POST" }), null)) },
      ], devices) : h("div", { class: "card muted" }, "暂无会话，先启动一台手机"));
  };
  await poll(render, 4000);
}

function deviceScreenUrl(sandboxId, hash) {
  return `/api/v1/devices/${encodeURIComponent(sandboxId)}/screen?h=${encodeURIComponent(hash || "")}`;
}

// Map a click/drag/long press inside the screen image to a normalized 0..999 model action.
function screenToAction(img, x1, y1, x2, y2, durationMs = 0) {
  const box = img.getBoundingClientRect();
  const nx = (v) => Math.max(0, Math.min(999, Math.round((v - box.left) / box.width * 1000)));
  const ny = (v) => Math.max(0, Math.min(999, Math.round((v - box.top) / box.height * 1000)));
  if (Math.hypot(nx(x2) - nx(x1), ny(y2) - ny(y1)) < 20) {  // jitter = tap / long press
    const x = nx(x1), y = ny(y1);
    return durationMs >= 500
      ? { type: "long_press", x, y, duration_ms: Math.min(10000, Math.round(durationMs)) }
      : { type: "swipe", x1: x, y1: y, x2: x, y2: y, duration_ms: 100 };
  }
  return { type: "swipe", x1: nx(x1), y1: ny(y1), x2: nx(x2), y2: ny(y2), duration_ms: 300 };
}

async function deviceDetailPage(sandboxId) {
  const statusLine = h("div", { class: "row" });
  const frame = h("div", { class: "device-frame" });  // img + action overlay, swapped only on new frames
  const stepsBox = h("div");
  const message = h("div");
  let lastHash = null, dragFrom = null, running = false, replaying = false, phoneStarting = false, apkInstalling = false;

  const post = async (path, body) => {
    message.replaceChildren();
    try {
      return await api(path, { method: "POST", body: body ? JSON.stringify(body) : undefined });
    } catch (error) {
      message.replaceChildren(h("p", { class: "error-text" }, error.message));
      return null;
    }
  };

  const sendAction = async (action, fromReplay = false) => {
    if (running || (replaying && !fromReplay)) {
      message.replaceChildren(h("p", { class: "error-text" }, running ? "Agent正在操作，先停止对应模式再接管" : "正在重放轨迹，请等待完成"));
      return null;
    }
    frame.querySelector(".device-overlay")?.replaceChildren(actionOverlay(action));  // show where the tap landed
    const result = await post(`/api/v1/devices/${encodeURIComponent(sandboxId)}/action`, { action });
    if (result) showFrame(result.screen_hash, true);  // the response carries the new frame; don't wait for the poll
    return result;
  };

  // Swap the <img> only when the frame changed: re-creating it every tick would flash and kill drags.
  // `clear` drops the tap marker even when the action left the screen unchanged.
  const showFrame = (hash, clear = false) => {
    hash = hash || "";
    if (hash === lastHash) {
      if (clear) frame.querySelector(".device-overlay")?.replaceChildren();
      return;
    }
    lastHash = hash;
    const img = h("img", { src: deviceScreenUrl(sandboxId, hash), alt: "手机屏幕" });
    bindFrame(img);
    frame.replaceChildren(img, h("div", { class: "device-overlay" }));
  };

  const bindFrame = (img) => {
    img.addEventListener("pointerdown", (event) => {
      if (running) return;
      dragFrom = [event.clientX, event.clientY, Date.now()];
      img.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    img.addEventListener("pointerup", (event) => {
      if (!dragFrom) return;
      const action = screenToAction(img, dragFrom[0], dragFrom[1], event.clientX, event.clientY, Date.now() - dragFrom[2]);
      dragFrom = null;
      sendAction(action);
    });
    img.addEventListener("dragstart", (event) => event.preventDefault());
  };

  const controls = h("div", { class: "row" },
    h("button", { onclick: () => sendAction({ type: "back" }) }, "返回"),
    h("button", { onclick: () => sendAction({ type: "home" }) }, "Home"),
    h("button", { onclick: () => sendAction({ type: "enter" }) }, "回车"),
    h("button", { title: "录制 wait Action", onclick: () => sendAction({ type: "wait", duration_ms: 1000 }) }, "等待 1 秒"),
    h("input", { type: "text", maxlength: 200, placeholder: "输入文本，回车发送", style: "min-width:200px",
      onkeydown: (event) => { if (event.key === "Enter" && event.target.value) { sendAction({ type: "text", text: event.target.value }); event.target.value = ""; } } }),
    h("button", { title: "结束任务（terminate）；教师轨迹必须以它收尾", onclick: () => sendAction({ type: "terminate", reason: "done" }) }, "完成任务"),
    h("button", { class: "primary", title: "仅保存轨迹，没有对应模型 Action；输出到 var/teacher-console，供 build_teacher_dataset.py 生成 SFT 数据", onclick: async () => {
      if (replaying) { message.replaceChildren(h("p", { class: "error-text" }, "轨迹重放完成后再保存")); return; }
      const saved = await post(`/api/v1/devices/${encodeURIComponent(sandboxId)}/recording`);
      if (saved) {
        message.replaceChildren(h("p", {}, `已保存 ${saved.steps} 步：`, h("span", { class: "mono" }, saved.path)));
        const episode = saved.path.split("/").pop();
        if (![...traceSelect.options].some((option) => option.value === episode)) {
          if (!traceSelect.value) traceSelect.replaceChildren();
          traceSelect.append(h("option", { value: episode }, `${episode} · ${saved.steps} 步`));
        }
        traceSelect.value = episode;
      }
    } }, "保存教师轨迹"),
    h("button", { class: "primary", title: "仅刷新截图，没有对应模型 Action，不写入教师轨迹", onclick: async () => { const snap = await post(`/api/v1/devices/${encodeURIComponent(sandboxId)}/refresh`); if (snap) showFrame(snap.screen_hash); } }, "刷新画面"),
    h("span", { class: "hint" }, "点击=Tap · 拖动=Swipe · 长按≥0.5秒=Long press；蓝色为辅助操作，刷新/保存不追加轨迹步骤"));

  const recordings = await api("/api/v1/device-recordings");
  const traceSelect = h("select", {}, recordings.length
    ? recordings.map((recording) => h("option", { value: recording.episode }, `${recording.episode} · ${recording.steps} 步`))
    : h("option", { value: "" }, "暂无服务端已保存轨迹"));
  const replayButton = h("button", { class: "primary", onclick: async () => {
    if (running || replaying) return;
    const episode = traceSelect.value;
    if (!episode) { message.replaceChildren(h("p", { class: "error-text" }, "先保存一条教师轨迹")); return; }
    try {
      replaying = true;
      traceSelect.disabled = replayButton.disabled = true;
      const { actions } = await api(`/api/v1/device-recordings/${encodeURIComponent(episode)}`);
      if (!confirm(`读取到 ${actions.length} 步，将在当前手机依次执行并追加到执行记录。继续？`)) return;
      for (const [index, action] of actions.entries()) {
        if (!await sendAction(action, true)) throw new Error(`重放在第 ${index + 1} 步停止`);
      }
      message.replaceChildren(h("p", {}, `已重放 ${actions.length} 步`));
    } catch (error) {
      message.replaceChildren(h("p", { class: "error-text" }, error.message));
    } finally {
      replaying = false;
      traceSelect.disabled = replayButton.disabled = false;
    }
  } }, "读取并重放轨迹");
  const replayControls = h("div", { class: "row" }, traceSelect, replayButton,
    h("span", { class: "hint" }, "读取服务端 var/teacher-console 中已保存的轨迹；动作会依次执行并重新截图记录"));

  const catalog = await api("/api/v1/catalog");
  const models = catalog.model_versions.filter((m) => m.status !== "RETIRED");
  const modelSelect = h("select", {}, modelOptions(models, (m) => h("option", { value: m.version, title: m.adapter ? ADAPTER_HINT : null }, modelLabel(m))));
  const prompt = h("textarea", { rows: 3 });
  let promptTouched = false;
  prompt.addEventListener("input", () => { promptTouched = true; });
  const maxSteps = h("input", { type: "number", min: 1, max: 100, value: 30 });
  const temperature = h("input", { type: "number", min: 0, max: 2, step: 0.1, value: 0 });
  const start = h("button", { class: "primary", disabled: !models.length, onclick: async () => {
    if (replaying) { message.replaceChildren(h("p", { class: "error-text" }, "轨迹重放完成后再启动模型")); return; }
    if (await post(`/api/v1/devices/${encodeURIComponent(sandboxId)}/agent`, {
      model_version: modelSelect.value, instruction: prompt.value.trim(),
      max_steps: Number(maxSteps.value), temperature: Number(temperature.value) })) lastHash = "";
  } }, "让模型操作");
  const stop = h("button", { class: "danger", onclick: () => post(`/api/v1/devices/${encodeURIComponent(sandboxId)}/agent/stop`) }, "停止 Console 模型");
  const phoneStart = h("button", { class: "primary", disabled: !models.length, onclick: async () => {
    if (replaying || running || phoneStarting) return;
    phoneStarting = true;
    phoneStart.disabled = true;
    phoneStart.textContent = "安装启动中…";
    const result = await post(`/api/v1/devices/${encodeURIComponent(sandboxId)}/phone-agent`, {
      model_version: modelSelect.value, instruction: prompt.value.trim(), max_steps: Number(maxSteps.value)
    });
    phoneStarting = false;
    phoneStart.textContent = "安装并启动手机 Agent";
    phoneStart.disabled = false;
    if (result) {
      lastHash = "";
      message.replaceChildren(h("p", {}, "APK Agent 已安装并启动；Console 仅观察，停止手机 Agent 后才能手动操作"));
    }
  } }, "安装并启动手机 Agent");
  const phoneStop = h("button", { class: "danger", disabled: true, onclick: async () => {
    if (await post(`/api/v1/devices/${encodeURIComponent(sandboxId)}/phone-agent/stop`)) lastHash = "";
  } }, "停止手机 Agent");
  // Hidden picker: the install button opens it and choosing a file starts the upload.
  const apkFile = h("input", { type: "file", hidden: true, accept: ".apk,application/vnd.android.package-archive", onchange: async () => {
    const file = apkFile.files[0];
    if (!file || running || replaying || apkInstalling) return;
    apkInstalling = true;
    apkInstall.disabled = true;
    apkInstall.textContent = "安装中…";
    try {
      const form = new FormData();
      form.append("file", file, file.name);
      const response = await fetch(`/api/v1/devices/${encodeURIComponent(sandboxId)}/apk`, {
        method: "POST", body: form, credentials: "same-origin",
      });
      const result = await response.json().catch(() => ({ detail: "安装接口返回异常" }));
      if (!response.ok) throw new Error(result.detail || `HTTP ${response.status}`);
      message.replaceChildren(h("p", {}, `APK 安装成功：${result.filename}（仅安装，未启动）`));
      lastHash = "";
    } catch (error) {
      message.replaceChildren(h("p", { class: "error-text" }, error.message));
    } finally {
      apkInstalling = false;
      apkFile.value = "";  // so picking the same file again still fires change
      apkInstall.textContent = "安装 APK（仅安装）";
      apkInstall.disabled = false;
    }
  } });
  const apkInstall = h("button", { onclick: () => { if (!(running || replaying || apkInstalling)) apkFile.click(); } }, "安装 APK（仅安装）");
  const agentCard = h("div", { class: "card" }, h("h3", {}, "模型操作"),
    h("div", { class: "form" },
      field("模型", modelSelect, models.length ? "从模型服务里选已上线的版本；LoRA / Checkpoint 在对应分组里" : "模型服务里还没有可用版本，先到资源页上线"),
      field("最大步数", maxSteps, "到步数自动停止"), field("temperature", temperature, "0 贪心，结果可复现"),
      h("label", { class: "wide" }, "Prompt（默认是当前任务指令，可改；改了就和评测数据不一致）", prompt),
      h("div", { class: "wide row" }, start, stop, phoneStart, phoneStop, message),
      h("div", { class: "wide row" }, apkFile, apkInstall),
      h("div", { class: "wide hint" }, "通用 APK 上传仅安装、不启动，最大 50 MiB；与 Agent 运行互斥。手机 Agent 模式由服务端安装 APK、启用无障碍并注入 token；token 不经过浏览器，也不写入执行记录。两种 Agent 模式互斥。")));

  view.replaceChildren(
    h("div", { class: "row" }, h("a", { href: "#/devices" }, "← 真机实测"), h("h2", {}, `设备 ${sandboxId}`), h("div", { class: "spacer" }),
      actionButton("销毁手机", `销毁 ${sandboxId}？`, () => api(`/api/v1/devices/${encodeURIComponent(sandboxId)}/destroy`, { method: "POST" }), "#/devices")),
    h("div", { class: "device-grid" },
      h("div", {}, statusLine, frame),
      h("div", { class: "device-side" },
        h("div", { class: "card" }, h("h3", {}, "手动操作"), controls),
        h("div", { class: "card" }, h("h3", {}, "轨迹重放"), replayControls),
        agentCard)),
    h("h3", {}, "执行记录"), stepsBox);

  await poll(async () => {
    const d = await api(`/api/v1/devices/${encodeURIComponent(sandboxId)}`);
    const phoneActive = d.phone_agent_active === true;
    running = d.status === "running" || phoneActive;
    statusLine.replaceChildren(deviceBadge(d.status),
      phoneActive ? h("span", { class: "badge warning" }, "APK Agent 运行中") : "",
      h("span", { class: "muted" }, `${d.runtime_backend} · ${d.screen.width}×${d.screen.height} · 第 ${d.step_count} / ${d.max_steps} 步 · ${d.task_kind === "free" ? "自由模式" : d.task_kind}`),
      d.error ? h("span", { class: "error-text" }, d.error) : "");
    showFrame(d.screen_hash);
    stepsBox.replaceChildren(d.steps.length ? h("div", { class: "card" }, h("ol", { class: "devsteps" },
      d.steps.map((s) => h("li", {},
        h("div", { class: "row" }, h("strong", {}, `#${s.step}`), deviceSourceBadge(s.source),
          s.invalid ? h("span", { class: "badge serious" }, "非法输出") : null,
          s.done ? h("span", { class: "badge good" }, "任务结束") : null,
          s.reward?.success ? h("span", { class: "badge good" }, "成功") : null,
          s.latency_ms != null ? h("span", { class: "muted" }, fmt.ms(s.latency_ms)) : null,
          h("span", { class: "spacer" }),
          h("button", { class: "danger", disabled: running || replaying, title: "只删除记录，不会撤销手机已执行的操作", onclick: async () => {
            if (replaying) return;
            await post(`/api/v1/devices/${encodeURIComponent(sandboxId)}/steps/${s.step}/delete`);
          } }, "删除")),
        s.thought ? h("div", { class: "secondary" }, s.thought) : null,
        h("div", { class: "mono" }, describeAction(s.action) || "（无动作）"),
        s.raw_output ? h("details", {}, h("summary", { class: "muted" }, "模型原文"), h("pre", { style: "white-space:pre-wrap" }, s.raw_output)) : null))))
    : h("div", { class: "card muted" }, "还没有执行步骤；点屏幕或让模型操作"));
    if (!promptTouched && !prompt.value && d.instruction) { prompt.value = d.instruction; }
    start.disabled = running || phoneStarting || replaying || !models.length;
    phoneStart.disabled = running || phoneStarting || replaying || !models.length;
    phoneStop.disabled = !phoneActive;
    apkInstall.disabled = running || apkInstalling || replaying;
    replayButton.disabled = traceSelect.disabled = running || replaying;
    stop.disabled = d.status !== "running";
  }, 1500);
}


// ---------------------------------------------------------------- guide

function pageHeading(kicker, title) {
  return h("div", { class: "page-heading" },
    h("div", { class: "eyebrow" }, kicker),
    h("h2", {}, title));
}

// The guide is the repository README (served by /console/readme), so the two stay in sync.
// marked and mermaid are vendored under vendor/ and loaded only when the dialog opens.
let guideLibs = null;
function loadScript(src) {
  return new Promise((resolve, reject) => {
    document.head.append(h("script", { src, onload: resolve, onerror: () => reject(new Error(`加载失败：${src}`)) }));
  });
}

function rewriteReadmeLinks(root) {
  for (const img of root.querySelectorAll("img")) {
    const src = img.getAttribute("src") || "";
    if (src.startsWith("docs/images/")) img.src = `/console/${src}`;
    img.loading = "lazy";
  }
  for (const a of root.querySelectorAll("a[href]")) {
    const href = a.getAttribute("href");
    if (href.startsWith("#")) {
      // In-page anchors would collide with the hash router; scroll instead.
      a.addEventListener("click", (event) => {
        event.preventDefault();
        document.getElementById(decodeURIComponent(href.slice(1)))?.scrollIntoView({ behavior: "smooth" });
      });
    } else if (!/^https?:/.test(href)) {
      a.removeAttribute("href");  // repo-relative docs are not served by the console
      a.title = "仓库内文档";
    }
  }
}

async function openGuide() {
  const dialog = document.querySelector("[data-guide-dialog]");
  const content = dialog.querySelector("[data-guide-content]");
  if (!dialog.open) dialog.showModal();
  content.replaceChildren(h("p", { class: "muted" }, "加载中…"));
  try {
    const [markdown] = await Promise.all([
      fetch("/console/readme", { credentials: "same-origin", cache: "no-store" }).then((r) => {
        if (!r.ok) throw new Error(`README 加载失败（${r.status}）`);
        return r.text();
      }),
      guideLibs ||= Promise.all([loadScript("/console/static/vendor/marked.min.js"), loadScript("/console/static/vendor/mermaid.min.js")]),
    ]);
    // README is repo-controlled, but still escape raw HTML so only Markdown-generated tags reach the DOM.
    const slugs = new Map();
    const escape = (text) => text.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
    const md = new window.marked.Marked({ gfm: true, renderer: {
      html: ({ text }) => escape(text),
      heading({ tokens, depth, text }) {
        let slug = text.toLowerCase().trim().replace(/[^\p{L}\p{N}\s-]/gu, "").replace(/\s+/g, "-");
        const seen = slugs.get(slug) || 0;
        slugs.set(slug, seen + 1);
        if (seen) slug += `-${seen}`;
        return `<h${depth} id="${slug}">${this.parser.parseInline(tokens)}</h${depth}>`;
      },
      code: ({ text, lang }) => lang === "mermaid" ? `<div class="mermaid">${escape(text)}</div>` : false,
    } });
    const doc = new DOMParser().parseFromString(md.parse(markdown), "text/html");
    const article = h("article", { class: "readme card" }, ...doc.body.childNodes);
    rewriteReadmeLinks(article);
    content.replaceChildren(article);
    const dark = document.documentElement.dataset.theme !== "light";
    window.mermaid.initialize({ startOnLoad: false, securityLevel: "strict", theme: dark ? "dark" : "default" });
    await window.mermaid.run({ nodes: article.querySelectorAll(".mermaid") });
  } catch (error) {
    content.replaceChildren(h("p", { class: "error-text" }, error.message));
  }
}

document.querySelector("[data-guide-open]").addEventListener("click", openGuide);


// ---------------------------------------------------------------- RSI rounds

// Each round: diagnose a paired evaluation -> record weak tasks (GPT, Opus backup) -> gate 2 -> build ->
// continue-train the base one epoch -> paired evaluation against the base -> verdict. The long steps run
// in scripts/rsi_round.py on the control host; this page starts them and shows their state.
const RSI_BUCKETS = { never: "答错", timeout: "超时", flaky: "抖动", solid: "稳定" };
// Failures split into wrong answers and step-limit timeouts, e.g. "0/4（3 答错，1 超时）".
const rsiScore = (ok, n, timeout, invalid = 0) => `${ok}/${n}（${n - ok - timeout - invalid} 答错，${timeout} 超时，${invalid} 格式错误）`;
const RSI_NEXT = { PAUSED: "record", DIAGNOSED: "record", RECORDED: "review", REVIEWED: "build", BUILT: "train" };
const RSI_NEXT_LABEL = { record: "开始录制", review: "第二关复核", build: "构建数据集", train: "提交训练 + 成对评测" };

async function rsiPage() {
  const [catalog, evaluations, champion] = await Promise.all([
    api("/api/v1/catalog"), api("/api/v1/evaluations"), api("/api/v1/rsi/champion")]);
  const models = catalog.model_versions;
  const list = h("div", { class: "card" });
  view.replaceChildren(pageHeading("SELF-IMPROVEMENT / 06", "RSI 迭代"), rsiForm(models, evaluations, champion),
    h("h3", {}, "迭代轮次"), list);
  await poll(async () => {
    const rounds = await api("/api/v1/rsi/rounds");
    list.replaceChildren(table([
      { label: "轮次", render: (r) => h("a", { href: `#/rsi/${r.round_id}` }, r.round_id) },
      { label: "基座模型", render: (r) => truncated(r.base_version) },
      { label: "状态", render: (r) => badge(r.status) },
      { label: "靶题", num: true, render: (r) => r.targets.length },
      { label: "新模型", render: (r) => (r.model_version ? truncated(r.model_version) : "–") },
      { label: "Δ 成功率", num: true, render: (r) => (r.decision ? `${(r.decision.delta * 100).toFixed(1)} pt` : "–") },
      { label: "创建时间", render: (r) => fmt.time(r.created_at) },
    ], rounds, (r) => { location.hash = `#/rsi/${r.round_id}`; }));
  }, 5000);
}

function rsiForm(models, evaluations, champion) {
  const message = h("div");
  const formal = fullWeightModels(models);
  const base = h("select", {}, formal.map((m) => h("option", { value: m.version }, modelLabel(m))));
  const evalSelect = h("select", {});
  const refreshEvals = () => {
    const usable = evaluations.filter((e) => e.model_versions.includes(base.value) && e.status === "FINISHED"
      && e.step_budget === "official" && e.temperature === 0 && e.trials_per_task === 4 && e.task_set.every((t) => t.task_type === "android_world"));
    evalSelect.replaceChildren(...(usable.length ? usable.map((e) => h("option", { value: e.eval_id },
      `${e.name || fmt.short(e.eval_id)}（${e.successes}/${e.trials}）`)) : [h("option", { value: "" }, "该模型还没有完成的评测")]));
  };
  base.addEventListener("change", refreshEvals);
  if (formal.some((m) => m.version === champion.version)) base.value = champion.version;
  refreshEvals();
  const submit = h("button", { class: "primary", disabled: !formal.length, onclick: async () => {
    message.replaceChildren();
    if (!evalSelect.value) { message.replaceChildren(h("p", { class: "error" }, "先选一个包含该模型的评测")); return; }
    try {
      const round = await api("/api/v1/rsi/rounds", { method: "POST", body: JSON.stringify({
        base_version: base.value, prev_eval_id: evalSelect.value }) });
      location.hash = `#/rsi/${round.round_id}`;
    } catch (error) { message.replaceChildren(h("p", { class: "error" }, error.message)); }
  } }, "诊断并新建一轮");
  return h("div", { class: "card" },
    h("div", { class: "form-grid" },
      h("label", {}, `基座模型（仅完整权重，当前最佳：${champion.version}）`, base),
      h("label", {}, "诊断用评测", evalSelect)),
    h("p", { class: "muted" }, "选非当前最佳底座时这一轮是实验轮：照常录制、训练、成对评测，裁决时不会替换底座。"),
    formal.length ? null : h("p", { class: "error" }, "暂无可用的完整权重模型"),
    submit, message);
}

async function rsiDetailPage(roundId) {
  const body = h("div");
  view.replaceChildren(pageHeading("SELF-IMPROVEMENT / 06", roundId), body);
  const open = new Set();  // <details> the user opened survive a re-render
  let last = null;
  await poll(async () => {
    const r = await api(`/api/v1/rsi/rounds/${encodeURIComponent(roundId)}`);
    // Re-render only on a change: a rebuild would also wipe a seed count being edited.
    const snapshot = JSON.stringify(r);
    if (snapshot === last) return;
    last = snapshot;
    body.replaceChildren(...[rsiSummary(r), rsiActions(r), rsiTargets(r), rsiReview(r, open), rsiDecision(r, open), rsiBuckets(r, open)]
      .filter(Boolean));  // replaceChildren would print a null child as the text "null"
  }, 5000);
}

function rsiSummary(r) {
  const link = (href, text) => (text ? h("a", { href }, text) : "–");
  return h("div", { class: "card" }, h("dl", { class: "kv" },
    h("dt", {}, "状态"), h("dd", {}, badge(r.status), r.note ? h("span", { class: "muted" }, ` ${r.note}`) : null),
    h("dt", {}, "基座模型"), h("dd", { class: "mono" }, r.base_version),
    h("dt", {}, "诊断评测"), h("dd", {}, link(`#/evaluations/${r.prev_eval_id}`, fmt.short(r.prev_eval_id))),
    (r.diagnosis?.invalid_evaluations || []).map((e) => [h("dt", {}, "无效评测"),
      h("dd", {}, link(`#/evaluations/${e.eval_id}`, fmt.short(e.eval_id)), ` ${e.decision.reasons.join("；")}`)]),
    h("dt", {}, "数据集"), h("dd", {}, link(`#/data`, r.dataset_version)),
    h("dt", {}, "训练"), h("dd", {}, link(`#/runs/${r.run_id}`, r.run_id)),
    h("dt", {}, "新模型"), h("dd", { class: "mono" }, r.model_version || "–"),
    h("dt", {}, "成对评测"), h("dd", {}, link(`#/evaluations/${r.eval_id}`, r.eval_id && fmt.short(r.eval_id)))));
}

function rsiActions(r) {
  const id = encodeURIComponent(r.round_id);
  const buttons = [];
  const step = RSI_NEXT[r.status];
  if (step) {
    buttons.push(actionButton(r.status === "PAUSED" ? "恢复录制" : RSI_NEXT_LABEL[step],
      step === "build" ? "已抽查第二关结果？构建完成后会自动提交训练及成对评测。"
        : step === "review" ? "用另一家模型逐帧复核每条成功轨迹（Opus 录的给 GPT 审，GPT 录的给 Opus 审）？" : `${RSI_NEXT_LABEL[step]}？`,
      () => api(`/api/v1/rsi/rounds/${id}/start?step=${step}`, { method: "POST" }), null, "primary"));
  }
  if (r.status === "RECORDING") {
    buttons.push(actionButton("录完在途轨迹后暂停", "等待所有正在录制的轨迹结束，不再启动新轨迹。",
      () => api(`/api/v1/rsi/rounds/${id}/pause`, { method: "POST" }), null, ""));
  }
  if (r.status === "DIAGNOSED") {
    buttons.push(actionButton("自动诊断空白靶题", "用 GPT-6.3（Opus 补缺）看基座的失败截图和 thought，给 gap 为空的靶题写缺的技能？清空某题的 gap 并保存后再点，即可重新诊断该题。",
      () => api(`/api/v1/rsi/rounds/${id}/start?step=diagnose`, { method: "POST" }), null, ""));
  }
  if (r.status === "REVIEWED") {
    buttons.push(actionButton("重新联合复核", "重新检查未审和已变更的轨迹，并与同题示范联合复核，保留人工判定？",
      () => api(`/api/v1/rsi/rounds/${id}/start?step=review`, { method: "POST" })));
    buttons.push(actionButton("按有效覆盖补录", "按抽查结果补足缺口，已达上限的题不会重复录制。继续？",
      () => api(`/api/v1/rsi/rounds/${id}/start?step=record`, { method: "POST" })));
  }
  if (r.status === "FAILED" && !r.run_id) {
    for (const s of (r.dataset_version ? ["train"] : ["record", "review", "build"])) {
      buttons.push(actionButton(`从「${RSI_NEXT_LABEL[s]}」重试`, `从 ${s} 重新开始？`,
        () => api(`/api/v1/rsi/rounds/${id}/start?step=${s}`, { method: "POST" }), null, ""));
    }
  }
  if (r.status === "EVALUATING") {
    if (r.decision?.invalid) buttons.push(actionButton("重跑成对评测", "已排查环境问题？将重新提交两模型的全部验收题，消耗 H800 资源。",
      () => api(`/api/v1/rsi/rounds/${id}/reevaluate`, { method: "POST" })));
    if (r.decision?.infra_warning && r.diagnosis?.invalid_evaluations?.length) {
      buttons.push(actionButton("已核实环境，重新裁决", "仅在补跑后确认环境正常时继续。仍会执行完整性、剔除率、超时和净涨题数门槛。",
        () => api(`/api/v1/rsi/rounds/${id}/verdict?infra_checked=true`, { method: "POST" })));
    }
    buttons.push(actionButton("裁决", "按教师数据策略第三关逐题裁决（涨 − 掉 ≥ 5 题、超时不超底座 1.1×、剔除率 ≤ 20%）？",
      () => api(`/api/v1/rsi/rounds/${id}/verdict`, { method: "POST" }), null, "primary"));
  }
  if (!["PROMOTED", "ROLLED_BACK", "FAILED", "CANCELED"].includes(r.status)) {
    buttons.push(actionButton("取消本轮", "取消后脚本在下一步检查时退出，已训练的模型和评测保留。",
      () => api(`/api/v1/rsi/rounds/${id}/cancel`, { method: "POST" })));
  }
  if (!["DIAGNOSING", "RECORDING", "REVIEWING", "BUILDING", "SUBMITTED", "PROMOTED"].includes(r.status)) {
    buttons.push(actionButton("删除记录", "只删除本轮记录；数据集、训练、模型、评测在各自页面删除。",
      () => api(`/api/v1/rsi/rounds/${id}`, { method: "DELETE" }), "#/rsi"));
  }
  return h("div", { class: "card actions" }, buttons);
}

function rsiCounts(t) {
  const rec = t.rec;
  const log = rec?.attempt_log;
  return {
    success: `${rec?.solved?.length ?? 0}/${t.seeds}`,
    attempts: log ? log.filter(a => !a.infra).length : '–',
    failed: `${rec?.failed_seeds?.length ?? 0}/${rec?.failed_seed_limit ?? 3}`,
    retries: log ? log.filter(a => a.retry).length : '–',
  };
}

function rsiTargets(r) {
  const rec = r.recording || {};
  const editable = r.status === "DIAGNOSED";
  const seedInputs = new Map();
  const gapInputs = new Map();
  const recoveries = new Map();
  const skills = new Map();
  const limits = Object.values(rec).find(s => s.attempt_limit);
  const rows = r.targets.map((t) => ({ ...t, rec: rec[t.task] }));
  for (const row of rows) row.counts = rsiCounts(row);
  const save = editable ? h("button", { onclick: async () => {
    const targets = rows.filter((t) => seedInputs.get(t.task).value !== "0")
      .map((t) => {
        const gap = gapInputs.get(t.task).value.trim();
        // An edited gap is the operator's now: the model's evidence no longer describes it.
        const edited = gap !== (t.gap || "") ? { gap_by: gap ? "人工" : undefined, evidence: undefined, gap_from: undefined } : {};
        return { ...t, rec: undefined, counts: undefined, seeds: Number(seedInputs.get(t.task).value), recovery_count: Number(recoveries.get(t.task).value),
          recovery_skill: skills.get(t.task).value.trim(), gap, ...edited };
      });
    try { await api(`/api/v1/rsi/rounds/${encodeURIComponent(r.round_id)}/targets`, { method: "PUT", body: JSON.stringify(targets) }); route(); }
    catch (error) { alert(`保存失败：${error.message}`); }
  } }, "保存靶题（每题 2–6 条，填 0 移除）") : null;
  const missingGaps = r.targets.filter((t) => !(t.gap || "").trim()).length;
  return h("div", { class: "card" }, h("h3", {}, "靶题与录制进度"),
    editable ? h("p", { class: "muted" }, "教师数据策略：先诊断再补录。新建轮次后会自动让模型看基座在每道靶题上的失败截图和 thought，写出缺的技能（「依据」列是它引用的步骤）；",
      "录制前请逐条核对、修改。", missingGaps ? h("strong", {}, `还有 ${missingGaps} 道没写，开始录制会被拒绝。`) : "全部已填写。") : null,
    !editable ? h("p", { class: "muted" }, `同一 seed 最多 ${limits?.attempt_limit ?? 2} 次，累计 ${limits?.failed_seed_limit ?? 3} 个失败 seed 后跳过。录制次数只计已完成的教师尝试（含历史）；环境重试单列，不扣配额。成功数尚未扣除复核淘汰。`) : null,
    table([
    { label: "题目", render: (t) => t.task },
    ...(!editable ? [
      { label: "成功 / 目标", num: true, render: t => t.counts.success },
      { label: "录制次数", num: true, render: t => t.counts.attempts },
      { label: "失败 seed", num: true, render: t => h("span", { title: [
        `当前：${t.rec?.failed_seeds?.join(', ') || '无'}`,
        ...Object.entries(t.rec?.voided_seeds || {}).map(([seed, reason]) => `${seed} 不计入：${reason}`),
      ].join('\n') }, t.counts.failed) },
      { label: "环境重试", num: true, render: t => t.counts.retries },
      { label: "进度", render: t => {
        const s = t.rec;
        if (s?.infra_error) return h("span", { title: s.infra_error }, `环境异常 · ${s.pending?.seed ?? '–'}`);
        if (s?.skipped) return `跳过：${s.skipped}`;
        if (s?.pending) return `seed ${s.pending.seed} · 第 ${s.pending.failures + 1} 次`;
        return s?.solved?.length >= t.seeds ? '已录够' : '待录';
      } },
    ] : []),
    { label: "分桶", render: (t) => RSI_BUCKETS[t.bucket] || t.bucket },
    { label: "基座成绩", num: true, render: (t) => rsiScore(t.base_ok, t.base_n, t.base_timeout, t.base_invalid_output) },
    { label: "录 seed 数", num: true, render: (t) => {
      if (!editable) return t.seeds;
      const input = h("input", { type: "number", min: 0, max: 6, value: t.seeds, style: "width:5em" });
      seedInputs.set(t.task, input);
      return input;
    } },
    { label: "缺的技能 / 恢复示范", render: (t) => {
      if (!editable) return t.gap || "–";
      const input = h("input", { type: "text", maxlength: 500, value: t.gap || "", style: "width:28ch",
        placeholder: "看失败帧后写，如：日期选择器翻月" });
      gapInputs.set(t.task, input);
      return input;
    } },
    { label: "依据", render: (t) => (t.gap_by ? h("span", { class: "muted", title: (t.gap_from || []).join("\n") }, `${t.gap_by}：${t.evidence || "–"}`) : "–") },
    { label: "给教师的规则", render: (t) => (t.rules && t.rules_for === (t.gap || "").trim()
      ? h("details", {}, h("summary", { class: "muted" }, t.rules_by || "已生成"), h("pre", { style: "white-space:pre-wrap;max-width:40ch" }, t.rules))
      : h("span", { class: "muted" }, t.gap ? "开始录制时生成" : "–")) },
    { label: "直接 / 恢复", render: (t) => {
      const n = t.recovery_count ?? Number(!!t.recovery);
      if (!editable) return `${t.seeds - n} / ${n}`;
      const clean = h("span", {}, t.seeds - n);
      const input = h("input", { type: "number", min: 0, max: 2, value: n, style: "width:4em" });
      const update = () => { clean.textContent = Number(seedInputs.get(t.task).value) - Number(input.value); };
      input.addEventListener("input", update);
      seedInputs.get(t.task).addEventListener("input", update);
      recoveries.set(t.task, input);
      return h("span", {}, clean, " / ", input);
    } },
    { label: "对症恢复技能", render: (t) => {
      if (!editable) return t.recovery_skill || "–";
      const input = h("textarea", { maxlength: 300, rows: 3, value: t.recovery_skill || "", placeholder: "误操作、可见症状、如何恢复" });
      skills.set(t.task, input);
      return input;
    } },
    { label: "有效 / 恢复", render: (t) => t.rec?.coverage ? `${t.rec.coverage.variants} / ${t.rec.coverage.recoveries}` : "–" },
    { label: "经验与反思", render: t => {
      const s = t.rec;
      if (!s?.history_hint && !s?.reflection) return "–";
      return h("details", {}, h("summary", {}, s.reflection ? "查看反思" : "历史示范"),
        s.history_hint ? h("p", {}, `${s.reference}：${s.history_hint}`) : null,
        s.reflection ? h("p", {}, `${s.reflection_by}：${s.reflection}`) : null);
    } },
    { label: "教师", render: (t) => (t.rec ? Object.entries(t.rec.teachers || {}).map(([k, v]) => `${k}×${v}`).join(", ") || "–" : "–") },
  ], rows), save);
}

// Gate 2: the reviewer model's verdict per episode, and the operator's spot check on top of it.
const RSI_REVIEWABLE = ["REVIEWED", "BUILDING", "BUILT", "SUBMITTED", "EVALUATING", "PROMOTED", "ROLLED_BACK", "FAILED"];
function rsiReview(r, open) {
  if (!RSI_REVIEWABLE.includes(r.status)) return null;
  const id = encodeURIComponent(r.round_id);
  const editable = ["REVIEWED", "FAILED"].includes(r.status);
  const card = h("div", { class: "card" }, h("h3", {}, "第二关：截图复核"), h("p", { class: "muted" }, "加载中…"));
  api(`/api/v1/rsi/rounds/${id}/review`).then((review) => {
    const entries = Object.entries(review.episodes).map(([eid, e]) => {
      const joint = review.joint?.[eid.split(":")[0]];
      return { eid, ...e, joint, semantic: joint?.episodes?.[eid] };
    });
    const picks = new Map();
    const viewer = h("div");
    const show = async (e) => {
      const steps = await api(`/api/v1/rsi/rounds/${id}/episodes/${encodeURIComponent(e.eid)}`);
      const rewrites = new Map((e.rewrites || []).map((w) => [w.step_id, w.thought]));
      const marks = new Set(e.mistakes || []);
      const check = editable && review.proposed?.[e.eid] && e.joint?.fingerprint
        ? h("button", { class: "primary", onclick: async () => {
          if (!confirm("已核对这条轨迹的截图、改写及纠错？确认只记录抽查，不改变复核结论。")) return;
          try {
            const result = await api(`/api/v1/rsi/rounds/${id}/episodes/${encodeURIComponent(e.eid)}/checked`,
              { method: "POST", body: JSON.stringify({ fingerprint: e.joint.fingerprint }) });
            check.textContent = result.remaining || "已确认，抽查要求已满足";
            check.disabled = true;
          } catch (error) { alert(error.message); }
        } }, "确认已抽查本条") : null;
      viewer.replaceChildren(h("h4", {}, `${e.eid}（${steps.length} 步）`), check, h("div", { class: "frames" }, steps.map((s) =>
        h("figure", { style: "display:inline-block;width:180px;vertical-align:top;margin:4px" },
          h("img", { src: `/api/v1/rsi/rounds/${id}/episodes/${encodeURIComponent(e.eid)}/frames/${s.step_id}`,
            loading: "lazy", alt: `第 ${s.step_id} 步截图`, style: "width:100%" }),
          h("figcaption", { style: "font-size:12px" },
            h("strong", {}, `#${s.step_id}`, s.mistake ? "（录制时标 mistake）" : "", marks.has(s.step_id) ? "（复核补标 mistake）" : ""),
            h("div", {}, s.thought), rewrites.has(s.step_id) ? h("div", { class: "warning" }, `改写为：${rewrites.get(s.step_id)}`) : null,
            h("div", { class: "mono muted" }, s.action || ""))))));
    };
    const save = editable ? h("button", { class: "primary", onclick: async () => {
      const body = Object.fromEntries([...picks].map(([eid, sel]) => [eid, sel.value || null]));
      try { await api(`/api/v1/rsi/rounds/${id}/review`, { method: "PUT", body: JSON.stringify(body) }); route(); }
      catch (error) { alert(`保存失败：${error.message}`); }
    } }, "保存抽查结果") : null;
    const counts = entries.reduce((acc, e) => ({ ...acc, [e.verdict]: (acc[e.verdict] || 0) + 1 }), {});
    card.replaceChildren(h("h3", {}, "第二关：截图复核"),
      h("p", { class: "muted" }, `复核于 ${review.reviewed_at || "–"}，${Object.entries(counts).map(([k, v]) => `${k} ${v}`).join("，")}。`
        + "点击拟入集轨迹查看并确认抽查，至少 1 条；恢复和降级复核各覆盖 1 条（如有，可重叠）。人工改判后须重新联合复核。"),
      table([
        { label: "轨迹", render: (e) => h("a", { href: "javascript:void 0", onclick: () => show(e) }, e.eid) },
        { label: "教师", render: (e) => e.teacher || "–" },
        { label: "复核模型", render: (e) => (e.reviewer ? `${e.reviewer}${e.self_review ? "（降级）" : ""}` : "–") },
        { label: "结论", render: (e) => e.verdict },
        { label: "联合复核 / 模板", render: (e) => e.semantic
          ? h("details", {}, h("summary", {}, `${e.semantic.entry_variant || e.semantic.template} / ${e.semantic.skill_template || "–"} · ${e.semantic.entry}`),
              `${e.joint.reviewer}${e.joint.self_review ? "（含同家或降级）" : ""}：${e.semantic.skill}，${e.semantic.evidence}`,
              e.semantic.recovery ? h("div", {}, `#${e.semantic.recovery.mistake} ${e.semantic.recovery.symptom} → #${e.semantic.recovery.correction} ${e.semantic.recovery.repair}`) : null)
          : e.joint?.notes || (review.needs_joint?.[e.eid.split(":")[0]] ? "待重新联合复核" : "–") },
        { label: "拟入集 / 抽查", render: (e) => {
          const candidate = review.proposed?.[e.eid];
          if (!candidate || !e.joint?.fingerprint) return "–";
          return `${candidate.recovery ? "恢复" : "直接"}${candidate.fallback ? " · 降级" : ""} · ${review.spot_checks?.[e.eid] === e.joint.fingerprint ? "已确认" : "待抽查"}`;
        } },
        { label: "改写 / 补标", num: true, render: (e) => `${(e.rewrites || []).length} / ${(e.mistakes || []).length}` },
        { label: "说明", render: (e) => [e.notes, review.dropped?.[e.eid]].filter(Boolean).join("；") || "–" },
        { label: "人工", render: (e) => {
          if (!editable) return e.human || "–";
          const sel = h("select", { "aria-label": `${e.eid} 人工判定` }, [["", "—"], ["keep", "保留"], ["reject", "剔除"]].map(([v, t]) =>
            h("option", { value: v, selected: (e.human || "") === v }, t)));
          picks.set(e.eid, sel);
          return sel;
        } },
      ], entries), save, viewer);
  }).catch((error) => card.replaceChildren(h("h3", {}, "第二关：截图复核"), h("p", { class: "error" }, error.message)));
  return card;
}

function rsiDecision(r, open) {
  const d = r.decision;
  if (!d?.verdict) return null;  // no verdict yet, or one made before the policy-based rule
  const t = d.tasks;
  return h("div", { class: "card" }, h("h3", {}, `第三关：${d.verdict} → ${d.invalid ? "待重跑（未裁决）" : d.promote ? "采纳（替换底座）" : "回滚（底座不变）"}`),
    h("dl", { class: "kv" },
      d.non_targets ? [h("dt", {}, "非靶题回归"), h("dd", {}, `${d.non_targets.compared} 题：涨 ${d.non_targets.up} / 掉 ${d.non_targets.down} / 持平 ${d.non_targets.same}`)] : null,
      d.invalid_outputs ? [h("dt", {}, "输出格式错误"), h("dd", {}, `${d.invalid_outputs.base} → ${d.invalid_outputs.new}（计失败）`)] : null,
      h("dt", {}, "按题比较"), h("dd", {}, `${t.compared} 题可比（剔除 ${t.dropped.length} 题，${fmt.pct(t.dropped_rate)}）：涨 ${t.up} / 掉 ${t.down} / 持平 ${t.same}`),
      h("dt", {}, "判定"), h("dd", {}, `掉 − 涨 ≥ ${d.thresholds.regression_task_margin} 判退化，涨 − 掉 ≥ ${d.thresholds.regression_task_margin} 判有些许提升，之间判无显著变化`),
      d.reference_eval_id ? [h("dt", {}, "复现性参照"), h("dd", {}, h("a", { href: `#/evaluations/${d.reference_eval_id}` }, d.reference_eval_id))] : null,
      h("dt", {}, "按题 McNemar"), h("dd", {}, `p = ${t.p}（参考，不作门槛）`),
      h("dt", {}, "超时"), h("dd", {}, `${d.timeouts.base} → ${d.timeouts.new}（上限底座 ${d.thresholds.max_timeout_growth}×）`),
      h("dt", {}, "靶题"), h("dd", {}, d.targets.length ? d.targets.map((x) => `${x.task} ${x.base}→${x.new}${x.improved ? " ↑" : ""}`).join("，") : "–"),
      h("dt", {}, "trial 成功率"), h("dd", { class: "muted" }, `${fmt.pct(d.base.rate)} → ${fmt.pct(d.new.rate)}（只作参考：每题只有一组参数，trial 近似重跑）`),
      h("dt", {}, "不采纳原因"), h("dd", {}, d.reasons.length ? d.reasons.join("；") : "–")),
    keptDetails(open, "moves", {}, h("summary", {}, "逐题变化"), table([
      { label: "题目", render: (m) => m.task }, { label: "底座", num: true, render: (m) => m.base },
      { label: "新模型", num: true, render: (m) => m.new }, { label: "Δ", num: true, render: (m) => m.delta },
      { label: "复现性", render: (m) => m.signal || "单次观察" },
    ], t.moves)));
}

function rsiBuckets(r, open) {
  const buckets = r.diagnosis?.buckets || {};
  return keptDetails(open, "buckets", { class: "card" }, h("summary", {},
    `诊断明细（${r.diagnosis?.trials ?? 0} 个 trial，基础设施错误 ${r.diagnosis?.infra ?? 0} 个已剔除）`),
    Object.entries(RSI_BUCKETS).map(([key, label]) => h("div", {}, h("h4", {}, `${label}（${(buckets[key] || []).length}）`),
      h("p", { class: "muted" }, (buckets[key] || []).map((e) => `${e.task} ${rsiScore(e.ok, e.n, e.timeout, e.invalid_output)}`).join("，") || "–"))));
}

// ---------------------------------------------------------------- router

const routes = [
  [/^#\/resources$/, resourcesPage, "resources"],
  [/^#\/data$/, dataPage, "data"],
  [/^#\/runs$/, runsPage, "runs"],
  [/^#\/runs\/([\w-]+)$/, runDetailPage, "runs"],
  [/^#\/evaluations$/, evaluationsPage, "evaluations"],
  [/^#\/evaluations\/([\w-]+)$/, evaluationDetailPage, "evaluations"],
  [/^#\/devices$/, devicesPage, "devices"],
  [/^#\/devices\/([\w.-]+)$/, deviceDetailPage, "devices"],
  [/^#\/rsi$/, rsiPage, "rsi"],
  [/^#\/rsi\/([\w-]+)$/, rsiDetailPage, "rsi"],
  [/^#\/episodes\/([\w-]+)$/, episodePage, null],
];

async function route() {
  routeToken += 1;
  clearInterval(pollTimer);
  const hash = location.hash || "#/resources";
  for (const [pattern, page, nav] of routes) {
    const match = hash.match(pattern);
    if (!match) continue;
    if (nav) document.querySelectorAll("[data-nav]").forEach((a) => a.classList.toggle("active", a.dataset.nav === nav));
    view.replaceChildren(h("p", { class: "muted" }, "加载中…"));
    try { await page(...match.slice(1)); } catch (error) { showError(error); }
    return;
  }
  location.hash = "#/resources";
}

window.addEventListener("hashchange", route);
route();
