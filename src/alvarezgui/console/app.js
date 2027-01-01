// AlvarezGUI console. All dynamic text goes through textContent (h()), never innerHTML.
// Exception: the guide dialog parses repository Markdown (raw HTML escaped) with DOMParser.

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
  PAUSED: ["warning", "已暂停"], DIAGNOSING: ["running", "自动诊断中"], DIAGNOSED: ["", "待录制"], RECORDING: ["running", "录制中"], RECORDED: ["warning", "待构建"],
  REVIEWING: ["running", "自动质量审核"], REVIEWED: ["warning", "待构建"],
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

// Plain cells share a single-line preview. A column can supply a richer, lazily built detail.
// Rendered controls are left intact: never put an input, link or another button inside a button.
function cellPreview(label, value, detail, rowAction) {
  if (value == null || value === "" || value === "–" || value === "—") return "–";
  const button = h("button", { type: "button", class: "cell-preview", "aria-haspopup": rowAction ? null : "dialog",
    onclick: (event) => {
      event.stopPropagation();
      // Short values on navigable rows keep their normal action. Clipped text opens the full value.
      if (rowAction && button.scrollWidth <= button.clientWidth) { rowAction(); return; }
      const { content } = detailDialog(label, "单元格");
      const full = detail ? detail() : value;
      content.replaceChildren(full instanceof Node ? full : h("div", { class: "cell-text" }, full));
    } }, value);
  return button;
}

function tableCell(column, row, rowAction, first) {
  const value = column.render ? column.render(row) : row[column.key];
  const detail = column.detail && (() => column.detail(row));
  const label = !first && row.task ? `${column.label} · ${row.task}` : column.label;
  let cell = value;
  if (value instanceof HTMLImageElement) {
    cell = cellPreview(column.label, value, () => h("img", { class: "cell-image", src: value.src, alt: value.alt }));
  } else if (detail || !(value instanceof Node)) {
    if (!detail && rowAction && first) {
      cell = h("button", { type: "button", class: "cell-preview", title: value, onclick: rowAction }, value ?? "–");
    } else if (!detail && rowAction && column.num) {
      cell = value ?? "–";
    } else {
      cell = cellPreview(label, value, detail, detail ? null : rowAction);
    }
  }
  return h("td", { class: column.num ? "num" : "" }, cell);
}

// Keep the horizontal position through polling, scoped to this route and table instance.
const tableOffsets = new Map();

// `expand(row)` returns a full-width detail row, separate from the compact data cells.
function table(columns, rows, { onClick, expand, footer, key } = {}) {
  const node = h("table", {},
    h("thead", {}, h("tr", {}, columns.map((c) => h("th", { scope: "col", class: c.num ? "num" : "" }, c.label)))),
    h("tbody", {}, rows.length
      ? rows.map((row) => {
        const detail = expand?.(row);
        const rowAction = onClick && (() => onClick(row));
        return [h("tr", { class: rowAction ? "clickable" : "", onclick: rowAction && ((event) => {
          if (!event.target.closest("a, button, input, select, textarea, summary")) rowAction();
        }) }, columns.map((c, index) => tableCell(c, row, rowAction, index === 0))),
        detail ? h("tr", { class: "expanded" }, h("td", { colSpan: columns.length }, detail)) : null];
      })
      : h("tr", {}, h("td", { colSpan: columns.length, class: "muted" }, "暂无数据"))),
    footer ? h("tfoot", {}, h("tr", {}, h("td", { colSpan: columns.length }, footer))) : null);
  const scroll = h("div", { class: "table-scroll" }, node);
  const id = key ?? columns.map(c => c.label).join("|");
  scroll.addEventListener("scroll", () => {
    if (scroll.isConnected) tableOffsets.set(id, scroll.scrollLeft);
  });
  if (tableOffsets.get(id)) requestAnimationFrame(() => {
    if (scroll.isConnected) scroll.scrollLeft = tableOffsets.get(id) || 0;
  });
  return scroll;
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
function lineChart(title, points, { format = (v) => fmt.num(v, 4), xLabel = "step", empty = "暂无数据" } = {}) {
  const width = 360, height = 180, pad = { l: 46, r: 12, t: 8, b: 22 };
  const wrap = h("div", { class: "card chart" });
  const last = points.length ? points[points.length - 1] : null;
  wrap.append(h("div", { class: "row" }, h("div", { class: "title" }, title), h("div", { class: "spacer" }),
    last ? h("div", { class: "last" }, `最新 ${format(last[1])}`) : null));
  if (!points.length) { wrap.append(h("div", { class: "muted" }, empty)); return wrap; }
  const xs = points.map((p) => p[0]), ys = points.map((p) => p[1]);
  let [x0, x1] = [Math.min(...xs), Math.max(...xs)];
  let [y0, y1] = [Math.min(...ys), Math.max(...ys)];
  if (x0 === x1) {
    x0 -= 1; x1 += 1;
    if (xLabel === "round") x0 = Math.max(0, x0);
  }
  if (y0 === y1) { const d = Math.abs(y0) * 0.1 || 1; y0 -= d; y1 += d; }
  // Leave room for high-precision labels without shrinking ordinary charts.
  pad.l = Math.max(pad.l, 10 + 7 * Math.max(format(y0).length, format(y1).length));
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
  if (!action || !["tap", "swipe", "long_press", "double_click", "right_click", "scroll"].includes(action.type)) return null;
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
    case "tap": case "double_click": case "right_click": return `${action.type} (${action.x}, ${action.y})`;
    case "hotkey": return action.keys.join(" + ");
    case "scroll": return `scroll (${action.x}, ${action.y}) ${action.dy}`;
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
      modelTable(rows, byRun, { noun: title }));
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
    return name ? cellPreview("Checkpoint", name, () => m.checkpoint_uri || name) : h("span", { class: "muted" }, "无 checkpoint");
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
    { label: "版本", render: (m) => h("div", { class: "row model-version" }, cellPreview("版本", m.version),
      m.adapter ? h("span", { class: "badge warning", title: ADAPTER_HINT }, "LoRA adapter") : null,
      grouped && !isCheckpoint(m) ? h("span", { class: "badge good" }, "正式模型") : null) },
    { label: "基础模型", render: (m) => m.base_model || "–" },
    { label: "来源", render: (m) => (m.run_id ? h("a", { href: `#/runs/${m.run_id}`, title: m.run_id }, `实验 ${fmt.short(m.run_id)}`)
      : m.metrics?.merged_from ? `合并自 ${m.metrics.merged_from}` : "导入") },
    { label: "注册状态", render: (m) => modelBadge(m.status) },
    { label: "H800", detail: m => m.h800_error || m.h800_endpoint || (m.h800_requested_at ? "部署中" : "未上线"), render: (m) => {
      // Only public deployments appear here, never experimental services.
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
      // Full checkpoints are served on demand. LoRA adapters must be merged before evaluation.
      if (m.status !== "RETIRED" && !grouped) {
        const deployed = Boolean(m.h800_requested_at);
        buttons.push(actionButton(
          deployed ? "下线 H800" : "上线到 H800",
          deployed ? `下线 ${m.version} 的公共服务？正在使用它的交互和录制会中断，不影响独立的评测和 RL。`
            : `在 H800 上常驻 ${m.version}？公共服务会持续占用 GPU，供交互和明确选用它的录制使用。评测和 RL 将另行分配资源。`,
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
  if (!grouped) return table(columns, models, { key: `models:${noun}` });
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
    table(cols, rows, { key: `models:${key}` }));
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
  if (role === "docker" && backend === "emulator") return "Android Emulator";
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

// Pool counts include booting sandboxes and paused inference guests, unlike DB leases.
// Waiting requests do not consume additional capacity and are not a segment of the bar.
const POOL_STATES = [
  ["active", "在用", "已分配，含任务初始化和推理暂停"],
  ["warm", "热备", "已就绪并暂停，等待分配"],
  ["starting", "启动中", "正在创建并等待服务就绪"],
  ["retiring", "回收中", "等待容器删除确认"],
  ["cold", "未创建", "当前容量中尚未创建的名额"],
];

function emulatorPoolCard(node) {
  const p = node.resources.emulator_pool;
  if (node.resources.runtime_backend !== "emulator" || !p) return null;
  const keys = ["capacity", "waiting", ...POOL_STATES.map(([key]) => key)];
  const valid = keys.every(k => Number.isSafeInteger(p[k]) && p[k] >= 0) && p.capacity > 0;
  const online = node.status === "READY";
  const target = node.capacity.sandboxes;
  const draining = valid && p.active + p.warm + p.starting + p.retiring > p.capacity;
  const caption = !online ? "节点失联 · 上次心跳" : !valid ? "心跳数据不完整"
    : target != null && target !== p.capacity ? `目标 ${target} · 待心跳确认`
    : draining ? "缩容排空中" : null;
  const title = `弹性设备池 · ${node.node_id}`;
  return h("section", { class: `emulator-pool${online ? "" : " stale"}`, "aria-label": title },
    h("div", { class: "pool-heading" }, h("strong", {}, title),
      valid && h("span", {}, `容量 ${p.capacity}`),
      valid && h("span", { class: p.waiting ? "pool-notice" : "secondary" }, `等待分配 ${p.waiting}`),
      caption && h("span", { class: "pool-notice" }, caption)),
    valid && h("div", { class: "pool-bar", "aria-hidden": "true" }, POOL_STATES.map(([key]) =>
      p[key] > 0 && h("span", { class: `pool-${key}`, style: `flex:${p[key]}` }))),
    valid && h("div", { class: "pool-legend" }, POOL_STATES.map(([key, label, hint]) =>
      h("span", { class: `pool-${key}`, title: hint }, label, h("b", {}, p[key])))));
}

const GPU_POOL_SIZES = [1, 2, 4, 8];

function poolTotals(counts) {
  const pods = GPU_POOL_SIZES.reduce((n, size) => n + counts[`pool_${size}g`], 0);
  const cards = GPU_POOL_SIZES.reduce((n, size) => n + size * counts[`pool_${size}g`], 0);
  return `${pods} 个 Pod · ${cards} 张 H800`;
}

function editGpuPool(node, refresh) {
  // Keep editing outside the nodes table: a five-second refresh must not discard pending changes.
  const dialog = h('dialog', { class: 'card upload-dialog', 'aria-label': '设置 H800 Pod 池' });
  const summary = h('strong', { 'aria-live': 'polite' });
  const message = h('p', { class: 'error-text', role: 'alert' });
  const submit = h('button', { class: 'primary', type: 'submit' }, '保存设置');
  const cancel = h('button', { type: 'button', onclick: () => dialog.close() }, '取消');
  const inputs = GPU_POOL_SIZES.map(size => {
    const key = `pool_${size}g`;
    return h('input', { type: 'number', name: key, min: 0, max: node.capacity[`max_${key}`],
      step: 1, required: true, value: node.capacity[key] });
  });
  const values = () => Object.fromEntries(inputs.map(el => [el.name, el.valueAsNumber]));
  function update() {
    const valid = inputs.every(el => el.validity.valid);
    summary.textContent = valid ? `目标：${poolTotals(values())}` : '请输入范围内的整数';
    submit.disabled = !valid || inputs.every(el => el.valueAsNumber === node.capacity[el.name]);
  }
  const form = h('form', { oninput: update }, h('h3', {}, '设置 H800 Pod 池'),
    h('p', { class: 'secondary' }, `${node.node_id} · ${node.resources.cluster}。按每个 Pod 的卡数设置数量，空闲时也会占用 GPU。`),
    h('div', { class: 'gpu-pool-inputs' }, inputs.map((input, i) => h('label', {},
      `${GPU_POOL_SIZES[i]} 卡 Pod 数（0–${input.max}）`, input))),
    summary, h('p', { class: 'secondary' }, '全部设为 0 关闭池。缩容时先释放空闲 Pod，在用 Pod 等任务结束再释放。设置随节点切换集群。'),
    message, h('div', { class: 'row' }, h('button', { type: 'button', onclick: () => {
      inputs.forEach(el => { el.value = 0; }); update();
    } }, '全部清零'), h('div', { class: 'spacer' }), cancel, submit));
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (submit.disabled) return;
    const counts = values();
    submit.disabled = true;
    try {
      await api(`/api/v1/nodes/${encodeURIComponent(node.node_id)}/limits`, {
        method: 'PUT', body: JSON.stringify(counts) });
      dialog.close();
      refresh?.();
    } catch (error) { message.textContent = `保存失败：${error.message}`; update(); }
  });
  dialog.append(form);
  dialog.addEventListener('close', () => dialog.remove());
  document.body.append(dialog);
  update();
  dialog.showModal();
}

function gpuPoolCard(node, refresh) {
  if (node.resources.accelerator !== 'h800' || !GPU_POOL_SIZES.every(size =>
    Number.isInteger(node.capacity[`max_pool_${size}g`]))) return null;
  const slots = Object.values(node.resources.pod_pool || {});
  const count = state => slots.filter(s => s.state === state).length;
  const pending = GPU_POOL_SIZES.some(size => slots.filter(s => s.cards === size && !s.draining).length !== node.capacity[`pool_${size}g`]);
  const draining = slots.filter(s => s.draining).length;
  const stale = node.status !== 'READY';
  const caption = stale ? '节点失联 · 上次心跳' : node.resources.pod_pool_error ? '同步失败 · 等待重试'
    : pending ? '等待调度器同步' : draining ? `${draining} 个在用 Pod 待释放` : null;
  const sizes = GPU_POOL_SIZES.filter(size => node.capacity[`pool_${size}g`] > 0)
    .map(size => `${size} 卡 × ${node.capacity[`pool_${size}g`]}`).join(' · ');
  return h('section', { class: `emulator-pool${stale ? ' stale' : ''}`, 'aria-label': 'H800 Pod 池' },
    h('div', { class: 'pool-heading' }, h('strong', {}, `H800 Pod 池 · ${node.resources.cluster}`),
      h('span', {}, `目标 ${poolTotals(node.capacity)}`),
      h('button', { class: 'primary', onclick: () => editGpuPool(node, refresh) }, '设置池大小')),
    h('div', { class: 'pool-legend' }, h('span', { class: 'pool-warm' }, '空闲', h('b', {}, count('idle'))),
      h('span', { class: 'pool-active' }, '在用', h('b', {}, count('busy'))),
      h('span', { class: 'pool-starting' }, '启动中', h('b', {}, count('starting'))),
      h('small', { class: 'secondary' }, sizes || '未启用'), caption && h('small', { class: 'pool-notice' }, caption)));
}

// `refresh` re-renders with the expanded nodes' sandboxes, which are fetched only once a node is opened.
function nodesTable(nodes, sandboxes = [], refresh = null) {
  const columns = [
    { label: "节点", render: n => [n.node_id, n.address].filter(Boolean).join("\n") },
    { label: "角色", render: (n) => nodeRoleLabel(n.role, n.resources.runtime_backend) },
    { label: "状态", render: (n) => badge(n.status) },
    { label: "资源", render: n => {
      const r = n.resources;
      return n.role === "gpu" ? r.gpus?.map(g => `${g.name} ${g.utilization_percent}%`).join(" · ") || "未上报 GPU"
        : `CPU ${r.cpu_count} 核 · 可用内存 ${fmt.bytes(r.memory_available_bytes)}`;
    }, detail: n => n.role === "gpu" ? gpuCell(n.resources) : hostCell(n.resources) },
    { label: "Sandbox", render: (n) => (n.role === "gpu" ? (n.resources.active_run || "空闲") : h("button", { class: "link-count", title: "点击查看该节点已启动的 sandbox", onclick: (event) => {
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
  const nodeTable = (rows, key) => table(columns, rows, {
    key: `nodes:${key}`,
    expand: n => !nodeUi.expanded.has(n.node_id) ? null
      : nodeUi.errors.has(n.node_id) ? h("div", { class: "error-text" }, `加载 sandbox 失败：${nodeUi.errors.get(n.node_id)}`)
      : sandboxTable(sandboxes.filter(s => s.node_id === n.node_id)),
  });
  if (!nodes.length) return nodeTable(nodes);
  return h("div", {}, [...nodeGroups(nodes)].map(([key, rows]) => {
    const first = rows[0], runtime = first.resources.runtime_backend;
    const title = `${nodeRoleLabel(first.role, runtime)}${first.role === "gpu" && !runtime ? "" : ` · ${runtime || "unknown"}`}`;
    return h("details", { class: "node-group", open: nodeUi.groups.has(key), ontoggle: (event) => {
      if (event.currentTarget.open) nodeUi.groups.add(key); else nodeUi.groups.delete(key);
    } },
    h("summary", {}, `${title} · ${rows.length} 个节点 · ${rows.filter((n) => n.status === "READY").length} 在线`),
    rows.map(n => gpuPoolCard(n, refresh) || emulatorPoolCard(n)), nodeTable(rows, key));
  }));
}

const CONCURRENCY = { sandboxes: "Sandbox", training_runs: "训练", evaluations: "评测推理（每个模型一个 Pod）" };
const CEILING_PARTS = { platform: "平台", cpu: "CPU", memory: "内存", network: "网络地址" };

// Why the ceiling is what it is, so the user knows what raising it would take.
function ceilingReason(node, key) {
  const parts = node.resources.sandbox_ceiling;
  if (key === "sandboxes" && parts) {
    const known = Object.entries(parts).filter(([, v]) => v !== null && v !== undefined);
    const labels = node.resources.emulator_pool ? { ...CEILING_PARTS, network: "设备池上限" } : CEILING_PARTS;
    const explicit = node.capacity.max_sandboxes > Math.min(...known.map(([, v]) => v));
    return `按每个 sandbox 的配额估算：${known.map(([k, v]) => `${labels[k] || k} ${v}`).join("、")}，${explicit ? "节点配置覆盖资源估算" : "取最小值"}`;
  }
  return "由节点启动参数设定（H800 为 launcher 的 --max-runs / --max-serving，队列配额无法读取）";
}

// H800 launcher with several kubeconfigs: the choice is stored like a limit and applied on its next heartbeat.
function clusterCell(node) {
  const r = node.resources, max = node.capacity.max_cluster;
  if (typeof max !== "number" || !r.clusters) return r.cluster || "–";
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
  return h("div", { class: "row" }, h("span", { class: "stepper" }, "集群", value),
    r.cluster_pending ? cellPreview("集群", `待切换到 ${r.cluster_pending}：等运行中的训练/评测结束`) : null);
}

function concurrencyCell(node) {
  const keys = Object.keys(CONCURRENCY).filter((key) => node.capacity[key] !== undefined);
  if (!keys.length) return h("span", { class: "muted" }, "–");
  return h("div", { class: "row" }, keys.map((key) => {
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
    { label: "Sandbox", render: (s) => [s.sandbox_id, s.node_id].filter(Boolean).join("\n") },
    { label: "VM 状态", render: (s) => h("div", {}, s.state, s.healthy === false ? h("span", { class: "error-text" }, " 不健康") : "") },
    { label: "任务", render: (s) => h("div", { class: "row" }, badge(s.task_status),
      h("a", { href: `#/episodes/${s.episode_id}`, title: s.episode_id }, "轨迹"),
      cellPreview("任务", `${s.task_type} · ${s.policy_version}\n${s.eval_id ? `评测 ${s.eval_id}` : s.run_id ? `训练 ${s.run_id}` : "手动任务"}`)) },
    { label: "步数", num: true, render: (s) => `${s.current_step} / ${s.max_steps}` },
    { label: "Lease 剩余", num: true, render: (s) => (s.lease_id ? `${s.lease_remaining_seconds}s` : "–") },
    { label: "", render: (s) => h("button", { class: "danger", onclick: async (event) => {
      event.stopPropagation();
      if (!confirm(`销毁 ${s.sandbox_id}？对应任务会被取消。`)) return;
      try { await api(`/api/v1/sandboxes/${encodeURIComponent(s.sandbox_id)}/destroy`, { method: "POST" }); } catch (e) { alert(e.message); }
    } }, "销毁") },
  ], rows, { key: `sandboxes:${rows[0]?.node_id}` });
}

// ---------------------------------------------------------------- training runs

const formatK3 = (v) => v !== 0 && Math.abs(v) < 0.000001 ? v.toExponential(2) : v.toFixed(6);
const METRIC_LABELS = {
  "rollout/k3": ["k3 · 采样与训练复算偏差（越低越好）", "round", formatK3],
  "rollout/reward_mean": ["每轮 reward 均值", "round"],
  "rollout/success_rate": ["每轮任务成功率", "round", fmt.pct],
  "rollout/invalid_output_rate": ["每轮非法输出率", "round", fmt.pct],
  "rollout/flat_set_rate": ["平铺记忆写入占比（按生成步）", "round", fmt.pct],
  "rollout/reward_std": ["每轮 reward 标准差", "round"],
  "rollout/mean_steps": ["每轮平均步数", "round"],
  "rollout/zero_variance_groups": ["零方差组数（终局 reward 相同）", "round"],
  "rollout/adjacent_repeat_rate": ["相邻相同动作比例", "round", fmt.pct],
  "rollout/stuck_episode_rate": ["含无进展重复动作的轨迹比例", "round", fmt.pct],
  "rollout/entropy": ["每轮采样熵 nats/token（按采样 temperature / top-k / top-p）", "round", (v) => fmt.num(v, 3)],
  "train/loss": ["Loss（样本步）", "样本步"],
  "train/loss_smooth": ["平滑 Loss（最近 50 个样本）", "样本步"],
  "train/grad_norm": ["梯度范数（裁剪前）", "样本步"],
  "train/grad_clip_rate": ["梯度裁剪触发率（累计）", "样本步", v => `${(100 * v).toFixed(1)}%`],
  "train/samples_per_second": ["训练吞吐量（样本/秒）", "样本步", v => fmt.num(v, 2)],
  "train/eta_seconds": ["预计剩余训练时间", "样本步", v => v < 60 ? `${Math.max(0, Math.round(v))} 秒` : `${fmt.num(v / 60, 1)} 分`],
  "train/loss_bucket/basic": ["基础操作 Loss", "样本步"],
  "train/loss_bucket/standard": ["常规操作 Loss", "样本步"],
  "train/loss_bucket/hard": ["复杂操作 Loss", "样本步"],
  "train/loss_bucket/recovery": ["错误恢复 Loss", "样本步"],
  "train/loss_bucket/correction": ["接管纠错 Loss", "样本步"],
  "train/loss_source/new": ["新增示范 Loss", "样本步"],
  "train/loss_source/replay": ["历史回放 Loss", "样本步"],
  "gpu/sft_utilization_percent": ["GPU 平均利用率", "样本步", v => `${fmt.num(v, 1)}%`],
  "gpu/sft_memory_used_mib": ["GPU 总显存占用（GiB）", "样本步", v => fmt.num(v / 1024, 2)],
  "train/entropy": ["策略熵 nats/token（样本步）", "样本步", (v) => fmt.num(v, 3)],
  "train/ratio": ["策略比 ratio（样本步，更新窗口内共享同一权重）", "样本步"],
  "train/clipped": ["clip 率（样本步，按更新窗口均值）", "样本步", (v) => `${(v * 100).toFixed(1)}%`],
  "train/advantage": ["advantage（样本步）", "样本步"],
  "train/learning_rate": ["学习率", "样本步", (v) => Number(v).toExponential(1)],
  "train/loss_weight": ["归一化 Loss 权重", "样本步"],
  "train/curriculum_stage": ["课程阶段", "样本步"],
  "train/optimizer_step": ["优化器更新次数", "样本步"],
  "train/progress": ["训练进度", "样本步", (v) => `${(100*v).toFixed(1)}%`],
  "gpu/utilization_percent": ["GPU 利用率 %", "秒", (v) => fmt.num(v, 0)],
  "gpu/memory_used_mib": ["显存 MiB", "秒", (v) => fmt.num(v, 0)],
};

const ALGORITHM_LABELS = { sft: "SFT", grpo: "GRPO", dapo: "DAPO", dr_grpo: "Dr. GRPO", gigpo: "GiGPO" };
function algorithmLabel(algorithm) {
  return ALGORITHM_LABELS[algorithm] || algorithm.toUpperCase();
}

// Config knobs each algorithm consumes; the form shows and submits only these.
const SHARED_KNOBS = ["learning_rate", "epochs", "gradient_accumulation", "max_grad_norm", "batch_size", "cache_preprocessed", "gradient_checkpointing", "checkpoint_every", "eval_trials", "seed"];
// Policy-algorithm components (training_agent.ALGORITHM_PRESETS); blank keeps the algorithm's preset.
const COMPONENT_KNOBS = ["advantage_std", "drop_zero_variance_groups", "clip_epsilon_high", "overlong", "overlong_penalty",
  "loss_normalization", "loss_normalization_constant", "step_advantage_omega", "step_advantage_gamma", "invalid_output_reward",
  "stuck_penalty"];
const ALGORITHM_KNOBS = {
  // RL inherits output_format from the sampling checkpoint and keeps rollout order; neither is a free RL knob.
  sft: ["finetuning_method", "output_format", "shuffle", "train_merger_mlp", ...SHARED_KNOBS, "resume_every_updates"],
  grpo: ["finetuning_method", "max_steps", "rounds", "tasks_per_round", "group_size", "adaptive_group_size", "mixed_group_resamples", "temperature", "route_replay", "clip_epsilon", ...SHARED_KNOBS, ...COMPONENT_KNOBS],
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

const recipePath = "/api/v1/training/recipes";
// Keep runs and rounds accessible during a rolling upgrade or a recipe service outage.
async function loadRecipes() {
  try { return await api(recipePath); }
  catch (error) { return null; }
}
const recipeRef = ({ name, version }) => ({ name, version });
const recipeLabel = r => `${r.name} v${r.version}`;
function recipeOption(r) {
  const c = r.config;
  const sampling = c.sft_plan?.sampling || "original";
  return h("option", { value: recipeLabel(r) }, `${recipeLabel(r)} · ${c.epochs} epoch · ${c.learning_rate} · ${c.sft_plan?.schedule || "constant"} / ${sampling === "adaptive" ? "自适应课程" : sampling}`);
}

async function runsPage() {
  const [catalog, recipes] = await Promise.all([api("/api/v1/catalog"), loadRecipes()]);
  const list = h("div", { class: "card" });
  const form = runForm(catalog, recipes || []);
  view.replaceChildren(
    pageHeading("TRAINING LAB / 03", "训练实验"),
    ...(recipes ? [] : [h("p", { class: "error-text" }, "训练配方暂不可用，请刷新后重试。")]),
    form,
    h("h3", {}, "实验列表"),
    list,
  );
  if (pendingRecipe) { form.load(pendingRecipe); pendingRecipe = null; }
  await poll(async () => {
    const runs = await api("/api/v1/training/runs");
    list.replaceChildren(table([
      { label: "实验", render: (r) => h("a", { href: `#/runs/${r.run_id}`, title: r.run_id }, r.run_id) },
      { label: "算法", render: (r) => algorithmLabel(r.algorithm) },
      { label: "Runtime", render: (r) => r.runtime_backend || "unknown" },
      { label: "基础模型", key: "base_model" },
      { label: "数据", render: runData },
      { label: "状态", render: (r) => badge(r.status) },
      { label: "reward 均值", num: true, render: (r) => r.algorithm === "sft" ? "–" : fmt.num(r.metrics["rollout/reward_mean"]) },
      { label: "产出模型", render: (r) => r.metrics.model_version || "–" },
      { label: "创建时间", render: (r) => fmt.time(r.created_at) },
      { label: "", render: (r) => runActions(r) },
    ], runs, { onClick: r => { location.hash = `#/runs/${r.run_id}`; } }));
  }, 5000);
}

function runData(run) {
  return run.dataset_version || run.config.train_set || (run.config.tasks || []).map((t) => t.app_image).join(", ");
}

function taskSetLabel(set) {
  return `${set.label}（${set.tasks.length} 题）`;
}

// An evaluation's tasks, short: the task set's name when they are exactly one set, else the first few and a count.
// The full list is also available as the hover title outside tables.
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
  return h("span", { title: full }, text);
}

function field(label, input, hint) {
  return h("label", {}, label, input, hint ? h("span", { class: "hint" }, hint) : null);
}

function runtimeLabel(backend) {
  return {
    firecracker: "Firecracker · Android microVM",
    emulator: "Emulator · 设备题",
    mixed: "Firecracker + Emulator",
    osworld: "Docker · OSWorld desktop",
  }[backend] || backend;
}

const SFT_ROLES = { new_demo: "新增示范", new_correction: "接管纠错", replay: "普通回放", protected_replay: "保护回放" };
const SFT_BUCKETS = { basic: "基础", standard: "常规", hard: "复杂", recovery: "恢复", correction: "纠错" };

function planReport(plan) {
  const buckets = Object.keys(SFT_BUCKETS);
  return h("div", { class: "plan-report" },
    h("p", {}, `曝光 ${plan.samples} 次 · ${plan.updates} 次更新（预热 ${plan.warmup_updates}） · ` +
      `任务 ${plan.tasks}/${plan.total_tasks} · 采到 ${plan.unique} 行 · 未采 ${plan.missed} 行 · 单行最多 ${plan.max_exposure} 次`),
    h("p", { class: "hint" }, "可用行：", buckets.map(k => `${SFT_BUCKETS[k]} ${plan.capacities[k]}`).join(" / "),
      ` · 仅动作 ${plan.action_only} · 非默认权重 ${plan.weighted_rows}`),
    plan.explicit_buckets != null ? h("p", { class: "hint" }, `显式分类 ${plan.explicit_buckets} 行 · 按轨迹长度分档 ${plan.unique + plan.missed - plan.explicit_buckets} 行`) : null,
    plan.missed ? h("p", { class: "error-text" }, "本计划未覆盖所有训练行，请确认采样比例。") : null,
    lineChart("计划学习率", plan.curve, { xLabel: "更新", format: n => Number(n).toExponential(2) }),
    h("p", { class: "hint" }, "各类显示实际曝光次数 / 阶段内加权占比，不是梯度实测值。"),
    table([{ key: "stage", label: "阶段" }, { key: "updates", label: "更新" }, { key: "samples", label: "曝光" },
      ...(plan.stages[0]?.unique == null ? [] : [{ key: "unique", label: "独立行" }, { key: "tasks", label: "任务" },
        { key: "action_only", label: "仅动作曝光" }]),
      ...buckets.map(k => ({ label: SFT_BUCKETS[k], render: s => `${s.counts[k] || 0} / ${((s.contributions[k] || 0)*100).toFixed(1)}%` }))], plan.stages),
    h("p", { class: "hint mono" }, `计划摘要 ${plan.sha256}`));
}

// Keep the optional RSI recommendation distinct from the runner's default strategy.
const RSI_DEFAULT_TRAINING = {
  finetuning_method: "lora", train_merger_mlp: true, output_format: "android-tool-v7",
  learning_rate: 2e-5, epochs: 1, batch_size: 1, gradient_accumulation: 32, max_grad_norm: null,
  cache_preprocessed: true, gradient_checkpointing: true, shuffle: true, seed: 0,
  checkpoint_every: null, resume_every_updates: 10, sft_plan: null,
};
function rsiAdaptiveConfig() {
  return { ...RSI_DEFAULT_TRAINING, max_grad_norm: 1, sft_plan: {
    schedule: "cosine", warmup_ratio: .05, min_lr_ratio: .1, sampling: "adaptive", cover_all: true,
    stages: [[40,1.5,1.3,.7,1,1], [40,1,1,1,1.2,1.5], [20,.6,.8,1.4,1.5,2]].map(([percent,basic,standard,hard,recovery,correction]) =>
      ({ percent, multipliers: { basic, standard, hard, recovery, correction } })),
  } };
}
function rsiCompatible(c) {
  return c.finetuning_method === "lora" && c.train_merger_mlp && c.output_format === "android-tool-v7";
}
function settingsGroup(title, ...fields) {
  return h("section", { class: "settings-group" }, h("h3", {}, title), h("div", { class: "form" }, fields));
}

function sftPlanEditor(supportsAdaptive, recipeOnly) {
  const select = options => h("select", {}, options.map(([value, name]) => h("option", { value }, name)));
  const number = (value, min, max, step = 1) => h("input", { type: "number", min, max, value, step, required: value !== "" });
  const schedule = select([["constant", "恒定"], ["linear", "线性衰减"], ["cosine", "余弦衰减"], ["staged", "分阶段倍率"]]);
  const sampling = select([["original", "原始分布"], ["task_balanced", "按任务均衡"], ["curriculum", "分阶段课程（固定比例）"], ["adaptive", "自适应课程（倍率）"]]);
  // Static assets can update before the control-plane process restarts.
  sampling.querySelector('option[value="adaptive"]').disabled = !supportsAdaptive;
  const warmup = number(0, 0, 99.99, "any"), minimum = number(0, 0, 100, "any");
  const cap = number("", 1, 1000), weight = number("", 0.000001, 10, "any"), cover = yesNo(true);
  const list = h("div"), result = h("div");
  let stages = [], generation = 0;
  const invalidate = () => { generation++; result.replaceChildren(); };
  function addStage(s = {}) {
    const stage = { percent: number(s.percent ?? 100, 1, 100), factor: number(s.lr_factor ?? 1, .000001, 1, "any") };
    stage.mix = Object.fromEntries(Object.keys(SFT_BUCKETS).map(k => [k, number(s.mix?.[k] ?? (k === "standard" ? 100 : 0), 0, 100)]));
    stage.multipliers = Object.fromEntries(Object.keys(SFT_BUCKETS).map(k => [k, number(s.multipliers?.[k] ?? 1, .01, 100, "any")]));
    stages.push(stage);
  }
  const add = h("button", { type: "button", onclick: () => { addStage(); sync(); } }, "+ 添加阶段");
  const hint = h("p", { class: "hint" });
  const editor = h("div", {}, h("p", { class: "hint" }, "阶段按优化器更新划分，训练占比之和为 100%。优先使用逐行技能标签，未标记时按轨迹长度回退分档。"), hint, list, add);
  const preview = h("button", { type: "button" }, "预览训练计划");
  const preset = h("button", { type: "button", onclick: () => load({
    schedule: "cosine", warmup_ratio: .05, min_lr_ratio: .1, max_exposure: 5, sampling: "curriculum",
    stages: [[40,22,48,29,1], [40,14,40,44,2], [20,8,31,58,3]].map(([percent,basic,standard,hard,recovery]) =>
      ({ percent, mix: { basic, standard, hard, recovery, correction: 0 } })),
  }) }, "载入技能分层示例");
  const adaptivePreset = h("button", { type: "button", disabled: !supportsAdaptive,
    onclick: () => load(rsiAdaptiveConfig().sft_plan) }, "载入 RSI 自适应示例");
  const planTitle = h("summary");
  const root = h("details", { class: "wide sft-plan" }, planTitle,
    !recipeOnly ? h("div", { class: "row plan-presets" }, adaptivePreset, preset,
      h("span", { class: "hint" }, "示例只替换计划。固定分层示例要求有恢复样本。")) : null,
    h("div", { class: "form" }, field("学习率策略", schedule), field("预热占比 %", warmup, "填 0 关闭预热"),
      field("最低学习率 / 峰值 %", minimum)),
    h("div", { class: "form" }, field("采样策略", sampling, "非原始采样需开启打乱"),
      field("保证全部行至少一次", cover), field("单行最大曝光次数", cap, "留空不限"),
      field("纠错步相对权重", weight, "留空沿用数据值；没有纠错样本时必须留空")),
    editor, recipeOnly ? null : preview, result);
  function sync() {
    invalidate();
    const mixed = sampling.value === "curriculum", staged = schedule.value === "staged";
    const adaptive = sampling.value === "adaptive";
    planTitle.textContent = `SFT 训练计划 · ${schedule.selectedOptions[0].text} / ${sampling.selectedOptions[0].text}`;
    editor.hidden = !(mixed || staged || adaptive);
    hint.textContent = adaptive ? "各类填相对倍率（0.01–100），不必合计 100%。1× 为原始分布，空类别自动跳过。全覆盖且 1 epoch 时只调整顺序，每行恰好一次。"
      : mixed ? "各阶段的类别占比须合计 100%，空类别必须填 0。" : "";
    if (!root.hidden) {
      minimum.parentElement.hidden = minimum.disabled = !["cosine", "linear"].includes(schedule.value);
      cover.parentElement.hidden = cover.disabled = sampling.value === "original";
    }
    add.disabled = stages.length >= 12;
    list.replaceChildren(...stages.map((s, i) => h("div", { class: "stage-row" },
      h("strong", {}, `阶段 ${i+1}`), field("训练占比 %", s.percent), staged ? field("峰值倍率", s.factor) : null,
      adaptive ? Object.entries(s.multipliers).map(([k, input]) => field(`${SFT_BUCKETS[k]} ×`, input)) : null,
      mixed ? Object.entries(s.mix).map(([k, input]) => field(`${SFT_BUCKETS[k]} %`, input)) : null,
      h("button", { type: "button", disabled: stages.length === 1, onclick: () => { stages.splice(i, 1); sync(); } }, "移除"))));
    for (const node of list.querySelectorAll("input")) node.disabled = editor.hidden;
  }
  function load(cfg = {}) {
    cfg ||= {};
    schedule.value = cfg.schedule || "constant"; sampling.value = cfg.sampling || "original";
    warmup.value = (cfg.warmup_ratio || 0)*100; minimum.value = (cfg.min_lr_ratio || 0)*100;
    weight.value = cfg.correction_weight ?? ""; cap.value = cfg.max_exposure ?? ""; cover.value = String(cfg.cover_all ?? true);
    stages = [];
    if (cfg.stages?.length) cfg.stages.forEach(addStage);
    else for (const [percent, basic, standard, hard, lr_factor] of [[40,30,35,35,1],[40,15,35,50,.6],[20,10,20,70,.2]])
      addStage({ percent, lr_factor, mix: { basic, standard, hard } });
    sync();
  }
  function config() {
    if (root.hidden) return undefined;
    const options = { schedule: schedule.value, sampling: sampling.value, warmup_ratio: +warmup.value/100,
      min_lr_ratio: minimum.disabled ? 0 : +minimum.value/100, cover_all: cover.disabled || cover.value === "true",
      correction_weight: weight.value === "" ? null : +weight.value, max_exposure: cap.value === "" ? null : +cap.value,
      stages: editor.hidden ? [] : stages.map(s => ({ percent: +s.percent.value,
        lr_factor: schedule.value === "staged" ? +s.factor.value : 1,
        ...(sampling.value === "adaptive" ? { multipliers: Object.fromEntries(Object.entries(s.multipliers).map(([k, v]) => [k, +v.value])) } : {}),
        mix: sampling.value === "curriculum" ? Object.fromEntries(Object.entries(s.mix).map(([k, v]) => [k, +v.value])) : {} })) };
    if (options.schedule === "constant" && options.sampling === "original" && !options.warmup_ratio &&
        options.max_exposure === null && options.correction_weight === null) return undefined;
    return options;
  }
  load();
  schedule.onchange = sampling.onchange = sync;
  return { root, config, load, invalidate, show(on) {
    root.hidden = !on;
    for (const node of root.querySelectorAll("input,select")) node.disabled = !on;
    if (on) sync();
    else invalidate();
  }, bind(form, request) {
    form.addEventListener("input", invalidate);
    preview.onclick = async () => {
      if (!form.reportValidity()) return;
      const id = ++generation;
      result.replaceChildren("正在计算采样分布…");
      try {
        const plan = await api("/api/v1/training/preview", { method: "POST", body: JSON.stringify(request()) });
        if (id === generation) result.replaceChildren(planReport(plan));
      } catch (err) {
        if (id === generation) result.replaceChildren(h("p", { class: "error-text" }, err.message));
      }
    };
  } };
}

function samplingBudget(groups, size, refills, adaptive) {
  if (!Number.isInteger(groups) || groups < 1 || groups > 16 || !Number.isInteger(size) || size < 2 || size > 16
      || !Number.isInteger(refills) || refills < 0 || refills > 3) return "请填写有效的采样参数";
  const full = groups * size;
  const rules = adaptive
    ? `首轮 ${full} 条，后续每轮初采 ${groups * 2}–${full} 条。未见或成功率 (0, 80%] 每组 ${size} 条，零成功 ${Math.min(size, 4)} 条，超过 80% 采 2 条。`
    : `每轮初采 ${groups} 组 × ${size} 条 = ${full} 条。`;
  return rules + (refills ? `含补采每轮最多 ${full * (1 + refills)} 条。` : "") + "不含环境重试。";
}

function runForm(catalog, recipes, onRecipeSaved = null, memoryOnly = false) {
  const recipeOnly = !!onRecipeSaved;
  const supportsAdaptive = catalog.sft_sampling_modes?.includes("adaptive");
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
      h("option", { value: "thought-memory-action-v2" }, "thought-memory-action-v2（16 步 + 增量记忆）"),
      h("option", { value: "desktop-action-v1" }, "desktop-action-v1（OSWorld 桌面动作）"),
      h("option", { value: "android-tool-v7" }, "AndroidWorld V7 · 原生工具调用"),
      h("option", { value: "desktop-tool-v7" }, "OSWorld V7 · 原生工具调用"),
      h("option", { value: "android-transition-v6" }, "AndroidWorld V6 · 视觉历史与反馈"),
      h("option", { value: "desktop-transition-v6" }, "OSWorld V6 · 视觉历史与反馈"),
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
    eval_baseline: h("select", {}, h("option", { value: "" }, "仅评测新模型"),
      modelOptions(models, m => h("option", { value: m.version }, m.version))),
    eval_seed: h("input", { type: "number", min: 0, max: 2147483647, placeholder: "默认沿用训练 seed" }),
    eval_set: h("select", {}, evalSets.map((s) => h(
      "option", { value: s.name, selected: s.name === "android_world-eval" }, taskSetLabel(s)))),
    eval_step_budget: h("select", {},
      h("option", { value: "official", selected: true }, "官方步数（每题 10 × complexity）"),
      h("option", { value: "fixed" }, "固定步数（SFT 50 步，在线算法同 rollout）")),
    rounds: h("input", { type: "number", min: 1, max: 100, value: 20 }),
    tasks_per_round: h("input", { type: "number", min: 1, max: 16, value: 8 }),
    group_size: h("input", { type: "number", min: 2, max: 16, value: 8 }),
    adaptive_group_size: yesNo(false),
    mixed_group_resamples: h("input", { type: "number", min: 0, max: 3, value: 0 }),
    route_replay: yesNo(false),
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
  const planEditor = sftPlanEditor(supportsAdaptive, recipeOnly);
  const recipeSelect = h("select", {}, h("option", { value: "" }, "选择历史版本…"), recipes.map(recipeOption));
  const recipeName = h("input", { type: "text", maxlength: 80, placeholder: "例如 联合训练" });
  const recipeStatus = h("span", { class: "hint", role: "status" });
  const saveStatus = h("span", { class: "hint", role: "status" });
  const batchSummary = h("span", { class: "hint" });
  let loaded = null;
  function trainingKnobs() {
    const knobs = ALGORITHM_KNOBS[inputs.algorithm.value].filter((key) => !inputs[key].disabled).map((key) => {
      const input = inputs[key];
      if (input.tagName === "SELECT") {
        const v = input.value;
        return [key, v === "true" ? true : v === "false" ? false : v === "" && COMPONENT_KNOBS.includes(key) ? null : v];
      }
      return [key, input.type === "number" ? (input.value === "" ? null : Number(input.value)) : input.value];
    });
    const config = Object.fromEntries(knobs);
    if (!config.route_replay) delete config.route_replay; // Compatible with control planes predating R³.
    if (!config.adaptive_group_size) delete config.adaptive_group_size;
    return { ...config, sft_plan: planEditor.config() };
  }
  function recipeConfig() {
    const { eval_trials, ...config } = trainingKnobs();
    return { train_merger_mlp: false, ...config };
  }
  function currentRecipe() {
    return loaded && inputs.algorithm.value === "sft" && loaded.values === JSON.stringify(recipeConfig())
      ? loaded.ref : undefined;
  }
  function showRecipeStatus() {
    const batch = Number(inputs.batch_size.value) * Number(inputs.gradient_accumulation.value);
    batchSummary.textContent = batch ? `有效 batch ${batch}` : "";
    recipeStatus.textContent = !loaded ? "" : currentRecipe() ? `已关联 ${recipeLabel(loaded.ref)}`
      : "训练参数已修改，将按自定义配置提交；可另存为新版本。";
  }
  function associate(ref, values) {
    // Reuse the exact server snapshot: percent conversions may round, and sparse mixes
    // or an explicit constant plan need not have the editor's serialized shape.
    const saved = ref && recipes.find(r => r.name === ref.name && r.version === ref.version);
    loaded = saved ? { ref: recipeRef(saved), config: saved.config, values } : null;
    recipeSelect.value = ref ? recipeLabel(ref) : "";
    recipeName.value = ref?.name || "";
    showRecipeStatus();
  }
  function loadConfig(config, ref = null) {
    for (const [key, value] of Object.entries(config)) {
      if (inputs[key]) inputs[key].value = value == null ? "" : String(value);
    }
    planEditor.load(config.sft_plan);
    syncAlgorithm();
    associate(ref, JSON.stringify(recipeConfig()));
    saveStatus.textContent = "";
  }
  function recommend() {
    loadConfig(rsiAdaptiveConfig());
    recipeName.value = memoryOnly ? "记忆模型自适应续训" : "RSI自适应续训";
    planEditor.root.open = !recipeOnly;
    recipeStatus.textContent = "已填入 RSI 推荐参数和三阶段课程，尚未保存。";
  }
  const apply = h("button", { type: "button", onclick: () => {
    const r = recipes.find(item => recipeLabel(item) === recipeSelect.value);
    if (r) loadConfig(r.config, r);
    else associate(null);
  } }, "载入配方");
  const recommendButton = h("button", { type: "button", disabled: !supportsAdaptive, onclick: recommend },
    recipeOnly ? "恢复推荐参数" : "填入 RSI 推荐配置");
  const save = h("button", { type: "button", class: recipeOnly ? "primary" : "", onclick: async () => {
    const name = recipeName.value.trim();
    if (!name) { saveStatus.textContent = "请先输入配方名称。"; recipeName.focus(); return; }
    const config = recipeConfig();
    if (recipeOnly && !form.reportValidity()) return;
    if (recipeOnly && config.sft_plan?.correction_weight != null) {
      saveStatus.textContent = "请清空配方纠错权重，在 RSI 策略的「示范数量、教师与回放」中设置。";
      return;
    }
    if (recipeOnly && !rsiCompatible(config)) {
      saveStatus.textContent = "RSI 需要 LoRA、视觉 merger 和 android-tool-v7 协议。";
      return;
    }
    save.disabled = true;
    if (recipeOnly) form.inert = true;
    try {
      const r = await api(recipePath, { method: "POST", body: JSON.stringify({ name, config }) });
      recipes.unshift(r);
      recipeSelect.options.add(recipeOption(r), 1);
      associate(r, JSON.stringify(config));
      saveStatus.textContent = `已保存 ${recipeLabel(r)}，未创建实验。`;
      if (recipeOnly) onRecipeSaved(r);
    } catch (err) { saveStatus.textContent = `保存失败：${err.message}`; }
    finally {
      save.disabled = false;
      if (recipeOnly) {
        form.inert = false;
        form.dispatchEvent(new Event("recipe-settled", { bubbles: true }));
      }
    }
  } }, "保存为新版本");
  const recipePanel = h("section", { class: "recipe-controls" },
    h("div", { class: "row" }, field("SFT 训练配方", recipeSelect), apply, recommendButton),
    h("div", { class: "hint" }, recipeOnly ? "仅可载入兼容 RSI 的配方。" : supportsAdaptive ? "推荐配置会填入全部训练参数及课程，不改模型、数据集和评测。" : "当前控制面尚未启用自适应课程。"), recipeStatus);
  const savePanel = h("section", { class: "recipe-controls" }, h("div", { class: "row" },
    field("配方名称", recipeName), save, saveStatus),
    h("div", { class: "hint" }, "只保存训练参数和计划，同名追加版本。无需选择模型和数据集，不会启动训练。"));
  function requestBody() {
    const data = inputs.data.value;
    const backend = inputs.runtime_backend.value;
    const evaluate = Number(inputs.eval_trials.value) > 0;
    const recipe = currentRecipe();
    const body = {
      algorithm: inputs.algorithm.value,
      base_model: inputs.base_model.value,
      dataset_version: data.startsWith("ds:") ? data.slice(3) : null,
      environment_version: `android-${backend}-v1`,
      reward_version: "android-task-v1",
      runtime_backend: backend,
      config: { model_name: inputs.model_name.value.trim() || null, ...trainingKnobs(), ...(recipe && loaded.config), recipe,
        train_set: data.startsWith("set:") ? data.slice(4) : null, eval_set: inputs.eval_set.value,
        eval_baseline: evaluate && inputs.eval_baseline.value || null,
        eval_seed: evaluate && inputs.eval_seed.value !== "" ? Number(inputs.eval_seed.value) : null,
        eval_step_budget: inputs.eval_step_budget.value },
    };
    return body;
  }
  const budgetHint = h("div", { class: "wide hint", role: "status" });
  function updateBudget() {
    const selected = trainSets.find(s => inputs.data.value === `set:${s.name}`);
    budgetHint.hidden = inputs.adaptive_group_size.disabled || !selected;
    if (budgetHint.hidden) return;
    const groups = Math.min(selected.tasks.length, Number(inputs.tasks_per_round.value || selected.tasks.length));
    budgetHint.textContent = samplingBudget(groups, Number(inputs.group_size.value),
      Number(inputs.mixed_group_resamples.value), inputs.adaptive_group_size.value === "true");
  }
  const rollout = settingsGroup("在线采集",
    field("Runtime", inputs.runtime_backend, "仅用于训练采集，评测按题路由"),
    knob("rounds", "轮数", "每轮采集一批题目并更新策略"),
    knob("tasks_per_round", "每轮题目数", "按 seed 洗牌，遍历一轮后再重复"),
    knob("group_size", "每组 rollout 数 (group size)", "开启自适应后为每组初采上限"),
    knob("adaptive_group_size", "自适应采样", "按本实验历史成功率分配；AndroidWorld 同题型跨 seed 共享历史"),
    knob("mixed_group_resamples", "零方差组补采次数", "0 关闭；奖励全相同时按实际组大小补采"),
    budgetHint,
    knob("temperature", "采样 temperature", "训练采样温度，评测固定为 0"),
    knob("route_replay", "完整 MoE 路由回放（R³）", "实验功能，仅专属 SGLang 的 Qwen3.6 MoE；要求温度 1、微批量 1"),
    knob("max_steps", "每条 rollout 最大步数", "达到上限时按超长轨迹规则处理"),
    knob("clip_epsilon", "clip ε", "限制新旧策略概率比的更新幅度"), components);
  const evaluation = settingsGroup("训练后自动评测 · 不随配方保存",
    knob("eval_trials", "训练后每任务评测次数", "填 0 关闭本次实验的自动评测"),
    field("评测题目集", inputs.eval_set), field("评测步数上限", inputs.eval_step_budget),
    field("自动评测对照模型", inputs.eval_baseline, "可选，与新模型同场评测"),
    field("自动评测 seed", inputs.eval_seed, "留空沿用训练 seed"));
  const form = h("form", { class: "training-form", onsubmit: async (event) => {
    event.preventDefault();
    if (recipeOnly || event.submitter !== submit) return;
    const body = requestBody();
    submit.disabled = true;
    try {
      const run = await api("/api/v1/training/runs", { method: "POST", body: JSON.stringify(body), headers: { "Idempotency-Key": idempotencyKey() } });
      location.hash = `#/runs/${run.run_id}`;
    } catch (error) {
      message.replaceChildren(h("p", { class: "error-text" }, `创建失败：${error.message}`));
    } finally { submit.disabled = false; }
  } },
  recipeOnly ? null : settingsGroup("实验与数据 · 不随配方保存",
    field("算法", inputs.algorithm), field("模型产物名称", inputs.model_name, "可选，留空使用实验 ID"),
    field("基础模型", inputs.base_model, "合并版做 LoRA SFT 时续训原 adapter"),
    field("数据集", inputs.data, "SFT 使用离线轨迹；在线训练可选题目集")),
  recipePanel,
  settingsGroup("微调与输出",
    knob("finetuning_method", "微调方式", "合并版续训时，merger 设置需与原配方一致"),
    knob("train_merger_mlp", "全量训练视觉 merger", "LoRA 之外同时更新视觉投影层"),
    knob("output_format", "输出格式", "与训练数据一致；新 RSI 默认使用 android-tool-v7")),
  recipeOnly ? null : rollout,
  settingsGroup(["优化参数", batchSummary],
    knob("learning_rate", "学习率", "动态调度时作为峰值"), knob("epochs", "epochs", "每批数据训练几遍"),
    knob("batch_size", "micro-batch", "每次前向的样本数"), knob("gradient_accumulation", "梯度累积", "有效 batch = micro-batch × 梯度累积"),
    knob("max_grad_norm", "梯度范数裁剪阈值", "留空不裁剪"), knob("shuffle", "打乱训练样本"),
    knob("seed", "随机 seed", "控制训练抽样与打乱顺序")),
  planEditor.root,
  settingsGroup("显存与保存",
    knob("cache_preprocessed", "缓存预处理输入", "复用预处理结果，占用 CPU 内存"),
    knob("gradient_checkpointing", "梯度检查点", "以重新计算换取显存空间"),
    knob("resume_every_updates", "续训状态保存间隔", "每 N 次更新保存最新断点，留空只在 epoch 末保存"),
    knob("checkpoint_every", "checkpoint 保存间隔", "每 N 个 epoch 或在线轮留档，留空不定期留档。在线 RL 还会滚动保留最新 1 份权重")),
  savePanel,
  recipeOnly ? null : [evaluation, h("div", { class: "row run-submit" }, message, submit)]);
  planEditor.bind(form, requestBody);
  const syncEvaluation = () => {
    for (const input of [inputs.eval_baseline, inputs.eval_seed, inputs.eval_set, inputs.eval_step_budget]) {
      input.disabled = Number(inputs.eval_trials.value) <= 0;
      input.parentElement.hidden = input.disabled;
    }
  };
  inputs.eval_trials.addEventListener("input", syncEvaluation);
  // Enter in a recipe field must never submit a GPU experiment.
  form.addEventListener("keydown", event => {
    if (event.key === "Enter" && event.target.tagName === "INPUT" && !event.isComposing) event.preventDefault();
  });
  form.addEventListener("input", () => { saveStatus.textContent = ""; showRecipeStatus(); });
  form.addEventListener("change", showRecipeStatus);
  planEditor.root.addEventListener("click", showRecipeStatus);
  const syncAlgorithm = () => {
    const visible = new Set(ALGORITHM_KNOBS[inputs.algorithm.value]);
    if (inputs.finetuning_method.value !== "lora") visible.delete("train_merger_mlp");
    if (!inputs.data.value.startsWith("set:")) {
      visible.delete("route_replay");
      visible.delete("adaptive_group_size");
    }

    // Disabled controls skip validation, so a hidden knob can never block submit.
    for (const [key, label] of Object.entries(knobLabels)) label.hidden = inputs[key].disabled = !visible.has(key);
    const isSft = inputs.algorithm.value === "sft";
    rollout.hidden = isSft;
    recipePanel.hidden = savePanel.hidden = !isSft;
    planEditor.show(isSft);
    syncEvaluation();
    for (const [key, hint] of Object.entries(presetHints)) {
      const preset = PRESET_LABELS[key]?.[inputs.algorithm.value];
      hint.textContent = preset ? `当前算法默认：${preset}` : "";
    }
    onlineSets.disabled = inputs.algorithm.value === "sft";
    if (inputs.data.selectedOptions[0]?.parentElement.disabled) inputs.data.value = "";
    updateBudget();
  };
  for (const input of [inputs.group_size, inputs.tasks_per_round, inputs.mixed_group_resamples, inputs.adaptive_group_size]) {
    input.addEventListener("input", updateBudget);
  }
  function selectDatasetProtocol() {
    if (recipeOnly || inputs.algorithm.value !== "sft") return;
    const dataset = catalog.datasets.find(d => inputs.data.value === `ds:${d.dataset_version}`);
    if (dataset?.output_format && [...inputs.output_format.options].some(o => o.value === dataset.output_format)) {
      inputs.output_format.value = dataset.output_format;
      if (dataset.output_format === "desktop-tool-v7" && runtimeBackends.includes("osworld")) {
        inputs.runtime_backend.value = "osworld";
      } else if (dataset.output_format === "android-tool-v7" && inputs.runtime_backend.value === "osworld") {
        inputs.runtime_backend.value = runtimeBackends.find(b => b !== "osworld") || defaultBackend;
      }
    }
  }
  inputs.data.addEventListener("change", selectDatasetProtocol);
  inputs.algorithm.addEventListener("change", selectDatasetProtocol);
  inputs.algorithm.addEventListener("change", syncAlgorithm);
  inputs.finetuning_method.addEventListener("change", syncAlgorithm);
  inputs.data.addEventListener("change", syncAlgorithm);
  // Default the evaluation set to the pool's counterpart (android_world-train -> android_world-eval).
  inputs.data.addEventListener("change", () => {
    const name = inputs.data.value.startsWith("set:") ? inputs.data.value.slice(4) : null;
    const evalName = name === "android_world-docker-emulator-train" ? "android_world-eval" : name?.replace(/-train$/, "-eval");
    if ([...inputs.eval_set.options].some((option) => option.value === evalName)) inputs.eval_set.value = evalName;
  });
  if (recipeOnly) {
    inputs.algorithm.value = "sft";
    recommend();
    // New RSI recipes default to v2; a saved v1 recipe keeps its original format.
    for (const option of inputs.output_format.options) {
      option.disabled = option.value !== "android-tool-v7";
    }
    for (const input of [inputs.finetuning_method, inputs.train_merger_mlp]) {
      for (const option of input.options) option.disabled = !option.selected;
    }
    const editor = h("details", { class: "recipe-only" }, h("summary", {}, "新建 RSI 配方 · 自适应推荐配置"),
      h("p", { class: "hint" }, "已预填完整配置。保存后自动选中新版本；收起编辑器则继续使用上方所选配方。"), form);
    return editor;
  }
  syncAlgorithm();
  showRecipeStatus();
  const details = h("details", { class: "card" }, h("summary", {}, "新建训练实验"), h("div", { style: "margin-top:12px" }, form));
  details.load = (run) => {
    // Runs created before task sets stored a single task in config.tasks, used for training and evaluation.
    const legacy = (run.config.tasks || []).length === 1 ? run.config.tasks[0].app_image : null;
    const trainSet = run.config.train_set ?? legacy;
    const wanted = { algorithm: run.algorithm, base_model: run.base_model,
      data: run.dataset_version ? `ds:${run.dataset_version}` : trainSet && `set:${trainSet}`,
      runtime_backend: run.runtime_backend, route_replay: false, adaptive_group_size: false, ...run.config,
      eval_set: run.config.eval_set ?? legacy,
      eval_baseline: run.config.eval_baseline ?? "", eval_seed: run.config.eval_seed ?? "",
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
    planEditor.load(run.config.sft_plan);
    syncAlgorithm();
    associate(run.config.recipe, JSON.stringify(recipeConfig()));
    message.replaceChildren(h("p", { class: missing.length ? "error-text" : "muted" }, missing.length
      ? `已载入 ${fmt.short(run.run_id)} 的配置，以下项当前不可用，请重新选择：${missing.join("，")}`
      : `已载入 ${fmt.short(run.run_id)} 的配置，模型产物名称已清空`));
    details.open = true;
    details.scrollIntoView({ behavior: "smooth" });
  };
  return details;
}

function samplingPanel(run, series, active) {
  if (run.algorithm === "sft" || run.dataset_version) return null;
  const adaptive = run.config.adaptive_group_size;
  const slots = series["sampling/slots"];
  if (!slots?.length && !(adaptive && active)) return null;
  const header = h("h3", {}, `采样效率 · ${adaptive ? "自适应" : "固定组大小"}`);
  if (!slots?.length) return [header, h("div", { class: "card muted" }, "等待首轮采集和训练样本筛选完成…")];
  // Join by round rather than array index: e.g. a round with no model steps has no step rate.
  const rows = new Map(slots.map(([round, count]) => [round, { round, slots: count }]));
  for (const [name, points] of Object.entries(series)) {
    if (!name.startsWith("sampling/")) continue;
    for (const [round, value] of points) {
      if (rows.has(round)) rows.get(round)[name.slice(9)] = value;
    }
  }
  const percent = value => value == null ? "–" : `${(100 * value).toFixed(1)}%`;
  return [header, h("div", { class: "card" },
    table([
      { label: "轮次", key: "round", num: true },
      { label: "固定初采预算", key: "fixed_budget", num: true },
      { label: "实际采样", key: "slots", num: true },
      { label: "尝试总数", key: "attempts", num: true },
      { label: "节省率", render: r => percent(r.savings), num: true },
      { label: "平均组大小", render: r => fmt.num(r.mean_group_size), num: true },
      { label: "有效组占比", render: r => percent(r.mixed_group_rate), num: true },
      { label: "入训步数", key: "train_rows", num: true },
      { label: "入训步占比", render: r => percent(r.train_step_rate), num: true },
      { label: "入训步 / 尝试", render: r => fmt.num(r.rows_per_attempt), num: true },
    ], [...rows.values()].reverse(), { key: `sampling:${run.run_id}` }),
    h("p", { class: "hint" }, "实际采样含补采，尝试总数另含环境重试。节省率相对固定初采预算，负值表示超出预算。有效组指有不同非负得分的组；入训步占比按每条轨迹最后一次尝试的模型步计算。"))];
}

function k3Chart(run, points, active) {
  if (run.algorithm === "sft") return null;
  const [title, xLabel, format] = METRIC_LABELS["rollout/k3"];
  if (!points?.length) {
    // Older runs may have saved only their final aggregate, with no reliable round index.
    const last = run.metrics?.parity_k3;
    if (Number.isFinite(last)) return h("div", { class: "card chart" },
      h("div", { class: "title" }, title), h("div", { class: "last" }, `最终 ${format(last)}`));
    if (!active || run.dataset_version || run.config.temperature !== 1) return null;
  }
  const chart = lineChart(title, points || [], { xLabel, format, empty: "等待首轮 old logprob 复算结果…" });
  chart.append(h("div", { class: "hint" }, "每轮复算后更新 · 仅统计与采样端对齐的 Token，不是 PPO 更新幅度"));
  return chart;
}

function sftMonitorNote(run, series) {
  if (run.algorithm !== 'sft' || !series['train/loss']?.length) return null;
  const notes = [];
  if (!series['train/loss_smooth']) notes.push('旧版训练未采集扩展指标，不补算历史数据。');
  else {
    notes.push('分组 Loss 去除样本权重，按实际训练顺序展示；只显示有样本的分组。');
    if (!series['train/loss_source/new'] && !series['train/loss_source/replay'])
      notes.push('暂无可核对的新增 / 回放来源。');
    if (!series['gpu/sft_utilization_percent'] || !series['gpu/sft_memory_used_mib'])
      notes.push('GPU 采样尚未到达或设备未提供完整读数。');
    if (series['train/eta_seconds']) notes.push('剩余时间按近期吞吐估算，不含合并与评测。');
  }
  if (run.config.max_grad_norm == null) notes.push('未启用梯度裁剪，不统计触发率。');
  return h('p', {class:'hint'}, notes.join(' '));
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
    const k3 = k3Chart(run, series["rollout/k3"], active);
    const names = Object.keys(METRIC_LABELS).filter((name) => name !== "rollout/k3" && series[name]);
    const extra = Object.keys(series).filter((name) => !METRIC_LABELS[name] && !name.startsWith("sampling/"));
    root.replaceChildren(
      h("div", { class: "row" }, h("h2", {}, `${algorithmLabel(run.algorithm)} 实验 ${fmt.short(run.run_id)}`), badge(run.status), h("div", { class: "spacer" }),
        runActions(run, "#/runs")),
      h("div", { class: "card" }, h("dl", { class: "kv" },
        h("dt", {}, "基础模型"), h("dd", {}, run.base_model),
        h("dt", {}, "Runtime"), h("dd", {}, run.runtime_backend || "unknown"),
        h("dt", {}, "数据"), h("dd", {}, runData(run) || "–"),
        run.config.recipe ? [h("dt", {}, "训练配方"), h("dd", {}, recipeLabel(run.config.recipe))] : null,
        run.config.eval_baseline && run.config.eval_trials > 0 ? [h("dt", {}, "评测对照"), h("dd", {}, run.config.eval_baseline)] : null,
        h("dt", {}, "评测题目"), h("dd", {}, evalTaskList(run.config, open)),
        h("dt", {}, "配置"), h("dd", {}, h("div", { class: "row" },
          h("span", { class: "mono" }, JSON.stringify({ ...run.config, tasks: undefined, eval_tasks: undefined })),
          h("button", { onclick: () => { pendingRecipe = run; location.hash = "#/runs"; } }, "复用配置"))),
        h("dt", {}, "创建 / 更新"), h("dd", {}, `${fmt.time(run.created_at)} / ${fmt.time(run.updated_at)}`),
        h("dt", {}, "产出模型"), h("dd", {}, run.metrics.model_version || "–"),
        h("dt", {}, "checkpoint"), h("dd", { class: "mono" }, run.checkpoint_uri || "–"),
        run.metrics.error ? [h("dt", {}, "错误"), h("dd", { class: "error-text" }, run.metrics.error)] : null)),
      ...(run.metrics.sft_plan ? [h("details", { class: "card" }, h("summary", {}, "实际训练计划"), planReport(run.metrics.sft_plan))] : []),
      ...(samplingPanel(run, series, active) || []),
      h("h3", {}, "指标监控"),
      sftMonitorNote(run, series),
      k3 || names.length + extra.length
        ? (() => {
          const chart = (name) => { const [title, xLabel, format] = METRIC_LABELS[name] || [name]; return lineChart(title, series[name], { xLabel, format }); };
          // update/* metrics duplicate per-sample values on a different x axis and confuse the panel; hide them.
          const visible = (n) => !n.startsWith("update/");
          const sampleNames = names.filter(visible);
          return h("div", {},
            h("div", { class: "charts" }, k3,
              sampleNames.map(chart), extra.filter(visible).map((name) => lineChart(name, series[name]))));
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
        ], members, { key: `rollouts:${round}:${groupId}`, onClick: r => { location.hash = `#/episodes/${r.episode_id}`; } }));
    }))));
}

// ---------------------------------------------------------------- data

// Download through navigation (the response is an attachment); stop the click from opening the row.
const downloadButton = (url) => h("button", { onclick: (event) => { event.stopPropagation(); location.href = url; } }, "下载");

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
  const catalog = await api("/api/v1/catalog");
  const viewer = h("div");
  const enc = encodeURIComponent;
  const namePattern = "[A-Za-z0-9][A-Za-z0-9._\\-]*";
  function datasetFormat(d) {
    if (d.output_format !== undefined) return d.output_format || "未登记";
    // During a rolling upgrade older catalogs lack the new field. Only the data
    // page samples a row; no additional requests once the API has been updated.
    if (!d.sample_count) return "未登记";
    const hint = h("span", { title: "旧版目录：读取首条样本的输出协议" }, "读取中…");
    api(`/api/v1/datasets/${enc(d.dataset_version)}/rows?limit=1`).then(page => {
      hint.textContent = page.rows[0]?.output_format || "未声明";
    }).catch(() => { hint.textContent = "无法读取"; });
    return hint;
  }
  const uploadDataset = () => uploadDialog("上传数据集", "/api/v1/datasets/upload", [
    ["文件（下载得到的 zip，含 rows.jsonl 与 images/；或图片路径已在本机的 jsonl）",
      h("input", { type: "file", name: "file", accept: ".zip,.jsonl,.ndjson", required: true })],
    ["版本号", h("input", { name: "dataset_version", required: true, pattern: namePattern, placeholder: "字母数字开头，可含 . _ -" })],
    ["数据结构（Schema）", h("input", { name: "schema_version", required: true, value: "android-sft-v1" })],
    ["", h("p", { class: "muted" }, "输出协议由训练行的 output_format 指定，例如 thought-action-v1，不要填入 Schema。")],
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
    h("h3", {}, "离线轨迹数据集"),
    h("div", { class: "card" }, table([
      { label: "版本", key: "dataset_version" },
      { label: "数据结构（Schema）", key: "schema_version" },
      { label: "输出协议", render: datasetFormat },
      { label: "样本数", num: true, render: (d) => fmt.num(d.sample_count, 0) },
      { label: "来源", key: "source", detail: d => d.source },
      { label: "注册时间", render: (d) => fmt.time(d.created_at) },
      { label: "操作", render: (d) => h("div", { class: "row" },
        downloadButton(`/api/v1/datasets/${enc(d.dataset_version)}/download`),
        actionButton("删除", `删除数据集 ${d.dataset_version}？\n被训练实验引用时会拒绝；通过上传创建的数据集会连同文件一起删除。`,
          () => api(`/api/v1/datasets/${enc(d.dataset_version)}`, { method: "DELETE" }))) },
    ], catalog.datasets, { onClick: d => datasetViewer(viewer, d.dataset_version), footer: h("button", { onclick: uploadDataset }, "上传") })),
    viewer,
    h("h3", {}, "题目集"),
    h("div", { class: "card" },
      h("p", { class: "muted" }, "训练题目集只能用于训练，评测题目集只能用于评测（含训练后的自动评测）；题数不设上限。内置题目集定义在代码中，只有上传的可以删除。"),
      table([
        { label: "名称", key: "name" },
        { label: "说明", key: "label" },
        { label: "用途", render: (s) => (s.purpose === "train" ? "训练" : "评测") },
        { label: "题目", render: (s) => taskSetDetails(s) },
        { label: "操作", render: (s) => h("div", { class: "row" },
          downloadButton(`/api/v1/task-sets/${enc(s.name)}/download`),
          s.custom
            ? actionButton("删除", `删除题目集 ${s.name}？已创建的实验不受影响。`,
              () => api(`/api/v1/task-sets/${enc(s.name)}`, { method: "DELETE" }))
            : h("button", { disabled: true, title: "内置题目集定义在代码中，不能删除" }, "删除")) },
      ], catalog.task_sets, { footer: h("button", { onclick: uploadTaskSet }, "上传") })),
  );
}

// The build's quality-control report: base, every added episode with its source and gate verdicts, and what was dropped.
async function qcReport(version) {
  let qc;
  try { qc = await api(`/api/v1/datasets/${encodeURIComponent(version)}/qc`); } catch (error) {
    return h("p", { class: "muted" }, error.message.includes("no qc report") ? "该数据集没有质检报告。" : `读取质检报告失败：${error.message}`);
  }
  const count = (rows, key) => Object.entries(rows.reduce((acc, row) => ({ ...acc, [row[key]]: (acc[row[key]] || 0) + 1 }), {}))
    .map(([k, n]) => `${k} ${n}`).join(" · ");
  if (!Array.isArray(qc.dropped)) qc.dropped = Object.entries(qc.dropped || {}).map(([episode_id, reason]) => ({ episode_id, reason }));
  if (qc.curriculum?.capacities && qc.trajectory) {
    const c = qc.curriculum;
    return h("div", { class: "card" }, h("dl", { class: "kv" },
      h("dt", {}, "策略"), h("dd", {}, qc.policy_version),
      h("dt", {}, "历史池来源"), h("dd", {}, qc.base.dataset_version),
      h("dt", {}, "轨迹结构"), h("dd", {}, `${qc.trajectory.episodes} 条轨迹 · ${qc.trajectory.steps} 步 · ${qc.trajectory.history_only} 步仅作历史`),
      h("dt", {}, "监督目标"), h("dd", {}, `${qc.rows} 行 · 仅动作 ${c.action_only ?? '–'} 行`),
      h("dt", {}, "技能分层"), h("dd", {}, Object.entries(SFT_BUCKETS).map(([k, title]) => `${title} ${c.capacities[k] || 0}`).join(" · ")),
      h("dt", {}, "审核口径"), h("dd", {}, "恢复来自历史错误链，不是同状态纠错；类别只决定采样，不额外调整 Loss 权重。")));
  }
  const raw = qc.selection === "raw-v1";
  const gate3 = qc.gate3 ? JSON.stringify(qc.gate3) : "待同场成对评测";
  return h("div", { class: "card" },
    h("dl", { class: "kv" },
      h("dt", {}, "策略"), h("dd", { class: "mono" }, qc.policy_version),
      qc.history_coverage ? [h('dt',{},'历史覆盖'), h('dd',{}, `完整历史 ${qc.history_coverage.full_history_rows}/${qc.history_coverage.rows} 行 · ${qc.history_coverage.full_history_episodes} 条轨迹 · 恢复 ${qc.history_coverage.recovery_rows} 行`)] : null,
      qc.trajectory ? [h("dt", {}, "轨迹结构"), h("dd", {}, `${qc.trajectory.schema_version} · ${qc.trajectory.episodes} 条轨迹，${qc.trajectory.steps} 步，含 ${qc.trajectory.history_only} 个仅历史步骤`),
        h("dt", {}, "训练用途"), h("dd", {}, Object.entries(qc.trajectory.roles).map(([role, n]) =>
          `${SFT_ROLES[role] || role} ${n} 行`).join(" · ")),
        h("dt", {}, "纠错分类（含回放）"), h("dd", {}, Object.entries(qc.trajectory.error_types).map(([type, n]) => `${type} ${n}`).join(" · ") || "无")] : null,
      qc.migration_audit ? [h("dt", {}, "历史迁移审计"), h("dd", {}, `原始 ${qc.rows} 行 · 独立目标 ${qc.migration_audit.unique_targets} · 过采样副本 ${qc.migration_audit.copies} · 补回历史截图 ${qc.migration_audit.restored_frames}`),
        h("dt", {}, "本集轨迹（含回放）"), h("dd", {}, `保留 ${qc.migration_audit.retain || 0} · 建议复核 ${qc.migration_audit.review || 0} · 回放排除 ${qc.migration_audit.excluded || 0} · 仅实验 ${qc.migration_audit.experiment_only || 0}`)] : null,
      h("dt", {}, "底座"), h("dd", {}, h("span", { class: "mono" }, qc.base.dataset_version || "基础集"), qc.replay_rows != null ? ` 回放 ${qc.replay_rows} 行` : ` 原样 ${fmt.num(qc.base.rows, 0)} 行`),
      h("dt", {}, "新增"), h("dd", {}, `${qc.migration_audit && !qc.base.dataset_version ? qc.trajectory.episodes : qc.episodes ?? qc.added.length} 条 episode，${fmt.num(qc.rows - (qc.replay_rows ?? qc.base.rows), 0)} 行；合计 ${fmt.num(qc.rows, 0)} 行`),
      qc.skill_buckets_by_role ? [h("dt", {}, "逐步技能分层"), h("dd", {}, Object.entries(qc.skill_buckets_by_role).map(([role, counts]) =>
        h("div", {}, `${SFT_ROLES[role] || role}：`,
          Object.entries(SFT_BUCKETS).map(([k, name]) => `${name} ${counts[k] || 0}`).join(" · "))))] : null,
      qc.new_rows_by_runtime ? [h('dt', {}, '新增运行环境'), h('dd', {}, Object.entries(qc.new_rows_by_runtime).map(([k,n]) => `${runtimeLabel(k)} ${n} 行`).join(' · '))] : null,
      qc.replay_pool ? [h("dt", {}, "晋级历史池"), h("dd", {}, `${qc.replay_pool.lineage.join(" ← ")}：${qc.replay_pool.eligible} 条合格，抽取 ${Object.keys(qc.replay_pool.selected).length} 条，覆盖 ${qc.replay_pool.tasks} 题`),
        h("dt", {}, "待补录老题"), h("dd", {}, qc.replay_pool.missing_tasks.join("、") || "无"),
        h("dt", {}, "历史未收录"), h("dd", {}, Object.entries(qc.replay_pool.excluded).map(([k, v]) => `${k}: ${v}`).join("；") || "无")] : null,
      h("dt", {}, "来源"), h("dd", {}, count(qc.added.map((a) => ({ k: `${a.round}/${a.teacher || a.source}` })), "k")),
      qc.visual_review ? [h('dt', {}, '自动视觉审核'), h('dd', {}, `${qc.visual_review.teacher}：审核 ${Object.keys(qc.visual_review.episodes).length} 条，入集 ${qc.added.length} 条`)] : null,
      raw ? [h("dt", {}, "选样"), h("dd", {}, `保留原文，每题最多 ${qc.max_new_rows_per_task} 行，不重复`)]
        : [h("dt", {}, "第一关"), h("dd", {}, count(qc.added, "gate1")), h("dt", {}, "第二关"), h("dd", {}, count(qc.added, "gate2"))],
      qc.corrections ? [h("dt", {}, "同状态纠错加权"), h("dd", {}, `${Object.keys(qc.corrections).length} 个接管步骤；未覆盖靶题：${qc.uncovered_targets.join("、") || "无"}`)] : null,
      qc.focus_steps ? [h("dt", {}, "分叉步加权（旧版）"), h("dd", {}, `${Object.keys(qc.focus_steps).length} 条示范；未覆盖靶题：${qc.uncovered_targets.join("、") || "无"}`)] : null,
      qc.replay_pool?.protection?.rows != null ? [h("dt", {}, "旧题保护"), h("dd", {}, `额外 ${qc.replay_pool.protection.rows} 行；无合格回放：${qc.replay_pool.protection.missing.join("、") || "无"}`)] : null,
      h("dt", {}, "未收录"), h("dd", {}, count(qc.dropped, "reason") || "无"),
      h("dt", {}, "同场评测"), h("dd", {}, gate3)),
    h("details", {}, h("summary", {}, `新增 episode（${qc.added.length}）`), table([
      { label: "episode", key: "episode_id" },
      { label: "来源", render: (a) => `${a.round} / ${a.teacher || a.source}${a.lane ? ` / ${a.lane}` : ""}` },
      { label: "行数", num: true, key: "rows" },
      ...(raw ? [] : [{ label: "第一关", key: "gate1" },
      { label: "第二关", key: "gate2" },
      { label: "人工 / 重审", render: (a) => `${a.human || "—"} / ${a.post_audit?.verdict || "—"}` }]),
      { label: "改写 thought", num: true, key: "thought_rewrites" },
    ], qc.added)),
    h("details", {}, h("summary", {}, `未收录（${qc.dropped.length}）`), table([
      { label: "episode", key: "episode_id" },
      { label: "原因", key: "reason" },
      ...(raw ? [] : [{ label: "第一关", render: (d) => d.gate1 || "—" },
      { label: "第二关", render: (d) => d.gate2 || "—" },
      { label: "问题", render: (d) => (d.issues || []).join("；") }]),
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

// Only load the full task list and its images on demand.
function taskSetDetails(set) {
  return h("button", { type: "button", class: "cell-preview", "aria-haspopup": "dialog", onclick: async () => {
    const { content: body } = detailDialog(set.name, "题目集");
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
    } catch (error) { body.replaceChildren(`读取失败：${error.message}`); }
  } }, `${set.tasks.length} 题`);
}

// ---------------------------------------------------------------- evaluations

async function evaluationsPage() {
  const catalog = await api("/api/v1/catalog");
  const list = h("div", { class: "card" });
  view.replaceChildren(pageHeading("EVALUATION DECK / 04", "模型评测"), evalForm(catalog), h("h3", {}, "评测记录"), list);
  await poll(async () => {
    const rows = await api("/api/v1/evaluations");
    list.replaceChildren(table([
      { label: "评测", render: e => h("a", { href: `#/evaluations/${e.eval_id}`, title: [e.name, e.eval_id].filter(Boolean).join("\n") }, e.name || e.eval_id) },
      { label: "Runtime", render: (e) => runtimeLabel(e.runtime_backend) || "unknown" },
      { label: "推理", render: (e) => inferenceLabel(e) },
      { label: "模型", render: e => e.model_versions.join(", "), detail: e => e.model_versions.join("\n") },
      { label: "任务", render: e => taskSummary(e.task_set, catalog.task_sets), detail: e => e.task_set.map(t => t.app_image).join("\n") },
      { label: "状态", render: (e) => badge(e.status) },
      { label: "成功 / trial", num: true, render: (e) => `${e.successes} / ${e.trials}` },
      { label: "来源", render: (e) => (e.run_id ? h("a", { href: `#/runs/${e.run_id}` }, "训练后自动评测") : "手动") },
      { label: "创建时间", render: (e) => fmt.time(e.created_at) },
      { label: "", render: (e) => evalActions(e) },
    ], rows, { onClick: e => { location.hash = `#/evaluations/${e.eval_id}`; } }));
  }, 5000);
}

function evalForm(catalog) {
  const message = h("div");
  const defaultSet = catalog.runtime_backend === "osworld" ? "osworld-eval-verified" : "android_world-eval";
  const models = fullWeightModels(catalog.model_versions);
  const name = h("input", { type: "text", maxlength: 100, placeholder: "例如 android-world-baseline" });
  const formal = models.filter((m) => m.kind !== "checkpoint");
  const modelBoxes = models.map((m) => h("input", { type: "checkbox", value: m.version, checked: m === formal[formal.length - 1] }));
  const boxes = (rows) => h("div", { class: "checks" }, rows.map((m) => h("label", {}, modelBoxes[models.indexOf(m)], modelLabel(m))));
  const checkpoints = models.filter((m) => m.kind === "checkpoint");
  const evalSets = catalog.task_sets.filter((s) => s.purpose === "eval");
  const taskSelect = h("select", {}, evalSets.map((s) => h(
    "option", { value: s.name, selected: s.name === defaultSet }, taskSetLabel(s))));
  const selectedTasks = () => evalSets.find((s) => s.name === taskSelect.value).tasks;
  const instruction = h("textarea", {});
  const updateInstruction = () => {
    const type = selectedTasks()[0]?.task_type;
    const v21 = selectedTasks()[0]?.app_image.startsWith("osworld:v2_1/");
    instruction.disabled = type === "android_world" || v21;
    instruction.placeholder = instruction.disabled ? "每题按自己的任务和 seed 生成指令" : "";
    if (v21) instruction.placeholder = "由 OSWorld V2.1 官方任务类提供，不能改写";
    instruction.value = instruction.disabled ? "" : catalog.tasks.find((t) => t.task_type === type)?.instruction || "";
  };
  updateInstruction();
  taskSelect.addEventListener("change", updateInstruction);
  const trials = h("input", { type: "number", min: 1, max: 50, value: 1 });
  const maxSteps = h("input", { type: "number", min: 1, max: 80, value: 50 });
  // AndroidWorld only: "official" gives each task upstream's budget (10 x complexity, 10-120 steps).
  const stepBudget = h("select", {},
    h("option", { value: "official", selected: true }, "官方步数（每题 10 × complexity）"),
    h("option", { value: "fixed" }, "固定步数"));
  // One control: the step count is only asked for under 固定步数. Under 官方步数 max_steps still goes out
  // (50) for non-AndroidWorld tasks, which have no official budget.
  const syncSteps = () => {
    const v21 = selectedTasks()[0]?.app_image.startsWith("osworld:v2_1/");
    if (stepBudget.disabled !== v21) {
      stepBudget.disabled = v21;
      stepBudget.value = v21 ? "fixed" : "official";
      maxSteps.max = v21 ? 500 : 80;
      maxSteps.value = v21 ? 200 : 50;
    }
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
      // The control plane selects each Android runtime. Older servers still need the desktop hint.
      ...(selectedTasks()[0]?.task_type === "osworld" ? { runtime_backend: "osworld" } : {}),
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
  field("题目集", taskSelect, "Runtime 按题自动分配：AndroidWorld 操作题和 no-op 用 Firecracker，相机、短信和无线电等设备题用 Emulator。OSWorld 用桌面环境，待验收集含 Drive 题，需要专用测试账号，初始化可能删除云端文件。"),
  field("每题 trial 次数", trials, "temperature 0 时同一题重复结果基本相同，默认 1；要更多样本就换更大的题目集。temperature > 0 时才值得重复，对比成功率建议每模型总 trial ≥ 20"),
  field("步数上限", h("div", { style: "display:flex; gap:8px; align-items:center" }, stepBudget, maxSteps),
    "OSWorld V2.1 每阶段默认 200 步（最多 500）。官方步数：AndroidWorld 每题按上游 10 × complexity（10–120 步，与官方榜单同口径）；固定步数：每题用同一个上限，填 50 与 12-16 之前的评测一致。两种口径的成功率不能直接比"),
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

function outputRate(count, total) {
  return total ? `${fmt.num(100 * count / total, 2)}%（${count}/${total}）` : "–";
}

function v7AuditTable(ev) {
  const rows = ev.summary;
  if (!rows.some(r => r.v7_audit?.revision === "audit-v2")) return null;
  const metrics = [["tool", "工具语法合规率"], ["arguments", "参数合规率"], ["decision", "决策合规率"],
    ["memory", "记忆合规率"], ["terminal", "终态核验合规率"], ["truncated", "确认截断率"]];
  return h("div", {}, h("h3", {}, "V7 输出审计"),
    table([
      { label: "模型", key: "model_version" },
      { label: "审计覆盖", num: true, render: r => outputRate(r.v7_audit?.audited ?? 0, r.output_attempts) },
      ...metrics.map(([key, label]) => ({ label, num: true, render: r => {
        const metric = r.v7_audit?.[key];
        return outputRate(metric?.count, metric?.checked);
      } })),
    ], rows, { key: `v7-audit:${ev.eval_id}` }),
    h("p", { class: "hint" }, "覆盖 = 有审计记录的输出 / 全部输出。各项合规率 = 通过 / 实际检查；终态仅统计接受核验的结束调用。辅助字段超长记决策不合规，不单独拒绝执行。截断率 = 确认截断 / 截断状态已知。– 表示未检查或无数据，不是 0%。"));
}

// `open` (detail page only): which models and tasks are expanded, kept across polls; `rerender` redraws.
function evalSummary(ev, open, rerender) {
  const rows = ev.summary;
  const desktop = rows.some((r) => r.grading_coverage != null);
  const v21 = rows.some((r) => r.benchmark === "osworld-v2.1");
  const smallSample = rows.some((r) => r.scored < 20);
  const toggle = open && ((r) => {
    open.models.has(r.model_version) ? open.models.delete(r.model_version) : open.models.add(r.model_version);
    rerender();
  });
  const expand = open && ((r) => open.models.has(r.model_version) ? modelTrials(ev, r, open) : null);
  return h("div", {},
    table([
      { label: "模型", render: (r) => open ? `${open.models.has(r.model_version) ? "▾" : "▸"} ${r.model_version}` : r.model_version },
      ...(v21 ? [
        { label: "108 题均分", num: true, render: (r) => r.mean_score == null ? "未齐" : fmt.num(r.mean_score, 4) },
        { label: "部分完成", num: true, key: "partial_successes" },
      ] : []),
      { label: v21 ? "完全成功率" : "成功率", num: true, render: (r) => `${fmt.pct(r.success_rate)}（${r.successes}/${r.scored}）` },
      ...(ev.trials_per_task > 1 ? [{ label: `pass@${ev.trials_per_task}`, num: true, render: (r) => `${fmt.pct(r.pass_at_k)}（${r.tasks_passed}/${r.tasks_scored}）` }] : []),
      { label: desktop ? "平台平均 reward" : "平均 reward", num: true, render: (r) => fmt.num(r.mean_reward) },
      ...(desktop ? [
        { label: "判分覆盖", num: true, render: (r) => `${r.graded}/${r.trials}` },
        { label: "已判分均分", num: true, render: (r) => fmt.num(r.mean_graded_reward, 4) },
        ...(v21 ? [] : [{ label: "全量均分（未判按零）", num: true, render: (r) => fmt.num(r.mean_all_reward, 4) }]),
        { label: "步满判分", num: true, key: "graded_at_limit" },
      ] : []),
      { label: "平均步数", num: true, render: (r) => fmt.num(r.mean_steps, 1) },
      { label: "输出接受率", num: true, render: r => outputRate(r.output_attempts - r.execution_rejections, r.output_attempts) },
      { label: "执行拒绝次数", num: true, key: "execution_rejections" },
      { label: "推理 p50 / p95", num: true, render: (r) => `${fmt.ms(r.latency_p50_ms)} / ${fmt.ms(r.latency_p95_ms)}` },
      { label: "进度", num: true, render: (r) => `${r.finished} / ${r.trials}` },
    ], rows, { onClick: toggle, expand, key: `eval:${ev.eval_id}` }),
    h("p", { class: "hint" }, "输出接受率 = 未被拒绝的输出 / 全部模型输出，只统计每题同一模型和 seed 的最后一次已计分尝试。未结束、取消和环境异常不计。拒绝并不一定是工具语法错误。"),
    v7AuditTable(ev),
    v21 ? h("p", { class: "hint" }, "仅当 108 题所有 trial 均已判分时显示正式均分。未判分不计为零分。") :
    desktop ? h("p", { class: "hint" }, "判分覆盖 = 有最终分数的 trial / 本次全部 trial（含不可完成判定）。全量均分仅在结束后显示，未判分、错误和取消按 0 计；不是官方全题集成绩。") : null,
    open ? h("p", { class: "hint" }, "点击模型行展开题目，展开题目后点击 trial 行查看轨迹回放。") : null,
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
        { label: "Runtime", render: (t) => t.actual_runtime_backend || t.requested_runtime_backend },
        { label: "结果", render: (t) => badge(t.outcome) },
        { label: "reward", num: true, render: (t) => t.graded === false ? "未判分" : fmt.num(t.reward_total) },
        ...(spec.task_type === "osworld" ? [
          { label: "终止原因", render: (t) => t.termination_reason || "–" },
          { label: "时序", render: (t) => t.osworld_timing || "–" },
          ...(spec.benchmark === "osworld-v2.1" ? [{ label: "判分详情", render: (t) => t.osworld_result == null ? "–" :
            h("details", { onclick: (e) => e.stopPropagation() }, h("summary", {}, "查看"), h("pre", {}, JSON.stringify(t.osworld_result, null, 2))) }] : []),
        ] : []),
        { label: "步数", num: true, key: "steps" },
        { label: "说明", render: (t) => t.error || "–" },
      ], own, { key: `trials:${key}`, onClick: t => trialDialog(t.episode_id, `${taskLabel(spec)} · 第 ${ev.seeds.indexOf(t.seed) + 1} 次`) }));
  }));
}

async function evaluationDetailPage(evalId) {
  const root = h("div");
  view.replaceChildren(h("div", { class: "row" }, h("a", { href: "#/evaluations" }, "← 模型评测")), root);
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
        h("div", { class: "secondary" }, `Runtime ${runtimeLabel(ev.runtime_backend) || "unknown"} · 推理 ${inferenceLabel(ev)} · 任务 `,
          taskSummary(ev.task_set, taskSets), ` · 每模型 ${ev.trials_per_task} 次 · ${ev.step_budget === "official" ? "官方步数（每题 10 × complexity）" : `${ev.task_set[0]?.app_image.startsWith("osworld:v2_1/") ? "每阶段" : ""}最多 ${ev.max_steps} 步`} · temperature ${ev.temperature} · seeds ${ev.seeds.length > 4 ? `${ev.seeds.slice(0, 4).join(", ")} … 共 ${ev.seeds.length} 个` : ev.seeds.join(", ")}`),
        ev.daily_regression ? h("p", { class: "muted" }, `日常回归（第二个模型对第一个，不晋级）：${ev.daily_regression.verdict}；`
          + `可比 ${ev.daily_regression.tasks.compared} 题，涨 ${ev.daily_regression.tasks.up} / 掉 ${ev.daily_regression.tasks.down} / 持平 ${ev.daily_regression.tasks.same}`) : null,
        evalSummary(ev, open, render)),
    );
  await poll(async () => {
    const first = !ev;
    ev = await api(`/api/v1/evaluations/${evalId}`);
    if (first && ev.summary.length === 1) open.models.add(ev.summary[0].model_version);  // Nothing to choose.
    if (first && ev.trials.length === 1) {
      const t = ev.trials[0];
      open.tasks.add(`${t.policy_version}|${t.task_type}|${t.app_image}`);
    }
    render();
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
        h("span", { class: "muted" }, `seed ${ep.seed ?? "–"} · temperature ${ep.temperature} · ${ep.steps.length} ${ep.app_image?.startsWith("osworld:v2_1/") ? "步 · 每阶段上限" : "/"} ${ep.max_steps} 步`)),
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
          s.observation?.phase_index ? [h("dt", {}, `阶段 ${s.observation.phase_index}`),
            h("dd", {}, s.observation.phase_instruction)] : null,
          s.reward.user_response ? [h("dt", {}, "模拟用户"), h("dd", {}, s.reward.user_response)] : null,
          h("dt", {}, "动作"), h("dd", {}, describeAction(s.action)),
          h("dt", {}, "模型输出"), h("dd", { class: "mono" }, modelOutput(s.model_output?.raw_output, s.model_output?.invalid)),
          s.model_output?.v7_audit?.revision === "audit-v2" ? [h("dt", {}, "V7 输出审计"),
            h("dd", { class: "mono" }, JSON.stringify(s.model_output.v7_audit))] : null,
          s.model_output?.memory_after ? [h("dt", {}, "执行后记忆"),
            h("dd", { class: "mono" }, JSON.stringify(s.model_output.memory_after))] : null,
          h("dt", {}, "延迟"), h("dd", {}, fmt.ms(s.model_output?.latency_ms)),
          s.model_output?.entropy != null ? [h("dt", {}, "采样熵"), h("dd", {}, `${fmt.num(s.model_output.entropy, 3)} nats/token`)] : null,
          h("dt", {}, "reward"), h("dd", {}, `${fmt.num(s.reward.total)}${s.reward.success ? " · 成功" : ""}${s.done ? " · 结束" : ""}`),
          h("dt", {}, "前台应用"), h("dd", {}, s.reward.foreground_package || s.observation?.foreground_package || "–")))),
      ep.has_final_screenshot ? h("div", { class: "card step" },
        h("div", { class: "shot" }, h("img", { src: `${base}/final-screenshot`, alt: "最终截图" })),
        h("dl", { class: "kv" }, h("dt", {}, "最终画面"), h("dd", {}, finalReward?.success ? "任务完成" : "任务未完成"))) : null,
      !ep.steps.length ? h("div", { class: "card muted" }, ep.outcome === "queued" ? "排队中，等待空闲 sandbox…" : ep.outcome === "running" ? "Android sandbox 启动中，首张截图稍后出现…" : "没有执行步骤") : null));
}

function detailDialog(label, kind = "轨迹") {
  const title = h("h2", {}, label);
  const content = h("div", { class: "episode-content" }, h("p", { class: "muted" }, "加载中…"));
  const dialog = h("dialog", { class: "episode-dialog", "aria-label": `${kind} ${label}`, onclose: () => dialog.remove() },
    h("div", { class: "episode-dialog-header" }, title,
      h("button", { type: "button", "aria-label": `关闭${kind}`, onclick: () => dialog.close() }, "×")), content);
  // Polling replaces the page body, not this sibling.
  view.append(dialog);
  dialog.showModal();
  return { dialog, title, content };
}

function trialDialog(episodeId, label) {
  const { dialog, content } = detailDialog(label);
  // The evaluation owns the page's poll timer; refresh only this trial while its dialog is open.
  let timer;
  const refresh = async () => {
    if (!dialog.open || !dialog.isConnected) return;
    try {
      const node = await episodeView(episodeId);
      if (!dialog.open || !dialog.isConnected) return;
      content.replaceChildren(node);
      if (node.dataset.active === "1") timer = setTimeout(refresh, 3000);
    } catch (error) {
      content.replaceChildren(h("p", { class: "error" }, error.message), h("button", { onclick: (event) => {
        event.currentTarget.disabled = true;
        refresh();
      } }, "重试"));
    }
  };
  dialog.addEventListener("close", () => clearTimeout(timer));
  refresh();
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

function deviceCreateForm(catalog, desktop = false) {
  const device = desktop ? "电脑" : "手机";
  // Older servers ignore runtime_backend on creation and would boot a phone for a desktop request.
  if (desktop && !catalog.device_backends?.includes("osworld")) {
    return h("details", { class: "card" }, h("summary", {}, "启动一台电脑"),
      h("p", { class: "hint" }, catalog.device_backends ? "本节点没有本地运行时，请使用运行节点的控制台。" : "请更新并重启平台服务以启用电脑会话。"));
  }
  const backends = catalog.device_backends || [catalog.runtime_backend];
  const phoneBackend = !desktop && h("select", {},
    backends.includes("emulator") && h("option", { value: "emulator" }, "Emulator"),
    backends.includes("firecracker") && h("option", { value: "firecracker" }, "Firecracker"));
  const message = h("div", { class: "wide" });
  const id = h("input", { type: "text", maxlength: 64, pattern: "[A-Za-z][A-Za-z0-9_.\\-]*", placeholder: "留空自动生成" });
  const submit = h("button", { class: "primary", type: "submit" }, `启动${device}`);
  const form = h("form", { class: "form", onsubmit: async (event) => {
    event.preventDefault();
    const body = { sandbox_id: id.value.trim(), task_type: "free", runtime_backend: desktop ? "osworld" : phoneBackend.value };
    submit.disabled = true;
    submit.textContent = "启动中，等待首帧…";
    message.replaceChildren();
    try {
      const created = await api("/api/v1/devices", { method: "POST", body: JSON.stringify(body) });
      location.hash = `#/devices/${encodeURIComponent(created.sandbox_id)}`;
    } catch (error) {
      message.replaceChildren(h("p", { class: "error-text" }, `启动失败：${error.message}`));
      submit.disabled = false;
      submit.textContent = `启动${device}`;
    }
  } },
    field("Sandbox ID", id, "本节点唯一；字母开头，可含数字、. - _"),
    !desktop && field("运行时", phoneBackend, "手机 Agent 仅支持 Firecracker。"),
    h("div", { class: "wide row" }, submit,
      h("span", { class: "hint" }, "启动后可手动操作，或在「模型操作」中输入指令。")),
    message);
  return h("details", { class: "card" }, h("summary", {}, desktop ? "启动一台电脑" : "启动一台手机"), h("div", { style: "margin-top:12px" }, form));
}

async function devicesPage() {
  const root = h("div");
  view.replaceChildren(pageHeading("DEVICE LAB / 05", "真机实测"), root);
  const catalog = await api("/api/v1/catalog");
  // Poll only the list: don't reset open panels, typed values or pending submissions.
  const sessions = h("div");
  if (catalog.runtime_backend !== "osworld" && catalog.device_backends?.length !== 0) root.append(deviceCreateForm(catalog));
  root.append(deviceCreateForm(catalog, true), sessions);
  const render = async () => {
    let devices, failure = null;
    try { devices = await api("/api/v1/devices"); } catch (error) { devices = []; failure = error; }
    sessions.replaceChildren(
      failure ? h("p", { class: "error-text" }, `读取设备列表失败：${failure.message}（服务过旧时重启 alvarez-platform）`) : "",
      h("h3", {}, "进行中的会话"),
      devices.length ? table([
        { label: "画面", render: (d) => h("img", { class: "thumb", loading: "lazy", alt: "当前画面", src: deviceScreenUrl(d.sandbox_id, d.screen_hash), onerror: (e) => { e.target.style.visibility = "hidden"; } }) },
        { label: "Sandbox", render: d => h("a", { href: `#/devices/${encodeURIComponent(d.sandbox_id)}`, class: "mono", title: d.sandbox_id }, d.sandbox_id) },
        { label: "设备", render: (d) => d.runtime_backend === "osworld" ? "电脑" : "手机" },
        { label: "任务", render: (d) => d.task_kind === "free" ? "自由模式" : d.task_kind },
        { label: "状态", render: (d) => h("div", { class: "row" }, deviceBadge(d.status), d.error ? cellPreview("错误", d.error) : null) },
        { label: "步数", num: true, render: (d) => `${d.step_count} / ${d.max_steps}` },
        { label: "模型", render: (d) => d.model_version || "–" },
        { label: "指令", key: "instruction" },
        { label: "", render: (d) => h("div", { class: "row" },
          h("a", { class: "action-link", href: `#/devices/${encodeURIComponent(d.sandbox_id)}` }, "操作"),
          actionButton("销毁", `销毁 ${d.sandbox_id}？`, () => api(`/api/v1/devices/${encodeURIComponent(d.sandbox_id)}/destroy`, { method: "POST" }), null)) },
      ], devices) : h("div", { class: "card muted" }, "暂无会话，请先启动设备"));
  };
  await poll(render, 4000);
}

function deviceScreenUrl(sandboxId, hash) {
  return `/api/v1/devices/${encodeURIComponent(sandboxId)}/screen?h=${encodeURIComponent(hash || "")}`;
}

// Map a click/drag/long press inside the screen image to a normalized 0..999 model action.
function screenToAction(img, x1, y1, x2, y2, durationMs = 0, desktop = false) {
  const box = img.getBoundingClientRect();
  const nx = (v) => Math.max(0, Math.min(999, Math.round((v - box.left) / box.width * 1000)));
  const ny = (v) => Math.max(0, Math.min(999, Math.round((v - box.top) / box.height * 1000)));
  const click = desktop ? Math.hypot(x2 - x1, y2 - y1) < 4 : Math.hypot(nx(x2) - nx(x1), ny(y2) - ny(y1)) < 20;
  if (click) {
    if (desktop) return { type: "tap", x: nx(x1), y: ny(y1) };
    const x = nx(x1), y = ny(y1);
    return durationMs >= 500
      ? { type: "long_press", x, y, duration_ms: Math.min(10000, Math.round(durationMs)) }
      : { type: "swipe", x1: x, y1: y, x2: x, y2: y, duration_ms: 100 };
  }
  return { type: "swipe", x1: nx(x1), y1: ny(y1), x2: nx(x2), y2: ny(y2), duration_ms: 300 };
}

// The catalog exposes only public H800 endpoints, not temporary RSI students.
function onlineDeviceModels(models) {
  return models.filter(m => m.status !== "RETIRED" && m.h800_endpoint && !m.h800_error);
}

// Dictate into the editable draft only. Never treat an interim transcript as a command.
function deviceDictation(input) {
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const unavailable = !window.isSecureContext ? "语音输入需要 HTTPS 或 localhost。"
    : !Recognition ? "浏览器不支持语音识别，请使用支持此功能的浏览器或键盘输入。" : "";
  const hint = h("span", { class: "hint", role: "status" }, unavailable || "中文听写，确认后发送。浏览器可能使用在线语音服务。");
  const button = h("button", { type: "button", disabled: !!unavailable, "aria-pressed": "false" }, "语音输入");
  const errors = { "not-allowed": "请允许浏览器使用麦克风。", "service-not-allowed": "浏览器禁止了语音识别服务。",
    "no-speech": "没有听到语音，请重试。", "audio-capture": "未找到可用麦克风。", network: "语音识别服务连接失败，请重试或键盘输入。" };
  let active = null;
  const reset = (text) => {
    active = null;
    button.textContent = "语音输入";
    button.setAttribute("aria-pressed", "false");
    hint.textContent = text;
  };
  const abort = () => {
    if (!active) return;
    const recognition = active;
    reset("已停止听写。");
    recognition.abort();
  };
  button.addEventListener("click", () => {
    if (active) { active.stop(); return; }
    try {
      const recognition = new Recognition();
      active = recognition;
      recognition.lang = "zh-CN";
      recognition.continuous = true;
      recognition.interimResults = true;
      recognition.onresult = (event) => {
        if (active !== recognition) return;
        let interim = "";
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const result = event.results[i];
          if (!result.isFinal) { interim += result[0].transcript; continue; }
          const text = result[0].transcript.trim();
          if (!text) continue;
          if (input.value.length + text.length > input.maxLength) {
            abort();
            hint.textContent = "指令过长，请缩短后继续听写。";
            return;
          }
          input.value += text;
          input.dispatchEvent(new Event("input"));
        }
        hint.textContent = interim ? `识别中：${interim}` : "正在听写，点击停止后可编辑。";
      };
      recognition.onerror = e => {
        if (active === recognition) reset(errors[e.error] || "语音识别失败，请重试或键盘输入。");
      };
      recognition.onend = () => { if (active === recognition) reset("听写结束，请核对指令后发送。"); };
      recognition.start();
      button.textContent = "停止听写";
      button.setAttribute("aria-pressed", "true");
      hint.textContent = "正在听写，点击停止后可编辑。";
    } catch { reset("无法启动语音识别，请检查麦克风权限。"); }
  });
  return { button, hint, abort };
}

async function deviceDetailPage(sandboxId) {
  const path = `/api/v1/devices/${encodeURIComponent(sandboxId)}`;
  const token = routeToken;
  const initial = await api(path);
  const duplex = initial.instruction_version != null;
  const desktop = initial.runtime_backend === "osworld";
  const supportsPhoneAgent = initial.runtime_backend === "firecracker";
  // An older platform serves the new static assets before its Python process restarts.
  const recordingPath = initial.recording_space ? `${path}/recordings` : desktop ? null : "/api/v1/device-recordings";
  const device = desktop ? "电脑" : "手机";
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
    const marker = actionOverlay(action);
    frame.querySelector(".device-overlay")?.replaceChildren(...(marker ? [marker] : []));
    const result = await post(`${path}/action`, { action });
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
    const img = h("img", { src: deviceScreenUrl(sandboxId, hash), alt: `${device}屏幕` });
    bindFrame(img);
    frame.replaceChildren(img, h("div", { class: "device-overlay" }));
  };

  const bindFrame = (img) => {
    img.addEventListener("pointerdown", (event) => {
      if (running || (desktop && ![0, 2].includes(event.button))) return;
      dragFrom = [event.clientX, event.clientY, Date.now()];
      img.setPointerCapture(event.pointerId);
      event.preventDefault();
    });
    img.addEventListener("pointerup", (event) => {
      if (!dragFrom) return;
      const action = screenToAction(img, dragFrom[0], dragFrom[1], event.clientX, event.clientY, Date.now() - dragFrom[2], desktop);
      dragFrom = null;
      if (desktop && action.type === "tap") {
        if (event.button === 2) action.type = "right_click";
        else if (event.shiftKey) action.type = "double_click";
      }
      sendAction(action);
    });
    img.addEventListener("pointercancel", () => { dragFrom = null; });
    if (desktop) img.addEventListener("contextmenu", (event) => event.preventDefault());
    img.addEventListener("dragstart", (event) => event.preventDefault());
  };

  const controls = h("div", { class: "row" },
    desktop ? [
      h("input", { type: "text", placeholder: "快捷键，如 ctrl+s，回车发送", onkeydown: (event) => {
        if (event.key !== "Enter" || !event.target.value.trim()) return;
        const keys = event.target.value.toLowerCase().split("+").map((key) => key.trim());
        sendAction({ type: "hotkey", keys });
      } }),
      h("button", { onclick: () => sendAction({ type: "scroll", x: 500, y: 500, dy: -3 }) }, "向上滚动"),
      h("button", { onclick: () => sendAction({ type: "scroll", x: 500, y: 500, dy: 3 }) }, "向下滚动"),
    ] : [
      h("button", { onclick: () => sendAction({ type: "back" }) }, "返回"),
      h("button", { onclick: () => sendAction({ type: "home" }) }, "Home"),
    ],
    h("button", { onclick: () => sendAction({ type: "enter" }) }, "回车"),
    h("button", { title: "录制 wait Action", onclick: () => sendAction({ type: "wait", duration_ms: 1000 }) }, "等待 1 秒"),
    h("input", { type: "text", maxlength: 200, placeholder: "输入文本，回车发送", style: "min-width:200px",
      onkeydown: (event) => { if (event.key === "Enter" && event.target.value) { sendAction({ type: "text", text: event.target.value }); event.target.value = ""; } } }),
    h("button", { title: "结束任务（terminate）", onclick: () => sendAction({ type: "terminate", reason: "done" }) }, "完成任务"),
    h("button", { class: "primary", disabled: !recordingPath, title: "完成任务后保存手动操作、动作前截图和指令", onclick: async () => {
      if (replaying) { message.replaceChildren(h("p", { class: "error-text" }, "轨迹重放完成后再保存")); return; }
      const saved = await post(`${path}/recording`, { instruction: prompt.value.trim() });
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
    h("span", { class: "hint" }, desktop ? "点击或拖动操作鼠标，右键打开菜单，Shift + 点击执行双击。滚动作用于屏幕中心。" : "点击=Tap · 拖动=Swipe · 长按≥0.5秒=Long press；蓝色为辅助操作，刷新/保存不追加轨迹步骤"));

  const recordings = recordingPath ? await api(recordingPath) : [];
  const traceSelect = h("select", { style: "min-width:0;max-width:100%" }, recordings.length
    ? recordings.map((recording) => h("option", { value: recording.episode }, `${recording.episode} · ${recording.steps} 步`))
    : h("option", { value: "" }, "暂无服务端已保存轨迹"));
  const replayButton = h("button", { class: "primary", onclick: async () => {
    if (running || replaying) return;
    const episode = traceSelect.value;
    if (!episode) { message.replaceChildren(h("p", { class: "error-text" }, "先保存一条教师轨迹")); return; }
    try {
      replaying = true;
      traceSelect.disabled = replayButton.disabled = true;
      const { actions } = await api(`${recordingPath}/${encodeURIComponent(episode)}`);
      if (!confirm(`读取到 ${actions.length} 步，将在当前${device}依次执行并追加到执行记录，不会重置当前界面。继续？`)) return;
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
  const replayControls = recordingPath
    ? h("div", { class: "row" }, traceSelect, replayButton,
        h("span", { class: "hint" }, `仅列出${device}轨迹。手动演示后先点「完成任务」，再点「保存教师轨迹」。`))
    : h("p", { class: "hint" }, "当前平台服务尚未启用桌面录制，需重启服务并新建电脑会话。");

  const catalog = await api("/api/v1/catalog");
  if (token !== routeToken) return;
  const models = onlineDeviceModels(catalog.model_versions);
  const modelSelect = h("select", { disabled: !models.length }, models.length
    ? modelOptions(models, m => h("option", { value: m.version }, modelLabel(m)))
    : h("option", { value: "" }, "暂无在线模型"));
  const prompt = h("textarea", { rows: 3, maxlength: 4000, placeholder: "输入模型指令或手动示范的任务描述" });
  let promptTouched = false;
  prompt.addEventListener("input", () => { promptTouched = true; });
  const maxSteps = h("input", { type: "number", min: 1, max: 100, value: 30 });
  const temperature = h("input", { type: "number", min: 0, max: 2, step: 0.1, value: 0 });
  const voice = deviceDictation(prompt);
  const currentGoal = h("div", { class: "wide device-goal", hidden: true, "aria-live": "polite" });
  const mode = h("select", { "aria-label": "实时指令方式" },
    h("option", { value: "append" }, "追加要求"), h("option", { value: "replace" }, "更换目标"));
  const modeLabel = h("label", { hidden: true }, mode);
  const feedback = h("span", { class: "hint", role: "status" });
  let state = null, sending = false, stream = null, reconnectAt = 0, lastPush = 0;
  const start = h("button", { class: "primary", disabled: !models.length, onclick: async () => {
    if (sending || replaying || phoneStarting || apkInstalling || state.phone_agent_active) return;
    const live = state.status === "running";
    const instruction = prompt.value.trim();
    if (!instruction) { feedback.textContent = "请先输入指令。"; prompt.focus(); return; }
    if (live && !duplex) return;
    voice.abort();
    sending = true;
    updateButtons();
    const draft = prompt.value;
    const version = state.instruction_version;
    const body = live ? { instruction, mode: mode.value, version } : {
      model_version: modelSelect.value, instruction, max_steps: Number(maxSteps.value), temperature: Number(temperature.value) };
    try {
      const result = await post(live ? `${path}/agent/instruction` : `${path}/agent`, body);
      if (!result) { feedback.textContent = "未确认送达，请核对当前指令。"; return; }
      if (duplex && draft === prompt.value) prompt.value = "";
      mode.value = "append";
      feedback.textContent = live ? "已接收，将按更新后的指令继续。" : "";
      render(result);
    } finally {
      sending = false;
      updateButtons();
    }
  } }, "让模型操作");
  prompt.addEventListener("keydown", event => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing) {
      event.preventDefault();
      start.click();
    }
  });
  const stop = h("button", { class: "danger", onclick: async () => {
    voice.abort();
    const stopped = await post(`${path}/agent/stop`);
    if (stopped) render(stopped);
  } }, "停止 Console 模型");
  const phoneStart = h("button", { class: "primary", disabled: !models.length, onclick: async () => {
    if (replaying || running || phoneStarting || sending) return;
    voice.abort();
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
      field("模型", modelSelect, models.length ? "仅显示已上线的公共 H800 模型。" : "请先在资源页将模型上线到 H800，待上线后刷新此页。"),
      field("最大步数", maxSteps, "到步数自动停止"), field("temperature", temperature, "0 贪心，结果可复现"),
      currentGoal,
      h("label", { class: "wide" }, "指令", prompt),
      h("div", { class: "wide row" }, modeLabel, voice.button, voice.hint),
      h("div", { class: "wide hint" }, duplex ? "全双工 · 运行中可追加要求或更换目标，Ctrl / ⌘ + Enter 发送。" : "服务更新后可在运行中发送指令。", feedback),
      h("div", { class: "wide row" },
        h("div", { class: "row device-model-actions" }, start, stop, !desktop && [apkInstall, apkFile]),
        supportsPhoneAgent && [phoneStart, phoneStop], message),
      !desktop && h("div", { class: "wide hint" }, "通用 APK 上传仅安装、不启动，最大 50 MiB；与 Agent 运行互斥。", supportsPhoneAgent ? "手机 Agent 模式由服务端安装 APK、启用无障碍并注入 token；token 不经过浏览器，也不写入执行记录。两种 Agent 模式互斥。" : "手机 Agent 仅支持 Firecracker。")));

  view.replaceChildren(
    h("div", { class: "row" }, h("a", { href: "#/devices" }, "← 真机实测"), h("h2", {}, `设备 ${sandboxId}`), h("div", { class: "spacer" }),
      actionButton(`销毁${device}`, `销毁 ${sandboxId}？`, () => api(`/api/v1/devices/${encodeURIComponent(sandboxId)}/destroy`, { method: "POST" }), "#/devices")),
    h("div", { class: desktop ? "device-grid desktop" : "device-grid" },
      h("div", {}, statusLine, frame),
      h("div", { class: "device-side" },
        agentCard,
        h("div", { class: "card" }, h("h3", {}, "手动操作"), controls),
        h("div", { class: "card" }, h("h3", {}, "轨迹重放"), replayControls))),
    h("h3", {}, "执行记录"), stepsBox);

  const updateButtons = () => {
    const live = state.status === "running";
    start.disabled = sending || phoneStarting || replaying || apkInstalling || state.phone_agent_active
      || (live ? !duplex || state.done || state.step_count >= state.max_steps : !models.length);
    start.textContent = live && duplex ? "发送指令" : "让模型操作";
    modelSelect.disabled = running || !models.length;
    maxSteps.disabled = temperature.disabled = running;
    phoneStart.disabled = running || sending || phoneStarting || replaying || !models.length;
    phoneStop.disabled = !state.phone_agent_active;
    apkInstall.disabled = running || sending || apkInstalling || replaying;
    replayButton.disabled = traceSelect.disabled = running || sending || replaying;
    stop.disabled = !live;
  };
  const render = (d) => {
    if (token !== routeToken || (duplex && state && d.revision < state.revision)) return;
    const live = duplex && d.status === "running";
    const phoneActive = d.phone_agent_active === true;
    if (live && state?.status !== "running") {
      if (prompt.value.trim() === d.instruction) prompt.value = "";
      if (models.some(m => m.version === d.model_version)) modelSelect.value = d.model_version;
      maxSteps.value = d.max_steps;
    }
    if (!live && !prompt.value && (!promptTouched || state?.status === "running" || sending)) prompt.value = d.instruction || "";
    if (state?.status === "running" && !live) { feedback.textContent = ""; voice.abort(); }
    state = d;
    currentGoal.hidden = modeLabel.hidden = !live;
    if (live) currentGoal.textContent = `当前指令 #${d.instruction_version}：${d.instruction}`;
    prompt.placeholder = live ? "追加要求，或选择「更换目标」后输入新指令" : "输入模型指令或手动示范的任务描述";
    running = d.status === "running" || phoneActive;
    statusLine.replaceChildren(deviceBadge(d.status),
      phoneActive ? h("span", { class: "badge warning" }, "APK Agent 运行中") : "",
      h("span", { class: "muted" }, `${d.runtime_backend} · ${d.screen.width}×${d.screen.height} · 第 ${d.step_count} / ${d.max_steps} 步 · ${d.task_kind === "free" ? "自由模式" : d.task_kind}`),
      d.error ? h("span", { class: "error-text" }, d.error) : "");
    showFrame(d.screen_hash);
    stepsBox.replaceChildren(d.steps.length ? h("div", { class: "card" }, h("ol", { class: "devsteps" },
      d.steps.map((s) => h("li", {},
        h("div", { class: "row" }, h("strong", {}, `#${s.step}`), deviceSourceBadge(s.source),
          s.instruction_version ? h("span", { class: "hint" }, `指令 #${s.instruction_version}`) : null,
          s.invalid ? h("span", { class: "badge serious" }, "非法输出") : null,
          s.done ? h("span", { class: "badge good" }, "任务结束") : null,
          s.reward?.success ? h("span", { class: "badge good" }, "成功") : null,
          s.latency_ms != null ? h("span", { class: "muted" }, fmt.ms(s.latency_ms)) : null,
          h("span", { class: "spacer" }),
          h("button", { class: "danger", disabled: running || replaying, title: "只删除记录，不会撤销设备已执行的操作", onclick: async () => {
            if (replaying) return;
            await post(`/api/v1/devices/${encodeURIComponent(sandboxId)}/steps/${s.step}/delete`);
          } }, "删除")),
        s.thought ? h("div", { class: "secondary" }, s.thought) : null,
        h("div", { class: "mono" }, describeAction(s.action) || "（无动作）"),
        s.raw_output ? h("details", {}, h("summary", { class: "muted" }, "模型原文"), h("pre", { style: "white-space:pre-wrap" }, s.raw_output)) : null))))
    : h("div", { class: "card muted" }, "还没有执行步骤；点屏幕或让模型操作"));
    updateButtons();
    if (!live) { stream?.close(); stream = null; }
    if (live && !stream && window.EventSource && Date.now() >= reconnectAt) {
      const events = stream = new EventSource(`${path}/agent/events`);
      events.onmessage = e => {
        if (events !== stream) return;
        lastPush = Date.now();
        render(JSON.parse(e.data));
      };
      events.onerror = () => {
        events.close();
        if (events === stream) { stream = null; reconnectAt = Date.now() + 10000; }
      };
    }
  };
  const dispose = () => {
    stream?.close(); stream = null;
    voice.abort();
    window.removeEventListener("pagehide", dispose);
    window.removeEventListener("hashchange", dispose);
  };
  window.addEventListener("pagehide", dispose);
  window.addEventListener("hashchange", dispose);
  await poll(async () => {
    if (!state) render(initial);
    else if (!stream || stream.readyState !== EventSource.OPEN || Date.now() - lastPush > 5000) render(await api(path));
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

const guideDialog = document.querySelector("[data-guide-dialog]");
const guideBack = guideDialog.querySelector("[data-guide-back]");
const guideHistory = [];
let guideRequest = 0;

function scrollGuideTo(article, hash) {
  const id = decodeURIComponent(hash.slice(1));
  article.querySelector(`#${CSS.escape(id)}`)?.scrollIntoView({ block: "start" });
}

function rewriteGuideLinks(root, path) {
  const base = new URL(path, location.origin);
  for (const img of root.querySelectorAll("img")) {
    const url = new URL(img.getAttribute("src"), base);
    if (url.pathname.startsWith("/docs/images/")) img.src = `/console${url.pathname}`;
    img.loading = "lazy";
  }
  for (const a of root.querySelectorAll("a[href]")) {
    const href = a.getAttribute("href");
    if (/^https?:/i.test(href)) continue;
    const target = new URL(href, base);
    const next = target.pathname.slice(1);
    if (target.origin !== location.origin || !/^(README\.md|(?:android|mac)-agent\/README\.md|docs\/.+\.md)$/.test(next)) {
      a.removeAttribute("href");
      a.title = "仅在代码仓库中可用";
      continue;
    }
    // Keep the console hash route untouched, including for cross-article anchors.
    a.href = guideUrl(next) + target.hash;
    a.addEventListener("click", (event) => {
      event.preventDefault();
      if (next === path && target.hash) {
        scrollGuideTo(root, target.hash);
        return;
      }
      guideHistory.push({ path, top: guideDialog.scrollTop });
      openGuide({ path: next, hash: target.hash });
    });
  }
}

function guideUrl(path) {
  return path === "README.md" ? "/console/readme" : `/console/guide/${path}`;
}

// Linked cells must remain directly clickable, not hidden inside a preview button.
function compactGuideTables(article) {
  for (const node of article.querySelectorAll("table")) {
    const headers = [...node.querySelectorAll("th")].map(th => th.textContent);
    for (const td of node.querySelectorAll("td")) {
      if (td.querySelector("a[href]")) continue;
      const label = headers[td.cellIndex] || "使用教程";
      const image = td.querySelector("img");
      const full = h("div", { class: "readme" }, ...td.childNodes);
      const preview = image ? h("img", { class: "thumb", src: image.src, alt: image.alt || label, loading: "lazy" }) : full.textContent;
      td.replaceChildren(cellPreview(label, preview, () => full));
    }
    const scroll = h("div", { class: "table-scroll" });
    node.replaceWith(scroll);
    scroll.append(node);
  }
}

async function openGuide({ path = "README.md", hash = "", top = 0 } = {}) {
  const request = ++guideRequest;
  const content = guideDialog.querySelector("[data-guide-content]");
  guideBack.hidden = !guideHistory.length;
  if (!guideDialog.open) guideDialog.showModal();
  content.replaceChildren(h("p", { class: "muted" }, "加载中…"));
  try {
    const [markdown] = await Promise.all([
      fetch(guideUrl(path), { credentials: "same-origin", cache: "no-store" }).then((r) => {
        if (r.redirected) throw new Error("登录已过期，请刷新页面重新登录");
        if (!r.ok) throw new Error(`${path} 加载失败（${r.status}）`);
        return r.text();
      }),
      guideLibs ||= Promise.all([loadScript("/console/static/vendor/marked.min.js"), loadScript("/console/static/vendor/mermaid.min.js")]),
    ]);
    if (request !== guideRequest) return;
    // Escape raw HTML so only Markdown-generated tags reach the DOM.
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
    rewriteGuideLinks(article, path);
    compactGuideTables(article);
    content.replaceChildren(article);
    const dark = document.documentElement.dataset.theme !== "light";
    window.mermaid.initialize({ startOnLoad: false, securityLevel: "strict", theme: dark ? "dark" : "default" });
    await window.mermaid.run({ nodes: article.querySelectorAll(".mermaid"), suppressErrors: true });
    if (request !== guideRequest) return;
    if (hash) scrollGuideTo(article, hash);
    else if (top) guideDialog.scrollTop = top;
  } catch (error) {
    if (request === guideRequest) content.replaceChildren(h("p", { class: "error-text" }, error.message));
  }
}

guideBack.addEventListener("click", () => openGuide(guideHistory.pop()));
guideDialog.addEventListener("close", () => {
  guideRequest++;
  guideHistory.length = 0;
});
document.querySelector("[data-guide-open]").addEventListener("click", () => openGuide());


// ---------------------------------------------------------------- RSI rounds

// Each round: diagnose a paired evaluation -> record weak tasks (GPT, Opus backup) -> build ->
// continue-train the base one epoch -> paired evaluation against the base -> verdict. The long steps run
// in scripts/rsi_round.py on the control host; this page starts them and shows their state.
const RSI_BUCKETS = { never: "答错", timeout: "超时", flaky: "抖动", solid: "稳定" };
// Failures split into wrong answers and step-limit timeouts, e.g. "0/4（3 答错，1 超时）".
const rsiScore = (ok, n, timeout, invalid = 0) => `${ok}/${n}（${n - ok - timeout - invalid} 答错，${timeout} 超时，${invalid} 格式错误）`;
const RSI_NEXT = { PAUSED: "record", DIAGNOSED: "record", RECORDED: "build", REVIEWED: "build", BUILT: "train" };
const RSI_STEPS = [
  ["第一步", "选择模型与评测", "选择基座模型和已结束的正式评测，诊断并新建一轮。"],
  ["第二步", "诊断与核对靶题", "核对需要补强的技能和示范数。没有修改就可以直接开始录制。"],
  ["第三步", "教师录制", "录制完成后自动进入质量审核。"],
  ["第四步", "自动质量审核", "先校验轨迹，再由单个教师逐步审核候选示范，无需人工审批。"],
  ["第五步", "构建、训练与合并", "从通过审核的示范构建训练集，训练并合并完整权重。"],
  ["第六步", "同场评测", "等待各模型在同一请求中完成评测。"],
  ["第七步", "裁决与采纳", "按题比较底座和新模型；对照实验不替换底座。"],
];
const RSI_NEXT_LABEL = { record: "第三步：开始录制", build: "第四步：自动审核并继续构建", train: "第五步：提交训练及评测", follow: "继续跟踪训练与评测" };

function rsiStep(r) {
  if (!r) return 1;
  if (r.status === "EVALUATING") return r.evaluation_finished && !r.decision?.invalid && !r.decision?.old_recheck ? 7 : 6;
  return ({ DIAGNOSING: 2, DIAGNOSED: 2, RECORDING: 3, PAUSED: 3, RECORDED: 4, REVIEWING: 4,
    REVIEWED: 4, BUILDING: 5, BUILT: 5, SUBMITTED: 5, PROMOTED: 8, ROLLED_BACK: 8 })[r.status] ?? null;
}

function rsiFlow(r) {
  const current = rsiStep(r);
  const message = r?.status === "PAUSED" ? "录制已暂停，可以从断点恢复。"
    : r?.status === "DIAGNOSING" ? "正在诊断失败轨迹，请等待诊断完成后核对靶题。"
    : r?.status === "RECORDED" ? "录制已完成，正在转入自动质量审核。若中断，可点击第四步继续。"
    : r?.status === "EVALUATING" && r.decision?.old_recheck ? "旧题保护：需手动同场复验一次，或取消本轮。"
    : r?.status === "EVALUATING" && r.decision?.invalid ? "评测无效，排障后需重跑成对评测。"
    : r?.status === "FAILED" ? "本轮失败，请查看下方原因并选择重试阶段。"
    : r?.status === "CANCELED" ? "本轮已取消。"
    : current > RSI_STEPS.length ? `本轮已结束：${r.status === "PROMOTED" ? "已采纳新模型" : "保留原底座"}。`
    : current ? RSI_STEPS[current - 1][2] : "请查看轮次状态。";
  return h("section", { class: "card", "aria-label": "RSI 迭代步骤" },
    h("ol", { class: "rsi-flow" }, RSI_STEPS.map(([number, label], index) => {
      const active = current === index + 1;
      const missing = index === 3 && current > 4 && !r.diagnosis?.visual_progress?.finished && !r.diagnosis?.review_sha256;
      const done = current > index + 1 && !missing;
      return h("li", { class: done ? "done" : "", "aria-current": active ? "step" : null },
        h("span", {}, number, missing ? " · 无记录" : done ? " ✓" : active ? " · 当前" : ""), h("strong", {}, label));
    })), h("div", { class: "secondary" }, message));
}

const practiceLabels = {
  tool:'工具调用', arguments:'工具参数', decision:'决策结构', memory:'记忆更新', terminal:'终态核验',
  truncation:'生成截断', budget:'输出预算', runtime:'执行器拒绝', grounding:'控件定位', observation:'视觉反馈',
  planning:'子目标规划', completion:'完成判断', recovery:'失败恢复', long_workflow:'长程操作', feasibility:'可行性判断',
};
function practiceNames(codes) {
  return (codes || []).map(k => practiceLabels[k] || k).join(' · ') || '–';
}
function rsiAuditEvidence(a) {
  if (!a) return null;
  const counts = values => Object.entries(values).map(([k,n]) => `${practiceLabels[k] || k} ${n}`).join(' · ') || '无';
  return h('div', {class:'hint'},
    h('p', {}, `${a.revision} · ${a.trials} 次有效判分 · ${a.steps} 步 · 长度告警 ${a.warnings} 步（不单独计失败） · 确认截断 ${a.truncated} 步`),
    h('p', {}, `拒绝阶段：${counts(a.rejections)}。截断和拒绝可能重叠。`),
    h('p', {}, `建议练习方向（每次失败取一项，非因果结论）：${counts(a.needs)}`));
}

function rsiSetupCard(title, roundType, base, source, ...content) {
  return h('div', {class:'card rsi-setup'},
    h('div', {class:'row'}, title, roundType),
    h('section', {class:'settings-group'}, h('div', {class:'form'}, field('基座模型', base), field('诊断用评测', source))),
    ...content);
}

const desktopStages = {
  diagnose:['新建一轮并诊断', '绑定本次评测，生成独立训练题型计划。不会调用教师或录制。'],
  review:['教师视觉复审', '向视觉教师发送失败题面、截图与动作。仅保留通用技能代码，不启动录制。'],
  record:['开始录制并自动质审', '调用教师录制独立训练题型并逐步审核，不会自动发布或训练。'],
  pause:['暂停录制', '停止发起新的录制。'], resume:['继续录制', '恢复教师调用、录制与审核。'],
  preview:['预览训练集', '核验审核记录并组装预览，不发布。'],
  publish:['发布训练集', '将预览通过的数据发布到 CFS 并登记到平台，不启动训练。'],
  train:['提交训练与合并', '提交 H800 续训，消耗算力。不会自动评测。'],
  evaluate:['提交同场评测', '训练和合并完成后，提交双模型 347 题 H800 评测，消耗算力。'],
  verdict:['核对并裁决', '核验同场证据及退化指标，不自动更换基座。'],
  adopt:['采纳新基座', '归档本轮，将候选权重和数据集设为下一轮桌面基线。'],
  retain:['保留原基座', '归档本轮，不更换桌面基线。'],
};

function desktopRsiProgress(s) {
  const r = s.round, d = r.decision;
  const step = d && !d.invalid ? 7 : r.status === 'EVALUATING' ? 6 : r.status !== 'DIAGNOSED' || r.preview ? 5
    : s.ready ? 4 : s.recording_started || s.paused || ['record','resume'].includes(s.stage) ? 3 : 2;
  const flow = h('ol', {class:'rsi-flow'}, RSI_STEPS.map(([num, label], i) =>
    h('li', {class:i+1 < step ? 'done' : '', 'aria-current':i+1 === step ? 'step' : null},
      h('span', {}, num, i+1 < step ? ' ✓' : i+1 === step ? ' · 当前' : ''), h('strong', {}, label))));
  return h('div', {}, flow,
    h('div', {class:'row'}, h('strong', {}, `质审合格 ${s.accepted}/${s.target} · 新增 ${s.rows} 步`),
      h('a', {href:`#/evaluations/${r.source}`}, '已绑定评测'),
      r.run_id && h('a', {href:`#/runs/${r.run_id}`}, '查看训练'),
      r.eval_id && h('a', {href:`#/evaluations/${r.eval_id}`}, '查看同场评测')),
    h('details', {}, h('summary', {}, `查看训练题型与专项方向 · ${r.reviews ? '已视觉复审' : '未做可选视觉复审'}`),
      table([{label:'独立训练题型',render:k=>k}, {label:'专项方向',render:k=>practiceNames(r.focus[k])},
        {label:'逐步质审',render:k=>({accepted:'合格',gap:'未通过'})[r.progress[k]?.status] || '待录制'},
        {label:'新增步数',render:k=>r.progress[k]?.rows ?? '–'}], r.selected)),
    r.preview && h('p', {}, `训练集 ${r.preview.rows} 步，新增 ${r.preview.new_rows} 步 · ${r.dataset || '仅预览，未发布'}`),
    r.candidate && h('p', {}, `候选模型：${r.candidate}`),
    d && h('p', {class:d.eligible ? '' : 'error-text'}, d.invalid ? `同场证据不全，缺 ${d.missing.length} 对，不能采纳。`
      : `${d.eligible ? '满足采纳条件' : '保留原基座'} · 新过 ${d.up} · 回退 ${d.down} · 双侧 p=${d.p.toPrecision(3)}`,
      ' ', d.reasons.join('；')));
}

function desktopRsiPanel(evaluations) {
  const path = '/api/v1/rsi/osworld/v7';
  const title = h('strong', {}, 'OSWorld · 新建迭代'), roundType = h('span', {class:'badge'}, 'V7 原生工具');
  const model = h('select', {disabled:true, title:'当前桌面基座，由裁决与采纳更新'});
  const source = h('select', {disabled:true, 'aria-label':'桌面同场评测'});
  const report = h('div'), progress = h('div'), message = h('div', {role:'status'});
  const reference = h('span'), next = h('span', {class:'secondary'}), controls = h('div', {class:'row rsi-next'});
  const history = h('details', {hidden:true});
  let state, digest, snapshot, sequence = 0, request = 0, busy = false;
  function render(d) {
    const c = d.comparison, r = d.regular;
    const signed = n => n > 0 ? `+${n}` : String(n);
    const metrics = [['满步未通过', 'timeout'], ['主动结束未通过', 'failed_stop'], ['无效输出', 'invalid_output']];
    report.replaceChildren(h('section', {class:'rsi-estimate'},
      h('div', {class:'row'}, h('strong', {}, `通过 ${d.counts.ok || 0} 题`),
        h('span', {}, `环境异常 ${d.counts.infra || 0} · 证据不足 ${d.incomplete_evidence || 0}`)),
      h('div', {class:'rsi-tiers'}, metrics.map(([label, key]) => h('div', {},
        h('span', {}, label), h('strong', {}, `${d.counts[key] || 0} 题`)))),
      c?.complete ? h('p', {}, `同场对比 ${c.against}（仅诊断，不晋级）：新过 ${c.up} · 回退 ${c.down} · 净 ${signed(c.net)}（普通 ${signed(c.regular.net)}，不可行 ${signed(c.infeasible.net)}）· 双侧 p=${c.p.toPrecision(3)}`)
        : h('p', {class:'error-text'}, `同场证据不全（缺 ${c?.missing ?? '–'} 对），仅供诊断，不允许建轮或晋级。`),
      (c?.excluded || []).map(x => h('p', {class:'hint'}, `${x.domain} · ${x.version} · ${x.reason === 'infra' ? '环境异常' : '轨迹证据不足'} ${x.count} 题`)),
      d.audit?.revision !== 'audit-v2' && h('p', {class:'error-text'}, '缺少 audit-v2 审计证据，不能建轮。'),
      rsiAuditEvidence(d.audit),
      h('details', {}, h('summary', {}, '查看领域明细与补录建议'),
        h('p', {}, `${d.version} · 满步未通过中，同画面连续重复 ≥3 次 ${d.stuck} 题。`),
        r && h('p', {}, `完整证据：普通题通过 ${r.ok || 0}/${r.tasks || 0} · 官方不可行题通过 ${d.infeasible.ok}/${d.infeasible.tasks}。普通题满步失败 ${r.timeout || 0}，其中连续相同操作 ≥10 次 ${r.repeated_action || 0}，同屏同操作累计 ≥5 次 ${r.revisited || 0}（可重叠）。`),
        table([{label:'领域',key:'domain'}, {label:'题数',key:'tasks',num:true},
          ...[['ok','通过'],['stuck','循环超时'],['failed_stop','结束未通过'],['false_infeasible','误判不可行'],['invalid_output','执行拒绝']]
            .map(([key,label]) => ({label,num:true,render:r => r[key] || 0})),
          ...(c?.complete ? [{label:'新过 / 回退',render:r => `${c.by_domain[r.domain].up} / ${c.by_domain[r.domain].down}`}] : []),
          {label:'建议优先补录（相关题数）',render:r => r.priority.map(k=>`${practiceLabels[k] || k} ${r.needs?.[k] ?? ''}`).join(' · ') || '–'},
          {label:'建议恢复配额',key:'recovery_quota',num:true}], d.domains))));
    digest = c?.complete && d.audit?.revision === 'audit-v2' ? d.preview_digest : null;
  }
  async function analyze() {
    const id = ++sequence, eval_id = source.value;
    digest = null;
    report.replaceChildren();
    message.replaceChildren();
    if (!eval_id || state.round) { sync(); return; }
    message.textContent = '正在只读核对配对与审计证据…';
    sync();
    try {
      const result = await api('/api/v1/rsi/osworld/diagnosis?' + new URLSearchParams({eval_id,version:state.base}));
      if (id !== sequence) return;
      render(result);
      message.replaceChildren();
    } catch (e) {
      if (id === sequence) message.replaceChildren(h('span', {class:'error-text'}, e.message));
    } finally { if (id === sequence) sync(); }
  }
  source.onchange = analyze;
  async function start(stage) {
    if (busy || !state.actions.includes(stage) || (stage === 'diagnose' && !digest)) return;
    const [label, warning] = desktopStages[stage];
    if (!confirm(`${label}？${warning}`)) return;
    const params = new URLSearchParams({number:state.number, confirm:stage});
    if (stage === 'diagnose') {
      params.set('eval_id', source.value);
      params.set('base', state.base);
      params.set('preview_digest', digest);
    }
    busy = panel.inert = true;
    message.replaceChildren();
    try { await api(`${path}/${stage}?${params}`, {method:'POST'}); }
    catch (e) { message.replaceChildren(h('span', {class:'error-text'}, e.message)); }
    finally { busy = panel.inert = false; await refresh(); }
  }
  function sync() {
    const s = state, r = s.round;
    source.disabled = !!r || s.running || !source.value;
    const stages = r ? s.actions : ['diagnose'];
    controls.replaceChildren(...stages.map((k,i) => h('button', {class:i ? '' : 'primary',
      disabled:!s.actions.includes(k) || (k === 'diagnose' && !digest), onclick:()=>start(k)}, desktopStages[k][0])));
    if (!r && source.value && !s.running) controls.append(h('button', {onclick:analyze}, '重新预览'));
    next.textContent = s.running ? `${desktopStages[s.stage]?.[0] || '操作'}执行中…` : !r
      ? !source.value ? '请先完成当前基座与对照模型的同场评测。' : digest ? '建轮后核对计划，再决定是否调用教师。' : '需完整配对和 audit-v2 审计证据。'
      : s.actions.includes('review') ? '可先进行教师视觉复审。开始录制后不能再复审。'
      : ['BUILT','SUBMITTED'].includes(r.status) ? '提交前必须完成对应的节点与协议核验。'
      : !stages.length ? '没有可执行的阶段，请核对录制结果。' : '';
    controls.append(next);
  }
  const advanced = h('details', {class:'rsi-advanced'}, h('summary', {}, '高级设置',
    h('span', {class:'secondary'}, '桌面原生策略 · audit-v2')),
    h('p', {}, '对照模型：', reference, '。347 题，每题 1 次，固定 50 步，温度 0，seed 0。'),
    h('p', {}, '按领域选择最多 3 个独立训练题型，每个录制 1 条合格示范；不复制评测实例。'),
    h('p', {}, 'LoRA 续训 1 轮，学习率 1e-5，有效 batch 16。净提升为正、双侧 p < 0.05 且各退化指标不超过基座的 1.1 倍才可采纳。'));
  const panel = rsiSetupCard(title, roundType, model, source, report, advanced, progress, message, controls, history);
  async function refresh() {
    const id = ++request;
    try {
      const s = await api(path), r = s.round;
      if (id !== request || busy) return;
      const json = JSON.stringify(s);
      if (snapshot === json) return;
      const changed = state?.number !== s.number || state?.round?.source !== r?.source;
      if (!Array.isArray(s.actions)) throw new Error('请同步升级桌面 RSI 控制面');
      if (state && state.number !== s.number) {
        const latest = await api('/api/v1/evaluations');
        if (id !== request || busy) return;
        evaluations = latest;
      }
      state = s;
      if (changed) {
        ++sequence;
        digest = null;
        report.replaceChildren();
        message.replaceChildren();
        model.replaceChildren(h('option', {value:s.base}, s.base));
        reference.textContent = s.reference;
        const options = evaluations.filter(e => e.status === 'FINISHED' && e.runtime_backend === 'osworld' &&
          e.task_set.length === 347 && e.max_steps === 50 && e.seeds?.length === 1 && e.seeds[0] === 0 &&
          e.trials_per_task === 1 && e.temperature === 0 && e.step_budget === 'fixed' && e.model_versions.length === 2 &&
          e.model_versions.includes(s.base) && e.model_versions.includes(s.reference) && (!s.source_run || e.run_id === s.source_run));
        if (r) {
          source.replaceChildren(h('option', {value:r.source}, options.find(e=>e.eval_id===r.source)?.name || r.source));
          render(r.diagnosis);
        } else {
          source.replaceChildren(...(options.length ? options.map(e => h('option', {value:e.eval_id}, e.name || e.eval_id)) :
            [h('option', {value:''}, '没有可用评测')]));
          analyze();
        }
        history.hidden = !s.history.length;
        if (!history.hidden) history.replaceChildren(h('summary', {}, `桌面历史轮次 · ${s.history.length}`),
          table([{label:'轮次',key:'number'}, {label:'基座',key:'base'}, {label:'候选',key:'candidate'},
            {label:'裁决',render:v=>v.adopted ? '已采纳' : '保留原基座'},
            {label:'训练',render:v=>h('a',{href:`#/runs/${v.run_id}`},'查看训练')},
            {label:'评测',render:v=>h('a',{href:`#/evaluations/${v.eval_id}`},'同场评测')}], s.history));
      }
      title.textContent = r ? `OSWorld · 第 ${s.number} 轮` : 'OSWorld · 新建迭代';
      roundType.textContent = 'V7 原生工具 · ' + (s.running ? '执行中' : s.paused ? '已暂停' : !r ? '当前基线'
        : r.status === 'REVIEWED' ? '待采纳' : r.status === 'DIAGNOSED' && s.ready ? '质审完成' : STATUS[r.status]?.[1] || r.status);
      const open = progress.querySelector('details')?.open;
      progress.replaceChildren();
      if (r) {
        progress.append(desktopRsiProgress(s));
        if (open) progress.querySelector('details').open = true;
      }
      if (s.last_error) progress.append(h('p',{class:'error-text'},s.last_error));
      sync();
      snapshot = json;
    } catch (e) {
      if (id !== request) return;
      ++sequence;
      snapshot = state = null;
      source.disabled = true;
      progress.replaceChildren(h('span', {class:'error-text'}, `无法读取 V7 状态：${e.message}`));
      controls.replaceChildren();
    }
  }
  return {panel,refresh};
}

async function rsiPage() {
  const [catalog, evaluations, champion, recipes, policies] = await Promise.all([
    api("/api/v1/catalog"), api("/api/v1/evaluations"), api("/api/v1/rsi/champion"), loadRecipes(), api(strategyPath).catch(() => null)]);
  const models = catalog.model_versions;
  const list = h("div", { class: "card", hidden: true });
  const desktop = desktopRsiPanel(evaluations);
  view.replaceChildren(pageHeading("SELF-IMPROVEMENT / 06", "RSI 迭代"), desktop.panel, rsiForm(models, evaluations, champion, recipes, catalog, policies),
    list);
  await poll(async () => {
    const [rounds] = await Promise.all([api("/api/v1/rsi/rounds"), desktop.refresh()]);
    if (!rounds.length) { list.hidden = true; return; }
    list.hidden = false;
    list.replaceChildren(h('strong', {}, '已有轮次 · 点击继续'), table([
      { label: "轮次", render: (r) => h("a", { href: `#/rsi/${r.round_id}`, title: r.round_id }, r.round_id) },
      { label: "状态", render: (r) => badge(r.status) },
      { label: "基座模型", key: "base_version" },
      { label: "靶题", num: true, render: (r) => r.targets.length },
      { label: "新模型", key: "model_version" },
      { label: "Δ 成功率", num: true, render: (r) => (r.decision ? `${(r.decision.delta * 100).toFixed(1)} pt` : "–") },
      { label: "创建时间", render: (r) => fmt.time(r.created_at) },
    ], rounds, { onClick: r => { location.hash = `#/rsi/${r.round_id}`; } }));
  }, 5000);
}

function autoRecipeSummary(inputs, result) {
  const previous = inputs.previous;
  return h('div', {class:'recipe-overview'},
    h('strong', {}, result ? '自动配方 · 已冻结' : '自动配方 · 质检后生成'),
    h('p', {class:'hint'}, previous ? ['底座训练：', h('a', {href:`#/runs/${previous.run_id}`}, previous.run_id),
      ` · 峰值 ${previous.learning_rate ?? '未知'} · ${previous.epochs ?? '未知'} epoch · ${previous.schedule}`] : '未找到可继承的底座 SFT，使用保守起点。'),
    h('p', {class:'hint'}, `完整计分 ${inputs.tasks} 题，成功 ${inputs.successes}/${inputs.trials} 次，${inputs.zero_tasks} 题全错。`,
      inputs.history_ids.length ? `历史同场对照 ${inputs.history_ids.length} 组，${inputs.regressed_tasks} 道旧题累计丢失至少两次成功。` : '暂无有效历史对照。'),
    result ? [h('p', {}, `新增 ${result.new_rows} 行，最终训练 ${result.rows} 行。${result.reasons.join('；')}。`),
      rsiRecipeSummary(result.config), h('details', {}, h('summary', {}, '查看曝光、难度分布和学习率曲线'), planReport(result.plan))]
      : h('p', {class:'hint'}, '按实际新增量和难度分布决定 1–2 轮、峰值学习率和分阶段采样。余弦衰减，全行覆盖，梯度裁剪不超过 1。'));
}

function rsiRecipeSummary(c) {
  const plan = c.sft_plan || {};
  const sampling = ({ original: "原始分布", adaptive: "自适应课程", curriculum: "固定比例课程", task_balanced: "按任务均衡" })[plan.sampling || "original"];
  const schedule = ({ cosine: "余弦", linear: "线性", staged: "分段", constant: "恒定" })[plan.schedule || "constant"];
  const percent = value => `${Number(((value || 0) * 100).toFixed(2))}%`;
  const item = (name, value) => h("div", {}, h("dt", {}, name), h("dd", {}, value));
  return h("div", { class: "recipe-overview" },
    h("dl", {}, item("采样", `${sampling} · ${c.epochs} epoch`),
      item("学习率", `${c.learning_rate} · ${schedule} · 预热 ${percent(plan.warmup_ratio)}`),
      item("有效 batch", `${c.batch_size} × ${c.gradient_accumulation} = ${c.batch_size * c.gradient_accumulation}`),
      item("梯度裁剪", c.max_grad_norm ?? "不裁剪")),
    h("details", {}, h("summary", {}, "查看全部训练参数"),
      h("dl", {}, item("微调与输出", `LoRA + merger · ${c.output_format}`),
        item("打乱 / seed", `${c.shuffle ? "是" : "否"} / ${c.seed}`),
        item("缓存 / 梯度检查点", `${c.cache_preprocessed ? "开" : "关"} / ${c.gradient_checkpointing ? "开" : "关"}`),
        item("续训状态", c.resume_every_updates ? `每 ${c.resume_every_updates} 次更新` : "仅 epoch 末"),
        item("保留模型", c.checkpoint_every ? `每 ${c.checkpoint_every} 个 epoch` : "仅最终模型"),
        ["linear", "cosine"].includes(plan.schedule) ? item("最低学习率 / 峰值", percent(plan.min_lr_ratio)) : null,
        item("全覆盖 / 单行曝光上限", `${plan.cover_all === false ? "否" : "是"} / ${plan.max_exposure ?? "不限"}`),
        item("纠错步权重", plan.correction_weight ?? "沿用数据值")),
      (plan.stages || []).map((stage, i) => h("p", { class: "hint" }, `阶段 ${i + 1}（${stage.percent}%）`,
        plan.schedule === "staged" ? `学习率 ×${stage.lr_factor} · ` : "",
        plan.sampling === "adaptive" || plan.sampling === "curriculum" ? Object.entries(SFT_BUCKETS).map(([key, title]) =>
          `${title} ${stage.multipliers ? `${stage.multipliers[key] ?? 1}×` : `${stage.mix[key] ?? 0}%`}`).join(" · ") : ""))));
}

const strategyPath = '/api/v1/rsi/strategies';
const strategyLabels = {
  p0: 'P0 · 持续失败 / 无回放', p1: 'P1 · 持续失败 / 有回放', p2: 'P2 · 其余全错题',
  primary: '主教师', fallback: '备用教师', attempts_per_seed: '每个 seed 最多尝试', failed_seeds: '失败 seed 上限',
  workers: 'Firecracker 并发', emulator_workers: 'Emulator 并发', replay_fraction: '每题回放比例',
  protected_rows_per_new_row: '保护回放上限 / 新增行', max_new_rows_per_task: '每题新增行上限',
  include_flaky: '补录低稳定题', correction_weight: '接管纠错权重', memory_rebuild: '记忆重建视图', same_state: '同状态教师纠错', recipe: '训练配方',
};
const strategyPercents = new Set(['replay_fraction', 'protected_rows_per_new_row']);
const strategyLabel = s => s.version ? `#${s.version} · ${s.name}` : '内置分级策略';
function strategyValue(key, value, automatic = false) {
  if (key === 'recipe') return value ? recipeLabel(value) : automatic ? '自动生成' : '默认 LoRA 续训';
  if (strategyPercents.has(key)) return `${fmt.num(value * 100, 4)}%`;
  return typeof value === 'boolean' ? (value ? '开启' : '关闭') : String(value);
}
function strategyDiff(before, after, automatic) {
  return Object.entries(strategyLabels).filter(([key]) => key === 'recipe'
    ? strategyValue(key, before[key]) !== strategyValue(key, after[key]) : before[key] !== after[key])
    .map(([key, name]) => `${name}：${strategyValue(key, before[key], automatic)} → ${strategyValue(key, after[key], automatic)}`);
}
function gateText(g) {
  return `净涨至少 ${g.regression_task_margin} 题，超时不超过底座 ${g.max_timeout_growth}×，允许剔除 ${fmt.pct(g.max_dropped_task_rate)}。` +
    `靶题净涨须为正，旧题成功率下降不超过 ${fmt.pct(g.max_old_rate_drop)}，检查 4/4 变 0/4。` +
    (g.max_repeat_timeout_growth ? `连续重复 ≥5 / ≥10 步的超时次数均不得超过底座 ${g.max_repeat_timeout_growth}×。` : '');
}
function strategyPreview(plan) {
  const tiers = ['P0', 'P1', 'P2'].map((tier, i) => {
    const rows = plan.targets.filter(t => t.priority === tier);
    return h('div', {}, h('span', {}, ['缺少示范', '已有示范，仍未通过', '其他未通过'][i]),
      h('strong', {}, `${rows.length} 题`), ` × ${plan.config[tier.toLowerCase()]} 条`);
  });
  return h('section', {class: 'rsi-estimate'},
    h('div', {class: 'row'}, h('strong', {}, `${plan.targets.length} 道题需要补强`),
      h('span', {}, `计划录制 ${plan.planned} 条示范`)),
    h('div', {class: 'rsi-tiers'}, tiers),
    rsiAuditEvidence(plan.audit),
    h('p', {}, plan.config.same_state ? `同状态教师纠错已开启 · ${plan.targets.filter(t=>t.repeat_timeout).length} 道重复超时题优先。录制时需确认学生服务和历史共享。` : '仅录制原生教师示范；只处理自然出现的失败，不人为制造错误。'),
    plan.recipe_inputs ? autoRecipeSummary(plan.recipe_inputs) : null,
    h('details', {}, h('summary', {}, '查看题目、分级依据与回放数据'),
      h('p', {}, plan.sources.length === 2 ? '两场评测中所有模型都没做对的题，按有无合格示范分为 P1 和 P0。其余为 P2。' : '单场 V7 按 P2 分配，专项依据来自当前模型的已计分步骤。',
        plan.sources.map(s => [' ', h('a', {href:`#/evaluations/${s.eval_id}`}, fmt.short(s.eval_id))])),
      h('p', {}, `${plan.dataset} · ${plan.replay_tasks} 题，${plan.replay_episodes} 条可回放，已排除 ${plan.holdout} 条留出轨迹。`),
      h('p', {}, `记忆模板：${plan.memory_profile || '常规'} · 旧版协议标记：${plan.eval_memory_compat || '无'}。实际入集量以质检为准。`),
      table([{label:'优先级', key:'priority'}, {label:'题型',key:'task'}, {label:'合格回放',key:'replay_count',num:true},
        {label:'专项方向',render:t=>practiceNames(t.focus)}, {label:'计划示范',key:'seeds',num:true}, {label:'环境',render:t=>runtimeLabel(t.runtime_backend)}], plan.targets)));
}

function rsiRecipeChoices(recipes, model) {
  if (model?.metrics?.output_format !== 'android-tool-v7') return [];
  return recipes.filter(r => rsiCompatible(r.config) && r.config.sft_plan?.correction_weight == null);
}

function rsiForm(models, evaluations, champion, recipes, catalog, policies) {
  if (!policies) return h('div', {class:'card'}, '暂时无法读取策略，请刷新重试。已有轮次仍可查看。');
  const formal = fullWeightModels(models).filter(m => m.metrics?.output_format === 'android-tool-v7' && m.metrics?.tool_revision === 'decision-v1');
  if (!formal.length) return h('div', {class:'card'}, '暂无可用的 Android V7 合并权重');
  const base = h('select', {}, formal.map(m => h('option', {value:m.version}, modelLabel(m))));
  if (formal.some(m => m.version === champion.version)) base.value = champion.version;
  const evalSelect = h('select'), roundType = h('span', {class:'badge'});
  const hasFlaky = Object.hasOwn(policies.defaults, 'include_flaky');
  const versions = [{version:0, name:'内置分级策略', config:policies.defaults}, ...policies.versions.map(s=>({...s,config:{...(hasFlaky ? {include_flaky:false}:{}),...s.config}}))];
  const option = s => h('option', {value:String(s.version)}, strategyLabel(s));
  const selected = h('select', {}, versions.map(option));
  const compare = h('select', {}, versions.map(option));
  const name = h('input', {'aria-label':'策略版本名称', maxLength:80, placeholder:'新版本名称'});
  const diff = h('div', {class:'hint'}), state = h('span', {class:'secondary'});
  const recipe = h('select'), recipeSummary = h('div'), editorHost = h('div');
  const flaky = h('input', {type:'checkbox'});
  const sameState = h('input', {type:'checkbox'}), memory = h('input', {type:'checkbox'});
  const controls = {};
  const setting = key => {
    const schema = policies.fields[key], pct = strategyPercents.has(key);
    const input = controls[key] = schema.enum ? h('select', {}, schema.enum.map(v => h('option', {value:v}, v))) :
      h('input', {type:'number', min:schema.minimum * (pct ? 100 : 1), max:schema.maximum * (pct ? 100 : 1),
        step:schema.type === 'integer' ? 1 : 'any', required:true});
    return field(strategyLabels[key] + (pct ? '（%）' : ''), input);
  };
  const parameters = h('details', {class:'strategy-settings'}, h('summary', {}, '示范数量、教师与回放'),
    settingsGroup('每题目标示范数 · 2–6 条', ...['p0','p1','p2'].map(setting)),
    settingsGroup('教师与重试', ...['primary','fallback','attempts_per_seed','failed_seeds','workers','emulator_workers'].map(setting)),
    settingsGroup('回放与新增样本', ...['replay_fraction','protected_rows_per_new_row','max_new_rows_per_task','correction_weight'].map(setting)),
    hasFlaky && h('label', {class:'row'}, flaky, '同时补录完整判分 1/4、2/4 的低稳定操作题（默认关闭）'),
    h('p', {class:'hint'}, '仅使用 V7 原生录制与已审核回放；不转换旧标签，不重建记忆。'));
  const result = h('div'), message = h('div', {role:'status'});
  const patchRecorder = () => formal.find(m => m.version === base.value)?.metrics?.memory_profile === 'structured-v4-patch';
  const version = select => {
    const strategy = versions.find(s => String(s.version) === select.value);
    return patchRecorder() ? {...strategy, config:{...strategy.config, same_state:false, memory_rebuild:false}} : strategy;
  };
  let editor, compatible, plan = null, busy = false, missing = false;
  function setupRecipes(ref) {
    const model = formal.find(m => m.version === base.value);
    compatible = rsiRecipeChoices(recipes || [], model);
    recipe.replaceChildren(h('option', {value:''}, policies.auto_recipe_version ? '自动生成 · 质检后确定' : '默认 LoRA 续训'), compatible.map(recipeOption));
    recipe.value = ref ? recipeLabel(ref) : '';
    missing = !!ref && !recipe.value;
    if (missing) recipe.prepend(h('option', {selected:true, disabled:true, value:'missing'}, '原配方不可用，请重新选择'));
    editorHost.replaceChildren();
    editor = null;
    if (recipes && catalog.sft_sampling_modes?.includes('adaptive')) {
      editor = runForm(catalog, compatible, saved => {
        recipes.unshift(saved);
        recipe.options.add(recipeOption(saved), 1);
        recipe.value = recipeLabel(saved);
        missing = editor.open = false;
        changed();
      }, model?.metrics?.output_format === 'android-tool-v7');
      editor.addEventListener('toggle', sync);
      editor.addEventListener('recipe-settled', sync);
      editorHost.append(editor);
    }
  }
  const settings = () => {
    const config = {same_state:sameState.checked, memory_rebuild:memory.checked, ...(hasFlaky ? {include_flaky:flaky.checked}:{})};
    for (const [k, control] of Object.entries(controls)) config[k] = control.type === 'number'
      ? control.valueAsNumber / (strategyPercents.has(k) ? 100 : 1) : control.value;
    const saved = compatible.find(r => recipeLabel(r) === recipe.value);
    config.recipe = saved ? recipeRef(saved) : null;
    return config;
  };
  const submit = h('button', {class:'primary', onclick:() => action('create')}, '新建一轮并诊断');
  const preview = h('button', {onclick:() => action('preview')}, '重新预览');
  const save = h('button', {class:'primary', onclick:() => action('save')}, '保存策略并预览');
  const reset = h('button', {onclick:() => load()}, '放弃修改');
  const next = h('span', {class:'secondary'});
  function sync() {
    const cfg = settings(), active = version(selected);
    const dirty = strategyDiff(active.config, cfg).length > 0;
    const changes = strategyDiff(version(compare).config, cfg, policies.auto_recipe_version);
    const editing = editor?.open || editor?.querySelector('form').inert;
    state.textContent = `${strategyLabel(active)} · ${missing ? '原配方不可用' : strategyValue('recipe', cfg.recipe, policies.auto_recipe_version)}${dirty ? ' · 未保存' : ''}`;
    diff.replaceChildren(...(changes.length ? changes.map(line => h('div', {}, line)) : ['与对比版本相同']));
    save.disabled = busy || editing || missing || !dirty;
    reset.disabled = busy || editing || (!dirty && !missing);
    preview.disabled = busy || editing || missing || !evalSelect.value;
    preview.hidden = !!plan || busy || missing || !evalSelect.value || editing;
    submit.disabled = preview.disabled || dirty || !plan;
    submit.hidden = !plan || dirty || missing || editing;
    recipe.disabled = editing || !recipes;
    base.disabled = selected.disabled = editing;
    recipeSummary.hidden = editing;
    if (missing) advanced.open = training.open = true;
    next.textContent = editing ? '请先保存或收起配方编辑器。' : missing ? '请在高级设置中更换训练配方或策略。'
      : !evalSelect.value ? '请更换基座模型，或先在「模型评测」完成官方步数、温度 0、每题 4 次的评测。'
      : dirty ? '请保存策略或放弃修改，再新建轮次。' : plan ? '仅调用教师分析失败截图。核对结果后，才会由你启动录制和训练。' : '';
  }
  function changed() {
    plan = null;
    result.replaceChildren();
    message.replaceChildren();
    const current = compatible.find(r => recipeLabel(r) === recipe.value);
    recipeSummary.replaceChildren(missing ? '所选配方与当前模型不兼容或未加载。' :
      !current && policies.auto_recipe_version ? '建轮时固定历史依据，质检完成后自动生成训练计划；选择已有配方可手动覆盖。' :
      rsiRecipeSummary(current?.config || policies.training));
    sync();
  }
  function load() {
    const active = version(selected), cfg = active.config;
    name.value = active.version ? active.name : 'RSI 分级补录';
    for (const [k, control] of Object.entries(controls)) control.value = strategyPercents.has(k) ? Number((cfg[k]*100).toFixed(8)) : cfg[k];
    flaky.checked = !!cfg.include_flaky;
    sameState.checked = cfg.same_state;
    memory.checked = cfg.memory_rebuild;
    setupRecipes(cfg.recipe);
    changed();
    if (!preview.disabled) action('preview');
  }
  function refreshEvals() {
    const patch = patchRecorder();
    if (patch || sameState.disabled) {
      const cfg = version(selected).config;
      sameState.checked = cfg.same_state;
      memory.checked = cfg.memory_rebuild;
    }
    sameState.disabled = memory.disabled = patch;
    roundType.textContent = (base.value === champion.version ? '当前基线' : '实验轮 · 不替换基线') +
      (patch ? ' · V7 原生教师示范，不重建记忆' : '');
    const usable = evaluations.filter(e => e.model_versions.length === 2 && e.model_versions.includes(base.value) && e.status === 'FINISHED' && e.step_budget === 'official'
      && e.temperature === 0 && e.trials_per_task === policies.gate.eval_trials && e.task_set.every(t => t.task_type === 'android_world'));
    evalSelect.replaceChildren(...(usable.length ? usable.map(e => h('option', {value:e.eval_id}, e.name || fmt.short(e.eval_id))) : [h('option', {value:''}, '没有可用评测')]));
  }
  async function action(kind) {
    if (busy) return;
    for (const c of Object.values(controls)) if (!c.checkValidity()) { advanced.open = parameters.open = true; c.reportValidity(); return; }
    const config = settings(), source = {base_version:base.value, prev_eval_id:evalSelect.value};
    if (kind === 'save' && !name.value.trim()) { name.focus(); message.textContent = '请输入版本名称。'; return; }
    if (editor?.open || (kind === 'create' && (submit.disabled || !plan))) return;
    busy = root.inert = true;
    message.textContent = kind === 'preview' ? '正在核对评测与回放数据…' : '正在提交…';
    try {
      const post = (path, body) => api(path, {method:'POST', body:JSON.stringify(body)});
      if (kind === 'save') {
        const saved = await post(strategyPath, {name:name.value.trim(), config});
        versions.push(saved);
        for (const sel of [selected, compare]) sel.options.add(option(saved), 1);
        compare.value = selected.value;
        selected.value = String(saved.version);
        advanced.open = false;
        message.textContent = `已保存 ${strategyLabel(saved)}。`;
      }
      if (kind === 'create') {
        const round = await post('/api/v1/rsi/rounds', {...source, strategy_version:version(selected).version, preview_digest:plan.digest});
        if (root.isConnected) location.hash = `#/rsi/${round.round_id}`;
      } else if (source.prev_eval_id) {
        plan = await post(strategyPath + '/preview', {...source, config});
        result.replaceChildren(strategyPreview(plan));
        message.replaceChildren();
      }
    } catch (error) {
      plan = null;
      result.replaceChildren();
      const detail = Array.isArray(error.detail) ? error.detail.map(x => x.msg).join('；') : error.message;
      message.replaceChildren(h('span', {class:'error-text'}, detail));
    } finally { busy = root.inert = false; sync(); }
  }
  compare.onchange = sync;
  selected.onchange = load;
  const sourceChanged = () => { changed(); if (!preview.disabled) action('preview'); };
  base.onchange = () => {
    const ref = missing ? version(selected).config.recipe : settings().recipe;
    refreshEvals();
    setupRecipes(ref);
    sourceChanged();
  };
  evalSelect.onchange = sourceChanged;
  recipe.onchange = () => { missing = false; changed(); };
  for (const control of [...Object.values(controls), memory, sameState, flaky]) control.addEventListener('input', changed);
  const training = h('details', {class:'strategy-settings'}, h('summary', {}, '训练配方与自适应课程'),
    settingsGroup('训练配方', field('选择配方', recipe, '仅显示当前模型可用的配方。')), recipeSummary, editorHost);
  const advanced = h('details', {class:'rsi-advanced'}, h('summary', {}, '高级设置', state),
    settingsGroup('策略版本', field('使用策略', selected), field('对比版本', compare), h('div', {class:'wide'}, diff)),
    parameters, training,
    h('details', {class:'strategy-settings'}, h('summary', {}, '验收规则（只读）'),
      h('p', {}, `${policies.policy_version} · ${policies.task_count} 题 × ${policies.gate.eval_trials} 次。${gateText(policies.gate)}`)),
    h('div', {class:'row strategy-actions'}, name, save, reset));
  const root = rsiSetupCard(h('strong', {}, 'AndroidWorld · 新建迭代'), roundType, base, evalSelect,
    result, advanced, message, h('div', {class:'row rsi-next'}, submit, preview, next));
  for (const group of [advanced, training]) group.addEventListener('toggle', () => {
    if (!group.open && editor?.open) editor.open = false;
  });
  refreshEvals();
  load();
  return root;
}

async function rsiDetailPage(roundId) {
  const body = h("div");
  view.replaceChildren(h("a", {href:"#/rsi"}, "← 返回 RSI 迭代"), pageHeading(fmt.short(roundId), "迭代进度"), body);
  const open = new Set();
  let last = null;
  await poll(async () => {
    const r = await api(`/api/v1/rsi/rounds/${encodeURIComponent(roundId)}`);
    // Re-render only on a change: a rebuild would also wipe a seed count being edited.
    const snapshot = JSON.stringify(r);
    if (snapshot === last) return;
    last = snapshot;
    const actions = rsiActions(r);
    const review = r.status === 'DIAGNOSED' ? rsiReview(r, actions) : null;
    const progress = r.status === 'RECORDING' || r.status === 'PAUSED';
    const solved = r.targets.reduce((n, t) => n + (r.recording?.[t.task]?.solved?.length || 0), 0);
    const total = r.targets.reduce((n, t) => n + t.seeds, 0);
    const current = h('section', {class:'card rsi-current'},
      h('div', {class:'row'}, rsiStep(r) === 7 ? h('span', {class:'badge warning'}, '待裁决') : badge(r.status), h('strong', {}, r.base_version),
        r.run_id && h('a', {href:`#/runs/${r.run_id}`}, '查看训练'),
        r.eval_id && h('a', {href:`#/evaluations/${r.eval_id}`}, '查看评测')),
      progress ? h('p', {}, `已收集 ${solved} / ${total} 条示范`) : null,
      r.diagnosis?.clean_reuse ? h('p', {class:'secondary'}, `其中复用 ${r.diagnosis.clean_reuse.episodes} 条普通示范（质检前），不占用纠错名额。来源：`,
        h('a', {href:`#/rsi/${r.diagnosis.clean_reuse.round_id}`}, r.diagnosis.clean_reuse.round_id)) : null,
      r.note && h('p', {class:r.status === 'FAILED' ? 'error-text' : 'secondary'}, r.note),
      review && h('p', {}, '核对下方的题目和示范数。录制后会将候选示范的截图、动作、说明和记忆发给审核教师，自动筛选后再训练、合并并评测。'), actions);
    body.replaceChildren(...[rsiFlow(r), current, review, rsiAudit(r), rsiDecision(r, open),
      review ? null : rsiTargets(r, open), rsiRecordings(r, open), rsiBuckets(r, open),
      keptDetails(open, 'config', {class:'card'}, h('summary', {}, '本轮设置与关联记录'), rsiSummary(r))].filter(Boolean));
  }, 5000);
}

const RSI_AUDIT_LABELS = {keep:'保留', recovery:'有效恢复', redundant:'冗余操作', wrong:'错误动作',
  memory_error:'记忆错误', note_error:'说明错误', uncertain:'证据不足'};

function rsiAuditStats(p) {
  const episodes = Object.values(p.episodes);
  const issues = {};
  let isolated = 0;
  for (const episode of episodes) {
    if (Object.keys(episode.issues).length) isolated++;
    for (const [label, count] of Object.entries(episode.issues)) issues[label] = (issues[label] || 0) + count;
  }
  return { reviewed: episodes.length, passed: episodes.length - isolated, isolated,
    skipped: p.processed - episodes.length, pending: p.total - p.processed, issues };
}

function rsiAudit(r) {
  const p = r.diagnosis?.visual_progress;
  if (!p) {
    if (r.status !== 'REVIEWING' && !r.dataset_version) return null;
    return h('section', {class:'card'}, h('strong', {}, '第四步 · 自动质量审核'),
      h('p', {class:'secondary'}, r.status === 'REVIEWING' ? '正在校验候选轨迹…' :
        r.diagnosis?.review_sha256 ? '本轮有审核摘要，详见数据集质检报告。' : '本轮无自动审核记录。'));
  }
  const a = rsiAuditStats(p);
  const running = r.status === 'REVIEWING' && !p.finished;
  const fields = [['教师已审', a.reviewed], ['通过', a.passed], ['隔离', a.isolated], ['未送审', a.skipped],
    [running ? '待处理' : '未处理', a.pending], ['通过率', a.reviewed ? `${(100*a.passed/a.reviewed).toFixed(1)}%` : '–']];
  return h('section', {class:'card rsi-audit', 'aria-label':'自动质量审核'},
    h('div', {class:'row'}, h('strong', {}, '第四步 · 自动质量审核'),
      h('span', {class:`badge ${running ? 'running' : p.finished ? 'good' : 'warning'}`},
        running ? '审核中' : p.finished ? '筛选结束' : '审核中断')),
    h('p', {class:'secondary'}, `${p.teacher} · 单教师自动审核 · 只读`),
    h('div', {class:'row', role:'status'}, h('span', {}, `候选处理进度 ${p.processed} / ${p.total}`),
      p.current && h('span', {class:'secondary'}, `${running ? '当前' : '中断于'} ${p.current.episode_id} · 已审 ${p.current.completed} / ${p.current.total} 步`)),
    h('progress', {max:Math.max(p.total,1), value:p.processed, 'aria-label':'候选处理进度'}),
    h('div', {class:'rsi-audit-counts'}, fields.map(([name,value]) => h('div', {}, h('span', {class:'secondary'}, name), h('strong', {}, value)))),
    h('div', {class:'rsi-audit-issues'}, h('strong', {}, '问题步骤'),
      Object.entries(a.issues).map(([key,n]) => h('span', {class:'badge warning'}, `${RSI_AUDIT_LABELS[key] || key} ${n}`)),
      !a.isolated && h('span', {class:'secondary'}, a.reviewed ? '暂未发现' : '暂无结果')),
    h('p', {class:'hint'}, '通过率按教师已审轨迹计算，不含硬校验、去重或名额限制排除的候选。展开「教师原始轨迹」查看逐步依据。'));
}

function rsiSummary(r) {
  const link = (href, text) => (text ? h("a", { href }, text) : "–");
  const coverage = r.diagnosis?.correction_coverage;
  const states = Object.values(r.recording || {});
  const recorded = states.filter(s => Object.values(s.seed_lane || {}).includes('intervention')).length;
  return h("div", {}, h("dl", { class: "kv" },
    h("dt", {}, "基座模型"), h("dd", { class: "mono" }, r.base_version),
    r.diagnosis?.strategy ? [h('dt', {}, '冻结策略'), h('dd', {},
      h('details', {}, h('summary', {}, strategyLabel(r.diagnosis.strategy)),
        Object.entries(strategyLabels).map(([key, label]) => h('div', {}, `${label}：${strategyValue(key, r.diagnosis.strategy.config[key], r.diagnosis.recipe_inputs)}`)),
        h('p', {class:'hint'}, gateText(r.diagnosis.strategy.gate))))] : null,
    h("dt", {}, "录制 / 训练协议"), h("dd", {}, r.diagnosis?.output_format || "thought-action-v1"),
    r.diagnosis?.memory_profile ? [h("dt", {}, "记忆模板"), h("dd", {}, r.diagnosis.memory_profile),
      h("dt", {}, "旧版协议标记"), h("dd", {}, r.diagnosis.eval_memory_compat || "无")] : null,
    r.diagnosis?.same_state ? [h('dt', {}, '同状态教师纠错'), h('dd', {}, coverage ?
      `计划 ${coverage.planned} 个名额，录成 ${coverage.recorded} 条，入集 ${coverage.accepted} 条；覆盖 ${coverage.covered}/${coverage.tasks} 题。未覆盖：${coverage.missing.join('、') || '无'}` :
      `已启用 · 接管成功 ${recorded}/${r.targets.length} 题（质检前）。学生步骤仅作为历史。`)] : null,
    r.diagnosis?.reference_version ? [h("dt", {}, "对照实验（不晋级）"),
      h("dd", {}, r.diagnosis.reference_version, " · ", link(`#/rsi/${r.diagnosis.source_round}`, r.diagnosis.source_round))] : null,
    h("dt", {}, "第一步：诊断用评测"), h("dd", {}, link(`#/evaluations/${r.prev_eval_id}`, fmt.short(r.prev_eval_id))),
    (r.diagnosis?.invalid_evaluations || []).map((e) => [h("dt", {}, "无效评测"),
      h("dd", {}, link(`#/evaluations/${e.eval_id}`, fmt.short(e.eval_id)), ` ${e.decision.reasons.join("；")}`)]),
    h("dt", {}, "训练配方"), h("dd", {}, r.diagnosis?.recipe ? [recipeLabel(r.diagnosis.recipe), rsiRecipeSummary(r.diagnosis.recipe.config)] :
      r.diagnosis?.recipe_inputs ? autoRecipeSummary(r.diagnosis.recipe_inputs, r.diagnosis.auto_recipe) :
      ['RSI 默认策略', r.diagnosis?.strategy?.training ? rsiRecipeSummary(r.diagnosis.strategy.training) : null]),
    h("dt", {}, "第五步：数据集"), h("dd", {}, link(`#/data`, r.dataset_version)),
    h("dt", {}, "第五步：训练"), h("dd", {}, link(`#/runs/${r.run_id}`, r.run_id)),
    h("dt", {}, "新模型"), h("dd", { class: "mono" }, r.model_version || "–"),
    h("dt", {}, "第六步：同场评测"), h("dd", {}, link(`#/evaluations/${r.eval_id}`, r.eval_id && fmt.short(r.eval_id)))));
}

function rsiActions(r) {
  const id = encodeURIComponent(r.round_id);
  const buttons = [];
  const step = RSI_NEXT[r.status];
  const live = s => s === 'record' && r.diagnosis?.same_state;
  const auto = r.diagnosis?.stage_versions?.record >= 12;
  const warning = s => !live(s) ? '' : `\n将向教师网关发送学生提议、截图和执行历史。${auto ? '复用已上线的底座，若无部署则申请临时 H800，录制结束后只释放本轮创建的服务。' : '需保持原底座在线，不自动申请 GPU。'}`;
  const startStage = s => api(`/api/v1/rsi/rounds/${id}/start?step=${s}` +
    (live(s) ? `&student=${auto ? 'auto' : 'online'}` : ''), {method: 'POST'});
  if (step) {
    const proceed = actionButton(r.status === "PAUSED" ? "恢复录制" : r.status === "DIAGNOSED" ? "开始录制并自动训练" : RSI_NEXT_LABEL[step],
      `${RSI_NEXT_LABEL[step]}？将按流程自动审核、构建并提交 H800 训练及同场评测。${warning(step)}`,
      () => startStage(step), null, "primary");
    proceed.dataset.start = step;
    buttons.push(proceed);
  }
  if (r.status === "RECORDING") {
    buttons.push(actionButton("录完在途轨迹后暂停", "等待所有正在录制的轨迹结束，不再启动新轨迹。",
      () => api(`/api/v1/rsi/rounds/${id}/pause`, { method: "POST" }), null, ""));
  }
  if (r.status === "DIAGNOSED") {
    const diagnose = actionButton("补全缺失的诊断", "调用本轮教师查看失败截图，补全尚未填写的技能？",
      () => api(`/api/v1/rsi/rounds/${id}/start?step=diagnose`, {method:'POST'}), null, 'primary');
    diagnose.dataset.diagnose = '';
    buttons.push(diagnose);
  }
  if (r.status === "FAILED") {
    for (const s of (r.run_id ? ["follow"] : r.dataset_version ? ["train"] : ["record", "build"])) {
      buttons.push(actionButton(`从「${RSI_NEXT_LABEL[s]}」重试`, s === "follow" ? "继续跟踪已有训练，不重新提交训练？" : "重试后将自动继续训练和评测，确定？" + warning(s),
        () => startStage(s), null, ""));
    }
  }
  if (r.status === "EVALUATING") {
    if (r.decision?.old_recheck) buttons.push(actionButton("第六步：复验旧题回归", "重新提交完整成对评测，消耗 H800 资源。若仍触发旧题保护，本轮不晋级。",
      () => api(`/api/v1/rsi/rounds/${id}/reevaluate`, { method: "POST" })));
    if (r.decision?.invalid) buttons.push(actionButton("第六步：重跑同场评测", "已排查环境问题？将重新提交本轮所有模型的全部验收题，消耗 H800 资源。",
      () => api(`/api/v1/rsi/rounds/${id}/reevaluate`, { method: "POST" })));
    if (r.decision?.infra_warning && r.diagnosis?.invalid_evaluations?.length) {
      buttons.push(actionButton("第七步：已核实环境，重新裁决", "仅在补跑后确认环境正常时继续。仍会执行完整性、剔除率、超时和净涨题数门槛。",
        () => api(`/api/v1/rsi/rounds/${id}/verdict?infra_checked=true`, { method: "POST" })));
    }
    if (r.evaluation_finished && !r.decision?.invalid && !r.decision?.old_recheck) buttons.push(actionButton("第七步：裁决", r.diagnosis?.reference_version ? "完成三模型对照分析，保留原底座？" : "按本轮策略裁决？" + (r.diagnosis?.strategy ? gateText(r.diagnosis.strategy.gate) : "正式验收不允许缺少判分，来源于后端验收规则。"),
      () => api(`/api/v1/rsi/rounds/${id}/verdict`, { method: "POST" }), null, "primary"));
  }
  const destructive = [];
  if (!["PROMOTED", "ROLLED_BACK", "FAILED", "CANCELED"].includes(r.status)) {
    destructive.push(actionButton("取消本轮", "取消后脚本在下一步检查时退出，已训练的模型和评测保留。",
      () => api(`/api/v1/rsi/rounds/${id}/cancel`, { method: "POST" })));
  }
  if (!["DIAGNOSING", "RECORDING", "REVIEWING", "BUILDING", "SUBMITTED", "PROMOTED"].includes(r.status)) {
    destructive.push(actionButton("删除记录", "只删除本轮记录；数据集、训练、模型、评测在各自页面删除。",
      () => api(`/api/v1/rsi/rounds/${id}`, { method: "DELETE" }), "#/rsi"));
  }
  return h('div', {class:'row rsi-next'}, buttons, destructive.length ? h('details', {},
    h('summary', {}, '更多操作'), h('div', {class:'row'}, destructive)) : null);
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

function rsiReview(r, actions) {
  const rows = r.targets.map(t => ({...t, recovery_count: t.recovery_count ?? Number(!!t.recovery)}));
  const start = actions.querySelector('[data-start]');
  const diagnose = actions.querySelector('[data-diagnose]');
  const summary = h('span', {role:'status'});
  const save = h('button', {class:'primary', onclick:saveEdits}, '保存修改');
  const reset = h('button', {onclick:() => route()}, '放弃修改');
  const filter = h('input', {type:'checkbox'});
  const items = rows.map(t => {
    const gap = h('textarea', {value:t.gap || '', rows:2, maxLength:500, placeholder:'请填写需要补强的技能',
      'aria-label':`${t.task} 待补强技能`, oninput:() => { t.gap = gap.value; sync(); }});
    const quota = h('select', {'aria-label':`${t.task} 示范数量`, onchange:() => {
      t.seeds = Number(quota.value);
      recovery.max = Math.min(2, t.seeds - 1);
      recovery.value = t.recovery_count = Math.max(0, Math.min(t.recovery_count, Number(recovery.max)));
      sync();
    }}, [2,3,4,5,6,0].map(n => h('option', {value:String(n), selected:n === t.seeds}, n ? `${n} 条` : '移除')));
    const recovery = h('input', {type:'number', min:0, max:Math.min(2,t.seeds - 1), value:t.recovery_count, required:true,
      oninput:() => { t.recovery_count = recovery.valueAsNumber; sync(); }});
    const skill = h('textarea', {rows:2, maxLength:300, value:t.recovery_skill || '', oninput:() => { t.recovery_skill = skill.value; sync(); }});
    const more = h('details', {}, h('summary', {}, '诊断依据与录制方法'),
      rsiAuditEvidence(t.audit),
      t.skills?.length ? h('p', {}, `视觉复审建议：${practiceNames(t.skills)}`) : null,
      h('p', {}, [runtimeLabel(t.runtime_backend), `合格回放 ${t.replay_count ?? '–'} 条`, RSI_BUCKETS[t.bucket],
        rsiScore(t.base_ok,t.base_n,t.base_timeout,t.base_invalid_output)].join(' · ')),
      h('p', {}, `同画面连续重复 ≥3 次：${t.stuck_trials ?? '–'} 次试验 · 结束未通过：${t.failed_stops ?? '–'} 次${t.quota_source ? ' · 已按诊断分配恢复示范，可手动调整' : ''}`),
      h('p', {}, [t.gap_by, t.evidence, ...(t.gap_from || [])].filter(Boolean).join(' · ') || '暂无诊断依据'),
      t.rules ? h('p', {}, `教师规则（修改技能后重新生成）：${t.rules}`) : null,
      t.audit ? h('p', {class:'hint'}, 'V7 不设置人为恢复配额，录制端只接收通用方法。') : h('div', {class:'form'}, field('其中恢复示范数', recovery, '至少保留一条直接示范'), field('恢复技能', skill, '录制恢复示范时请写清误操作、可见症状和纠正方法。')));
    const card = h('div', {class:'rsi-review-item'}, h('div', {class:'row'}, t.priority && h('span', {class:'badge'}, t.priority),
      h('strong', {}, t.task), r.diagnosis?.same_state && t.repeat_timeout ? h('span', {class:'badge'}, '重复超时 · 优先纠错') : null,
      h('span', {class:'spacer'}), quota), gap, more);
    return {card, gap, more, recovery};
  });
  const payload = list => list.filter(t => t.seeds).map(t => ({task:t.task, seeds:t.seeds, gap:(t.gap || '').trim(),
    recovery_count:t.recovery_count ?? Number(!!t.recovery), recovery_skill:(t.recovery_skill || '').trim()}));
  const original = JSON.stringify(payload(r.targets));
  function sync() {
    const kept = payload(rows);
    const dirty = JSON.stringify(kept) !== original;
    const missing = kept.filter(t => !t.gap).length;
    const invalid = rows.some((t,i) => t.seeds && (!items[i].recovery.checkValidity() || (t.recovery_count && (t.recovery_skill || '').trim().length < 6)));
    const count = kept.reduce((sum,t) => sum + t.seeds, 0);
    summary.textContent = `${kept.length} 题 · ${count} 条示范` + (missing ? ` · ${missing} 题待填写` : '') +
      (!kept.length ? ' · 请至少保留一道题' : invalid ? ' · 请检查恢复数量和技能（至少 6 个字）' : dirty ? ' · 修改尚未保存' : '');
    save.hidden = reset.hidden = !dirty;
    save.disabled = invalid || !kept.length;
    start.disabled = dirty || missing > 0 || invalid || !kept.length;
    start.hidden = dirty || missing > 0 || !kept.length;
    diagnose.hidden = dirty || !missing;
    items.forEach(({card,gap,more},i) => {
      card.classList.toggle('is-removed', !rows[i].seeds);
      gap.disabled = !rows[i].seeds;
      more.hidden = !rows[i].seeds;
    });
  }
  async function saveEdits() {
    const targets = payload(rows);
    if (targets.length < rows.length && !confirm(`本轮将移除 ${rows.length - targets.length} 道题，保存后不能重新添加。继续吗？`)) return;
    review.inert = actions.inert = true;
    try {
      await api(`/api/v1/rsi/rounds/${encodeURIComponent(r.round_id)}/targets`, {method:'PUT', body:JSON.stringify(targets)});
      if (review.isConnected) route();
    } catch (error) { review.inert = actions.inert = false; alert(`保存失败：${error.message}`); }
  }
  filter.onchange = () => items.forEach(({card}, i) => { card.hidden = filter.checked && !!rows[i].gap?.trim(); });

  const review = h('section', {class:'card rsi-review'}, h('div', {class:'row rsi-review-bar'}, summary,
    rows.some(t => !t.gap?.trim()) ? h('label', {}, filter, ' 只看待填写') : null, save, reset), items.map(x => x.card));
  sync();
  return review;
}

function rsiTargets(r, open) {
  const rec = r.recording || {};
  const limits = Object.values(rec).find(s => s.attempt_limit);
  const rows = r.targets.map(t => ({...t, rec:rec[t.task]}));
  for (const row of rows) row.counts = rsiCounts(row);
  const columns = [
    { label: "任务类型", key: "task" },
    { label: "录制环境", render: t => t.runtime_backend ? runtimeLabel(t.runtime_backend) : "历史未记录" },
    ...(r.diagnosis?.strategy ? [{ label: "优先级", key: "priority" }] : []),
    { label: "合格回放", render: t => t.replay_count == null ? "待核对" : t.replay_count ? `${t.replay_count} 条 · 技能缺口` : "0 条 · 覆盖缺口" },
    ...(r.diagnosis?.same_state ? [{label:'接管成功 / 名额', render:t=>
      `${Object.values(t.rec?.seed_lane || {}).filter(x=>x==='intervention').length} / ${t.rec?.intervention_slots ?? '–'}`}] : []),
    { label: "官方成功 / 计划", num: true, render: t => t.counts.success,
        detail: t => `官方判分成功 / 原计划：${t.counts.success}\n成功 seed：${t.rec?.solved?.join(", ") || "无"}` },
      { label: "教师尝试次数", num: true, render: t => t.counts.attempts },
      { label: "失败 seed", num: true, render: t => t.counts.failed, detail: t => [
        `当前：${t.rec?.failed_seeds?.join(", ") || "无"}`,
        ...Object.entries(t.rec?.voided_seeds || {}).map(([seed, reason]) => `${seed} 不计入：${reason}`),
      ].join("\n") },
      { label: "环境重试", num: true, render: t => t.counts.retries },
      { label: "进度", render: t => {
        const s = t.rec;
        if (s?.infra_error) return `环境异常 · ${s.pending?.seed ?? "–"}：${s.infra_error}`;
        if (s?.pending) return `seed ${s.pending.seed} · 第 ${s.pending.failures + 1} 次`;
        if (s?.skipped) return `停止补录：${s.skipped}`;
        return s?.solved?.length >= t.seeds ? "已达录制目标" : r.diagnosis?.source_round ? "复用已有轨迹" : "待录";
      } },
    { label: "分桶", render: t => RSI_BUCKETS[t.bucket] || t.bucket },
    { label: "基座成绩", num: true, render: t => `${t.base_ok}/${t.base_n}`,
      detail: t => rsiScore(t.base_ok, t.base_n, t.base_timeout, t.base_invalid_output) },
    { label: "待补强技能", key: "gap" },
    ...(r.diagnosis?.audit ? [{ label: "专项方向", render: t => practiceNames(t.focus) }] : []),
    { label: "依据", render: t => [t.gap_by, t.evidence].filter(Boolean).join("：") || t.gap_from?.[0],
      detail: t => [t.gap_by, t.evidence, ...(t.gap_from || [])].filter(Boolean).join("\n") },
    { label: "给教师的规则", render: t => t.rules && t.rules_for === (t.gap || "").trim()
      ? [t.rules_by, t.rules].filter(Boolean).join("\n") : t.gap ? "开始录制时生成" : "–" },
    { label: "计划直接 / 恢复", render: t => {
      const n = t.recovery_count ?? Number(!!t.recovery);
      return `${t.seeds - n} / ${n}`;
    } },
    { label: "对症恢复技能", key: "recovery_skill" },
    { label: "录制计划", render: t => {
      const plan = t.rec?.seed_preview;
      return [plan && `训练 seed 匹配 ${plan.matched}/${plan.previewed}，类型：${plan.required || "优先不同类别"}`,
        t.rec?.compression].filter(Boolean).join("\n") || "–";
    } },
    { label: "经验与反思", render: t => {
      const s = t.rec;
      return [s?.history_hint && `${s.reference || "历史示范"}：${s.history_hint}`,
        s?.reflection && `${s.reflection_by || "反思"}：${s.reflection}`].filter(Boolean).join("\n\n");
    } },
    { label: "教师成功轨迹数", render: t => Object.entries(t.rec?.teachers || {}).map(([k, v]) => `${k}×${v}`).join(", ") },
  ];
  const runtimeProgress = ["firecracker", "emulator"].map(backend => {
    const group = rows.filter(t => t.runtime_backend === backend);
    if (!group.length) return null;
    const solved = group.reduce((n, t) => n + (t.rec?.solved?.length || 0), 0);
    const wanted = group.reduce((n, t) => n + t.seeds, 0);
    return h("p", { class: "hint" }, `${runtimeLabel(backend)} · ${group.length} 题 · 已完成 ${solved}/${wanted} 条 · 环境异常 ${group.filter(t => t.rec?.infra_error).length} 题`);
  });
  return keptDetails(open, "targets", { class: "card" }, h("summary", {}, h("strong", {}, "第二步：核对靶题 · 第三步：教师录制进度")),
    h("p", { class: "muted" }, `同一 seed 最多 ${limits?.attempt_limit ?? r.diagnosis?.strategy?.config.attempts_per_seed ?? 2} 次，累计 ${limits?.failed_seed_limit ?? r.diagnosis?.strategy?.config.failed_seeds ?? 3} 个失败 seed 后跳过。`),
    runtimeProgress,
    table(columns, rows, { key: "rsi-targets" }));
}

function auditStep(s, outcome) {
  if (s.mistake || s.actor === 'student') return null;
  const verdict = s.visual_review;
  if (!verdict) return outcome ? h('div', {class:'secondary'}, '审核依据缺失或原始轨迹已变化') : null;
  const ok = ['keep', 'recovery'].includes(verdict.label);
  return h('div', {class:`rsi-evidence${ok ? '' : ' flagged'}`},
    h('span', {class:`badge ${ok ? 'good' : 'serious'}`}, RSI_AUDIT_LABELS[verdict.label] || verdict.label),
    h('div', {}, verdict.evidence));
}

function auditOutcome(p, eid) {
  if (!p) return '无审核记录';
  if (p.current?.episode_id === eid) return `已审 ${p.current.completed} / ${p.current.total} 步`;
  const result = p.episodes[eid];
  if (!result) return p.finished ? '未送审' : '暂无结果';
  const issues = Object.entries(result.issues);
  return issues.length ? h('div', {}, h('span', {class:'badge serious'}, '隔离'), ' ',
    issues.map(([key,n]) => `${RSI_AUDIT_LABELS[key] || key} ${n}`).join(' · ')) :
    h('span', {class:'badge good'}, `通过 · ${result.steps} 步`);
}

async function rsiEpisodeDialog(id, e) {
  const path = `/api/v1/rsi/rounds/${id}/episodes/${encodeURIComponent(e.eid)}`;
  const { dialog, title, content } = detailDialog(e.eid);
  let steps;
  try { steps = await api(path); }
  catch (error) { content.replaceChildren(h("p", { class: "error" }, error.message)); return; }
  if (!dialog.open) return;
  title.textContent = `${e.eid}（${steps.length} 步）`;
  const goal = steps[0]?.instruction || e.instruction;
  content.replaceChildren(
    h("strong", {}, "题目内容（录制时的实际指令）"),
    h("p", { class: goal ? "cell-text" : "error-text" }, goal || "未找到原始题面。"),
    h("div", { class: "frames review-frames" }, steps.map(s => h("figure", {},
      h("img", { src: `${path}/frames/${s.step_id}`, loading: "lazy", alt: `第 ${s.step_id} 步截图` }),
      h("figcaption", {}, h("strong", {}, `#${s.step_id}`, s.actor === "student" ? "（学生，仅历史）" : s.actor === "correction" ? "（教师接管）" : s.mistake ? "（误操作，仅进入历史）" : ""),
        s.proposal ? h("div", { class: "mono muted" }, `未执行的学生提议：${JSON.stringify(s.proposal)}`) : null,
        s.evidence ? h("div", {}, `纠错依据${s.error_type ? `（${s.error_type}）` : ""}：${s.evidence}`) : null,
        auditStep(s, e.outcome),
        h("div", {}, s.thought), h("div", { class: "mono muted" }, s.action || ""),
        s.memory != null && h('details', {}, h('summary', {}, '记忆与更新'),
          h('div', {class:'mono'}, '执行前：', JSON.stringify(s.memory)),
          h('div', {class:'mono'}, '本步更新：', JSON.stringify(s.memory_update))))))));
}

function rsiRecordings(r, open) {
  const id = encodeURIComponent(r.round_id);
  const rows = Object.entries(r.recording || {}).flatMap(([task, state]) => (state.solved || []).map(seed =>
    ({ eid: `${task}:${seed}`, teacher: state.seed_teacher?.[seed], reused: !!state.reused?.[seed] })));
  if (!rows.length) return null;
  const progress = r.diagnosis?.visual_progress;
  const summary = h("summary", {}, h("strong", {}, `教师原始轨迹 · ${rows.length} 条`));
  const content = h("div");
  const render = report => {
    const status = new Map((report.added || []).map(a => {
      const correction = report.corrections?.[a.episode_id];
      return [a.episode_id, `已入集 · ${a.rows} 行` + (correction ? ` · 接管 #${correction.step_id} ×${correction.weight}` : "")];
    }));
    for (const d of Array.isArray(report.dropped) ? report.dropped : []) status.set(d.episode_id, `未入集 · ${d.reason}`);
    content.replaceChildren(table([
      { label: "查看题面与截图", render: e => h("button", { onclick: () => rsiEpisodeDialog(id, {...e, outcome:progress?.episodes[e.eid]}) }, e.eid) },
      { label: "录制教师", render: e => e.reused ? `${e.teacher} · 复用普通示范` : e.teacher },
      { label: "自动质量审核", render: e => auditOutcome(progress, e.eid) },
      { label: "构建结果", render: e => status.get(e.eid) || (r.dataset_version ? "见数据集质检报告" : "尚未构建") },
    ], rows));
  };
  render({});
  if (r.dataset_version) api(`/api/v1/datasets/${encodeURIComponent(r.dataset_version)}/qc`).then(render).catch(error =>
    content.prepend(h("p", { class: "error-text" }, `读取入集清单失败：${error.message}`)));
  return keptDetails(open, "recordings", { class: "card" }, summary, content);
}

function rsiDecision(r, open) {
  const d = r.decision;
  if (!d?.verdict) return null;  // no verdict yet, or one made before the policy-based rule
  const t = d.tasks;
  const ref = d.reference_comparison;
  return h("div", { class: "card" }, h("h3", {}, `第七步：裁决结果 · ${d.verdict} → ${d.invalid || d.old_recheck ? "待重跑（未裁决）" : d.promote ? "采纳（替换底座）" : "回滚（底座不变）"}`),
    h("dl", { class: "kv" },
      ref ? [h("dt", {}, "原复核版 → 原文版"), h("dd", {}, `${ref.tasks.compared} 题可比，涨 ${ref.tasks.up} / 掉 ${ref.tasks.down} / 持平 ${ref.tasks.same}，${fmt.pct(ref.base.rate)} → ${fmt.pct(ref.new.rate)}`)] : null,
      ...Object.entries(d.by_runtime || {}).map(([name, group]) => [
        h('dt', {}, name === 'noop' ? 'No-op' : runtimeLabel(name)),
        h('dd', {}, `${group.tasks} 题 · 同场成功 ${group.base_ok}/${group.n} → ${group.new_ok}/${group.n}`)]),
      d.non_targets ? [h("dt", {}, "非靶题回归"), h("dd", {}, `${d.non_targets.compared} 题：涨 ${d.non_targets.up} / 掉 ${d.non_targets.down} / 持平 ${d.non_targets.same}`)] : null,
      d.target_net != null ? [h("dt", {}, "靶题净涨 / 旧题成功次数"), h("dd", {}, `${d.target_net} 题 / ${d.non_targets.base_ok} → ${d.non_targets.new_ok}（共 ${d.non_targets.n} 次）；全对变全错：${d.non_targets.collapses.join("、") || "无"}`)] : null,
      d.invalid_outputs ? [h("dt", {}, "输出格式错误"), h("dd", {}, `${d.invalid_outputs.base} → ${d.invalid_outputs.new}（计失败）`)] : null,
      h("dt", {}, "按题比较"), h("dd", {}, `${t.compared} 题可比（剔除 ${t.dropped.length} 题，${fmt.pct(t.dropped_rate)}）：涨 ${t.up} / 掉 ${t.down} / 持平 ${t.same}`),
      h("dt", {}, "判定"), h("dd", {}, `掉 − 涨 ≥ ${d.thresholds.regression_task_margin} 判退化，涨 − 掉 ≥ ${d.thresholds.regression_task_margin} 判有些许提升，之间判无显著变化`),
      d.reference_eval_id ? [h("dt", {}, "复现性参照"), h("dd", {}, h("a", { href: `#/evaluations/${d.reference_eval_id}` }, d.reference_eval_id))] : null,
      h("dt", {}, "按题 McNemar"), h("dd", {}, `p = ${t.p}（参考，不作门槛）`),
      h("dt", {}, "超时"), h("dd", {}, `${d.timeouts.base} → ${d.timeouts.new}（上限底座 ${d.thresholds.max_timeout_growth}×）`),
      Object.entries(d.repeat_timeouts || {}).map(([length, counts]) => [h('dt', {}, `连续重复 ≥${length} 步的超时`),
        h('dd', {}, `${counts.base} → ${counts.new}（上限底座 ${d.thresholds.max_repeat_timeout_growth}×）`)]),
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
    `第二步：诊断明细（${r.diagnosis?.trials ?? 0} 个 trial，基础设施错误 ${r.diagnosis?.infra ?? 0} 个已剔除）`),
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
  tableOffsets.clear();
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
