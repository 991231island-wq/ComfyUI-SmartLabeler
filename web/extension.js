import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { SurfaceLive } from "./live-surface.js";
import "./inline.js";

const API = "/smartlabeler/v1";
const states = new Map();
let activePanel = null;
let requestSerial = 0;
let locale = "en";
let catalogs = {};
let localeReload = null;
let localeResetTimer = 0;
const LOCALE_SNAPSHOT_KEY = "smartlabeler.locale-reload.v1";

const ENGLISH_FALLBACK = {
  openPanel: "Open labeling panel", panelTitle: "SmartLabeler placement preview",
  horizontal: "Horizontal position", vertical: "Vertical position", size: "Label size", margin: "Edge margin",
  reset: "Reset", cancel: "Cancel", confirm: "Confirm and update output",
  pendingReview: "Generated geometry is awaiting visual review.",
  previewing: "Previewing. Dragging changes a draft; confirm to update the workflow.",
  invalidPlacement: "This placement is unavailable: {reason}",
  serverFallback: "WebGL is unavailable. Using server-side draft preview; confirmation still uses the server output.",
  serverFallbackShort: "WebGL is unavailable. Switched to server-side draft preview.",
  draftRenderFailed: "Draft preview failed. Check the server log and try again.",
  originalAlt: "Original image used as the label placement background", previewAlt: "Server-rendered label placement draft",
  reason: {central_metric_unavailable: "surface mapping is unavailable", no_valid_label_placement: "the label does not fit the valid surface area",
    bottom_wrap_unavailable: "the bottom edge cannot be wrapped", invalid_placement_mode: "placement mode is unavailable",
    label_visibility_below_minimum: "too little of the label is visible"},
  error: {noScene: "No geometry is available for this node yet. Run the workflow first.",
    sceneRead: "Could not load the labeling scene.", sceneExpired: "This labeling scene has expired. Run the node again.",
    queueFailed: "Could not queue the workflow. Check the ComfyUI status and try again.",
    inputMismatch: "The original image and grid image must have matching dimensions.",
    geometryBuild: "Could not build a grid from this image.", renderFailed: "Could not render the label at this position.",
    sceneFailed: "Could not prepare the interactive labeling scene.", unexpected: "The labeling panel encountered an unexpected error."}
};

function normalizeLocale(value) {
  return String(value || "en").toLowerCase().startsWith("zh") ? "zh" : "en";
}
function readLocale() {
  return normalizeLocale(app.ui?.settings?.getSettingValue?.("Comfy.Locale"));
}
function catalogValue(source, key) {
  return key.split(".").reduce((value, part) => value?.[part], source);
}
function t(key, values = {}) {
  const selected = catalogs[locale]?.smartlabeler;
  const english = catalogs.en?.smartlabeler;
  let value = catalogValue(selected, key) ?? catalogValue(english, key) ?? catalogValue(ENGLISH_FALLBACK, key) ?? key;
  if (typeof value !== "string") value = key;
  return value.replace(/\{(\w+)\}/g, (_, name) => String(values[name] ?? ""));
}
function placementReason(code) {
  return catalogValue(catalogs[locale]?.smartlabeler, `reason.${code}`)
    ?? catalogValue(catalogs.en?.smartlabeler, `reason.${code}`)
    ?? catalogValue(ENGLISH_FALLBACK, `reason.${code}`)
    ?? t("error.unexpected");
}
async function loadTranslations() {
  try {
    const response = await fetch("/i18n", {cache: "no-store"});
    if (response.ok) catalogs = await response.json();
  } catch (error) {
    console.warn("SmartLabeler translations could not be loaded", error);
  }
  locale = readLocale();
}

function graphLinks(graph) {
  const links = graph?.links;
  const values = Array.isArray(links) ? links : Object.values(links || {});
  return values.map(link => Array.isArray(link)
    ? {id: link[0], origin: link[1], originSlot: link[2], target: link[3], targetSlot: link[4], type: link[5]}
    : {id: link.id, origin: link.origin_id, originSlot: link.origin_slot, target: link.target_id, targetSlot: link.target_slot, type: link.type})
    .filter(link => link.origin != null && link.target != null);
}

function sceneSignature(nodeId, graph, nodes = null, links = null, seen = new Set()) {
  const id = String(nodeId);
  nodes ||= new Map((graph?.nodes || []).map(node => [String(node.id), node]));
  links ||= graphLinks(graph);
  if (seen.has(id)) return `cycle:${id}`;
  const node = nodes.get(id);
  if (!node) return null;
  const nextSeen = new Set(seen).add(id);
  const incoming = links.filter(link => String(link.target) === id)
    .sort((a, b) => Number(a.targetSlot) - Number(b.targetSlot) || Number(a.origin) - Number(b.origin) || Number(a.originSlot) - Number(b.originSlot))
    .map(link => ({
      from: String(link.origin), fromSlot: link.originSlot, toSlot: link.targetSlot, type: link.type,
      source: sceneSignature(link.origin, graph, nodes, links, nextSeen),
    }));
  return JSON.stringify({
    id,
    type: node.type || node.comfyClass || "",
    comfyClass: node.comfyClass || "",
    values: node.widgets_values || [],
    incoming,
  });
}

function signaturesForGraph(graph) {
  const result = {};
  for (const node of graph?.nodes || []) {
    result[String(node.id)] = sceneSignature(node.id, graph);
  }
  return result;
}

function saveLocaleSnapshot(snapshot) {
  try { sessionStorage.setItem(LOCALE_SNAPSHOT_KEY, JSON.stringify({...snapshot, expiresAt: Date.now() + 60000})); }
  catch (error) { console.warn("SmartLabeler locale state could not be saved", error); }
}

function loadLocaleSnapshot() {
  try {
    const snapshot = JSON.parse(sessionStorage.getItem(LOCALE_SNAPSHOT_KEY) || "null");
    if (!snapshot || snapshot.version !== 1 || snapshot.expiresAt < Date.now()) return null;
    return snapshot;
  } catch { return null; }
}

function clearLocaleSnapshot() {
  try { sessionStorage.removeItem(LOCALE_SNAPSHOT_KEY); } catch { /* storage may be disabled */ }
}

function graphNodesById() {
  const nodes = app.graph?._nodes || app.graph?.nodes || [];
  return new Map(nodes.map(node => [String(node.id), node]));
}
function disposeState(state) {
  if (activePanel?.state === state) closePanel(false);
  if (state.sceneId) {
    fetch(`${API}/scene/${encodeURIComponent(state.sceneId)}/dispose?node_id=${encodeURIComponent(queryNodeId(state.node))}`, {method: "POST"}).catch(() => {});
  }
  state.token++;
  state.abort?.abort();
  state.live?.dispose();
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  states.delete(String(state.node?.id));
}
function finishLocaleReload() {
  if (!localeReload) return;
  clearTimeout(localeResetTimer);
  const liveGraph = app.graph?.serialize?.();
  const currentSignatures = signaturesForGraph(liveGraph);
  const nodes = graphNodesById();
  const saved = localeReload;
  let restoredPanelState = null;
  for (const id of Object.keys(saved.nodes || {})) {
    const node = nodes.get(id);
    if (node?.comfyClass === "SmartLabelerApply" && !states.has(id)) getState(node);
  }
  for (const [id, state] of [...states]) {
    const node = nodes.get(id);
    const prior = saved.nodes?.[id];
    const sameScene = !!node && node.comfyClass === "SmartLabelerApply" && prior
      && prior.signature === currentSignatures[id];
    if (!sameScene) {
      disposeState(state);
      continue;
    }
    state.node = node;
    state.sceneId = prior.sceneId || state.sceneId;
    state.pose = prior.pose || state.pose;
    state.removedForLocale = false;
    state.openWidget = node.widgets?.find(widget => widget.name === t("openPanel")) || state.openWidget;
    if (String(saved.activeNodeId) === id) restoredPanelState = {state, draft: saved.draft, wasOpen: saved.panelOpen};
  }
  localeReload = null;
  localeResetTimer = 0;
  clearLocaleSnapshot();
  applyLocale();
  if (restoredPanelState?.wasOpen && !activePanel && restoredPanelState.draft) {
    window.setTimeout(() => openPanel(restoredPanelState.state, restoredPanelState.draft), 0);
  }
}

function applyPanelDraft(panel, draft) {
  if (!panel || !draft) return;
  panel.draft = {...draft, center: [...draft.center]};
  panel.refs.centerU.value = draft.center[0];
  panel.refs.centerV.value = draft.center[1];
  panel.refs.size.value = draft.size;
  panel.refs.margin.value = draft.margin;
  panel.refs.centerUOut.value = Number(draft.center[0]).toFixed(3);
  panel.refs.centerVOut.value = Number(draft.center[1]).toFixed(3);
  panel.refs.sizeOut.value = Number(draft.size).toFixed(2);
  panel.refs.marginOut.value = Number(draft.margin).toFixed(3);
  if (panel.state.live?.ready) {
    const valid = panel.state.live.evaluate(draft.center, draft.margin, draft.size, "visual-wrap", "circumferential-grid-v1");
    renderStatus(panel);
    panel.refs.confirm.disabled = !valid.ok;
    panel.state.live.render(draft.center, draft.margin, draft.size, panel.refs.image, panel.refs.stageWrap, "visual-wrap", "circumferential-grid-v1");
  }
}

function setStatus(panel, key, values = {}) {
  if (!panel) return;
  panel.refs.statusKey = key;
  panel.refs.statusValues = values;
  renderStatus(panel);
}
function renderStatus(panel) {
  const {statusKey, statusValues = {}, visualReviewPending} = panel.refs;
  const prefix = visualReviewPending ? `${t("pendingReview")} ` : "";
  panel.refs.status.textContent = prefix + t(statusKey || "previewing", statusValues);
}
function applyLocale(value = locale) {
  locale = normalizeLocale(value);
  for (const state of states.values()) {
    if (state.openWidget) {
      state.openWidget.name = t("openPanel");
      state.node?.setDirtyCanvas?.(true, true);
    }
  }
  if (activePanel) {
    const panel = activePanel;
    const {refs} = panel;
    refs.title.textContent = t("panelTitle");
    refs.labels.forEach(({key, element}) => { element.textContent = t(key); });
    refs.reset.textContent = t("reset");
    refs.cancel.textContent = t("cancel");
    refs.confirm.textContent = t("confirm");
    refs.image.alt = t("originalAlt");
    refs.fallback.alt = t("previewAlt");
    renderStatus(panel);
  }
}

const style = document.createElement("style");
style.textContent = `
.sl-backdrop{position:fixed;inset:0;z-index:1000;background:rgba(10,14,17,.78);display:grid;place-items:center;padding:20px}
.sl-panel{width:min(1180px,96vw);height:min(880px,94vh);background:#171b1d;color:#eef2f2;display:grid;grid-template-rows:auto minmax(0,1fr) auto;border:1px solid #465052;border-radius:6px;overflow:hidden;font:14px system-ui,sans-serif}
.sl-head,.sl-foot{display:flex;align-items:center;gap:12px;padding:12px 16px;background:#202628;border-bottom:1px solid #394244}
.sl-head strong{font-size:15px;font-weight:600;margin-right:auto}
.sl-stage-wrap{position:relative;min-height:0;display:grid;place-items:center;overflow:hidden;background:#0d1112;touch-action:none}
.sl-stage{position:relative;max-width:100%;max-height:100%;aspect-ratio:var(--sl-aspect);height:100%;display:grid;place-items:center}
.sl-original{display:block;width:100%;height:100%;object-fit:contain;user-select:none;-webkit-user-drag:none}
.sl-canvas{position:absolute;inset:0;width:100%;height:100%;touch-action:none;z-index:2}
.sl-fallback{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:none;z-index:3}
.sl-controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));align-items:center;gap:12px 18px;width:100%;padding:12px 16px}
.sl-control{display:grid;grid-template-columns:minmax(7.5rem,max-content) minmax(80px,1fr) 48px;align-items:center;gap:8px;color:#ccd5d6;min-width:0}
.sl-control span{min-width:0;overflow-wrap:anywhere;line-height:1.25}
.sl-control input{width:100%;accent-color:#68c5a4}
.sl-control output{min-width:42px;text-align:right;font-variant-numeric:tabular-nums;color:#fff}
.sl-actions{display:flex;gap:8px;margin-left:auto;grid-column:1/-1;justify-content:flex-end;flex-wrap:wrap}
.sl-panel button{font:inherit;color:#f4f7f7;background:#374143;border:1px solid #586366;border-radius:4px;padding:8px 13px;cursor:pointer}
.sl-panel button:hover{background:#465255}.sl-panel button.sl-confirm{background:#267856;border-color:#3b9c70}.sl-panel button:disabled{opacity:.5;cursor:wait}
.sl-status{min-height:18px;color:#e2b777;font-size:12px;line-height:1.35;max-width:min(70%,760px);overflow-wrap:anywhere}
@media(max-width:720px){.sl-backdrop{padding:0}.sl-panel{width:100vw;height:100dvh;border-radius:0}.sl-stage{height:auto;width:100%;aspect-ratio:var(--sl-aspect)}.sl-controls{grid-template-columns:minmax(0,1fr);gap:10px}.sl-control{grid-template-columns:minmax(7rem,max-content) minmax(70px,1fr) 48px}.sl-actions{width:100%;justify-content:flex-end}.sl-status{max-width:55%}.sl-head{align-items:flex-start;flex-wrap:wrap}.sl-head strong{flex:1 1 100%}.sl-status{max-width:100%}}
@media(max-width:420px){.sl-foot{padding:10px}.sl-controls{padding:6px}.sl-control{grid-template-columns:minmax(5.5rem,35%) minmax(45px,1fr) 44px;gap:6px}.sl-actions button{flex:1 1 auto}.sl-head{padding:10px}}
`;
document.head.append(style);

function queryNodeId(node) { return String(node.id); }
function withNode(url, nodeId) {
  const parsed = new URL(url, location.origin);
  if (!parsed.searchParams.has("node_id")) parsed.searchParams.set("node_id", nodeId);
  return parsed.pathname + parsed.search;
}
function inputValue(node, name, fallback) {
  return node.widgets?.find(widget => widget.name === name)?.value ?? fallback;
}
function getState(node) {
  const id = queryNodeId(node);
  if (!states.has(id)) states.set(id, {node, sceneId: null, preview: null, pose: null, live: null, token: 0, abort: null});
  const state = states.get(id);
  state.node = node;
  return state;
}
function assertCurrent(state, token, sceneId = state.sceneId) {
  return state.token === token && state.sceneId === sceneId && activePanel?.state === state;
}

async function fetchLatest(state, token) {
  const nodeId = queryNodeId(state.node);
  const response = await fetch(`${API}/scene/latest?node_id=${encodeURIComponent(nodeId)}`, {cache: "no-store"});
  if (!response.ok) {
    const error = new Error(response.status === 404 ? "NO_SCENE" : `SCENE_READ_${response.status}`);
    error.translationKey = response.status === 404 ? "error.noScene" : "error.sceneRead";
    throw error;
  }
  const latest = await response.json();
  if (state.token !== token) return null;
  const url = withNode(`${API}/scene/${encodeURIComponent(latest.scene_id)}`, nodeId);
  const detailsResponse = await fetch(url, {cache: "no-store"});
  if (!detailsResponse.ok) {
    const error = new Error(`SCENE_EXPIRED_${detailsResponse.status}`);
    error.translationKey = "error.sceneExpired";
    throw error;
  }
  const details = await detailsResponse.json();
  if (state.token !== token || details.node_id !== nodeId) return null;
  state.sceneId = details.scene_id;
  return details;
}

function closePanel(commit = false) {
  if (!activePanel) return;
  const panel = activePanel;
  activePanel = null;
  clearTimeout(serverDraftTimer);
  const {state, draft, cleanup} = panel;
  state.token++;
  state.abort?.abort();
  state.abort = null;
  state.live?.dispose();
  state.live = null;
  cleanup?.();
  panel.root.remove();
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
}

function setWidget(node, name, value) {
  const widget = node.widgets?.find(item => item.name === name);
  if (!widget) return;
  widget.value = value;
  widget.callback?.(value, app.canvas, node, app.canvas?.graph_mouse);
}

function syncPreview(panel, pose) {
  const {state, refs} = panel;
  panel.draft = {...pose};
  refs.centerU.value = pose.center[0];
  refs.centerV.value = pose.center[1];
  refs.size.value = pose.size;
  refs.margin.value = pose.margin;
  refs.centerUOut.value = pose.center[0].toFixed(3);
  refs.centerVOut.value = pose.center[1].toFixed(3);
  refs.sizeOut.value = pose.size.toFixed(2);
  refs.marginOut.value = pose.margin.toFixed(3);
  if (state.live?.ready) {
    const valid = state.live.evaluate(pose.center, pose.margin, pose.size, "visual-wrap", "circumferential-grid-v1");
    setStatus(panel, valid.ok ? "previewing" : "invalidPlacement", valid.ok ? {} : {reason: placementReason(valid.reason)});
    state.live.render(pose.center, pose.margin, pose.size, refs.image, refs.stageWrap, "visual-wrap", "circumferential-grid-v1");
    refs.confirm.disabled = !valid.ok;
  } else {
    setStatus(panel, "serverFallback");
    refs.confirm.disabled = false;
    scheduleServerDraft(panel);
  }
}

let serverDraftTimer = 0;
function scheduleServerDraft(panel) {
  clearTimeout(serverDraftTimer);
  panel.draftSeq = (panel.draftSeq || 0) + 1;
  const draftSeq = panel.draftSeq;
  serverDraftTimer = window.setTimeout(async () => {
    const {state, draft, refs} = panel;
    const token = state.token, sceneId = state.sceneId;
    try {
      const response = await fetch(`${API}/scene/${encodeURIComponent(sceneId)}/render`, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({node_id: queryNodeId(state.node), center_u: draft.center[0], center_v: draft.center[1], size: draft.size, margin: draft.margin}),
      });
      if (!response.ok) throw new Error(await response.text());
      const blob = await response.blob();
      if (!assertCurrent(state, token, sceneId) || panel.draftSeq !== draftSeq) return;
      if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = URL.createObjectURL(blob);
      refs.fallback.src = state.previewUrl;
      refs.fallback.style.display = "block";
    } catch (error) {
      if (assertCurrent(state, token, sceneId) && panel.draftSeq === draftSeq) {
        console.warn("SmartLabeler draft render failed", error);
        setStatus(panel, "draftRenderFailed");
      }
    }
  }, 90);
}

function createPanel(state, details) {
  const backdrop = document.createElement("div");
  backdrop.className = "sl-backdrop";
  const root = document.createElement("section");
  root.className = "sl-panel";
  const head = document.createElement("header");
  head.className = "sl-head";
  const title = document.createElement("strong");
  title.textContent = t("panelTitle");
  const status = document.createElement("span");
  status.className = "sl-status";
  head.append(title, status);

  const stageWrap = document.createElement("div");
  stageWrap.className = "sl-stage-wrap";
  const stage = document.createElement("div");
  stage.className = "sl-stage";
  const image = document.createElement("img");
  image.className = "sl-original";
  image.alt = t("originalAlt");
  image.src = withNode(details.original_url, queryNodeId(state.node));
  image.draggable = false;
  stage.style.setProperty("--sl-aspect", `${details.image_size.width} / ${details.image_size.height}`);
  const canvas = document.createElement("canvas");
  canvas.className = "sl-canvas";
  const fallback = document.createElement("img");
  fallback.className = "sl-fallback";
  fallback.alt = t("previewAlt");
  stage.append(image);
  stageWrap.append(stage, canvas, fallback);

  const footer = document.createElement("footer");
  footer.className = "sl-foot";
  const controls = document.createElement("div");
  controls.className = "sl-controls";
  const refs = {image, stageWrap, status, fallback, canvas, title, labels: [],
    visualReviewPending: details.visual_review?.status === "pending"};
  const addRange = (key, label, min, max, step, value, outputDigits) => {
    const wrap = document.createElement("label");
    wrap.className = "sl-control";
    const text = document.createElement("span"); text.textContent = t(label);
    const input = document.createElement("input"); input.type = "range"; input.min = min; input.max = max; input.step = step; input.value = value;
    const output = document.createElement("output"); output.value = Number(value).toFixed(outputDigits);
    input.addEventListener("input", () => {
      const pose = {...activePanel.draft};
      if (key === "center_u") pose.center[0] = Number(input.value);
      else if (key === "center_v") pose.center[1] = Number(input.value);
      else pose[key] = Number(input.value);
      syncPreview(activePanel, pose);
    });
    wrap.append(text, input, output); controls.append(wrap);
    refs.labels.push({key: label, element: text});
    refs[key === "center_u" ? "centerU" : key === "center_v" ? "centerV" : key] = input;
    refs[`${key === "center_u" ? "centerU" : key === "center_v" ? "centerV" : key}Out`] = output;
  };
  const initial = {
    center: [Number(inputValue(state.node, "center_u", 0.5)), Number(inputValue(state.node, "center_v", 0.5))],
    size: Number(inputValue(state.node, "size", 0.6)),
    margin: Number(inputValue(state.node, "margin", 0.04)),
  };
  refs.confirm = document.createElement("button");
  addRange("center_u", "horizontal", 0, 1, 0.001, initial.center[0], 3);
  addRange("center_v", "vertical", 0, 1, 0.001, initial.center[1], 3);
  addRange("size", "size", 0.1, 1.5, 0.01, initial.size, 2);
  addRange("margin", "margin", 0, 0.3, 0.005, initial.margin, 3);
  const actions = document.createElement("div"); actions.className = "sl-actions";
  const reset = document.createElement("button"); reset.textContent = t("reset"); refs.reset = reset;
  const cancel = document.createElement("button"); cancel.textContent = t("cancel"); refs.cancel = cancel;
  const confirm = refs.confirm; confirm.className = "sl-confirm"; confirm.textContent = t("confirm");
  refs.confirm = confirm;
  actions.append(reset, cancel, confirm); controls.append(actions); footer.append(controls);
  root.append(head, stageWrap, footer); backdrop.append(root); document.body.append(backdrop);

  const panel = {root: backdrop, state, initial: {...initial, center: [...initial.center]}, draft: {...initial, center: [...initial.center]}, refs, cleanup: null};
  activePanel = panel;
  state.pose = {...initial, center: [...initial.center]};
  state.live = new SurfaceLive(canvas, details.mesh);
  reset.addEventListener("click", () => syncPreview(panel, {...initial, center: [...initial.center]}));
  cancel.addEventListener("click", () => closePanel(false));
  backdrop.addEventListener("pointerdown", event => { if (event.target === backdrop) closePanel(false); });
  const onKey = event => { if (event.key === "Escape") closePanel(false); };
  window.addEventListener("keydown", onKey);
  panel.cleanup = () => window.removeEventListener("keydown", onKey);
  confirm.addEventListener("click", () => {
    const pose = panel.draft;
    setWidget(state.node, "center_u", pose.center[0]);
    setWidget(state.node, "center_v", pose.center[1]);
    setWidget(state.node, "size", pose.size);
    setWidget(state.node, "margin", pose.margin);
    state.pose = {...pose, center: [...pose.center]};
    closePanel(true);
    try {
      const queued = app.queuePrompt(0, 1);
      queued?.catch?.(error => { console.warn("SmartLabeler queue failed", error); window.alert(t("error.queueFailed")); });
    } catch (error) {
      console.warn("SmartLabeler queue failed", error);
      window.alert(t("error.queueFailed"));
    }
  });

  let pointerDown = false;
  const toChart = event => {
    const rect = image.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) return null;
    const x = (event.clientX - rect.left) / rect.width * details.image_size.width;
    const y = (event.clientY - rect.top) / rect.height * details.image_size.height;
    return [x, y];
  };
  const onPointerDown = event => { if (!toChart(event)) return; pointerDown = true; stageWrap.setPointerCapture?.(event.pointerId); onPointerMove(event); };
  const onPointerMove = event => {
    if (!pointerDown) return;
    const point = toChart(event);
    if (!point) return;
    const [x, y] = point, uv = state.live?.uvAt(x, y);
    if (!uv) return;
    const pose = {...panel.draft, center: [Math.max(0, Math.min(1, uv[0])), Math.max(0, Math.min(1, uv[1]))]};
    syncPreview(panel, pose);
  };
  const onPointerUp = () => { pointerDown = false; };
  stageWrap.addEventListener("pointerdown", onPointerDown);
  stageWrap.addEventListener("pointermove", onPointerMove);
  stageWrap.addEventListener("pointerup", onPointerUp);
  stageWrap.addEventListener("pointercancel", onPointerUp);
  const previousCleanup = panel.cleanup;
  panel.cleanup = () => {
    previousCleanup?.();
    stageWrap.removeEventListener("pointerdown", onPointerDown);
    stageWrap.removeEventListener("pointermove", onPointerMove);
    stageWrap.removeEventListener("pointerup", onPointerUp);
    stageWrap.removeEventListener("pointercancel", onPointerUp);
  };
  return panel;
}

async function openPanel(state, restoreDraft = null) {
  if (activePanel) closePanel(false);
  state.token++;
  const token = state.token;
  state.abort?.abort();
  state.abort = new AbortController();
  try {
    const details = await fetchLatest(state, token);
    if (!details || state.token !== token) return;
    const panel = createPanel(state, details);
    if (restoreDraft) applyPanelDraft(panel, restoreDraft);
    panel.draft.center = [...panel.draft.center];
    const current = () => assertCurrent(state, token, details.scene_id);
    let ready = false;
    try { ready = await state.live?.initTexture(withNode(details.label_url, queryNodeId(state.node)), {isCurrent: current}); }
    catch { ready = false; }
    if (!ready) {
      state.live?.dispose(); state.live = null;
      panel.refs.canvas?.remove();
      setStatus(panel, "serverFallbackShort");
      syncPreview(panel, panel.draft);
      return;
    }
    syncPreview(panel, panel.draft);
  } catch (error) {
    if (state.token === token) {
      const currentPanel = activePanel?.state === state ? activePanel : null;
      if (currentPanel) closePanel(false);
      console.warn("SmartLabeler panel open failed", error);
      window.alert(t(error.translationKey || "error.unexpected"));
    }
  }
}

let localeListenerBound = false;
app.registerExtension({
  name: "SmartLabeler.InteractivePlacement",
  async setup() {
    if (!globalThis.SmartLabelerSurfaceLive) globalThis.SmartLabelerSurfaceLive = SurfaceLive;
    await loadTranslations();
    if (!localeReload) localeReload = loadLocaleSnapshot();
    if (!localeListenerBound) {
      const settings = app.ui?.settings;
      if (settings?.addEventListener) {
        settings.addEventListener("Comfy.Locale.change", event => {
          const nextLocale = event.detail?.value ?? readLocale();
          applyLocale(nextLocale);
          const graph = app.graph?.serialize?.();
          const signatures = signaturesForGraph(graph);
          const savedNodes = {};
          for (const [id, state] of states) {
            savedNodes[id] = {
              signature: signatures[id] || null,
              sceneId: state.sceneId,
              pose: state.pose ? {...state.pose, center: [...state.pose.center]} : null,
            };
          }
          localeReload = {
            version: 1,
            nodes: savedNodes,
            activeNodeId: activePanel ? String(activePanel.state.node.id) : null,
            panelOpen: !!activePanel,
            draft: activePanel ? {...activePanel.draft, center: [...activePanel.draft.center]} : null,
          };
          saveLocaleSnapshot(localeReload);
          clearTimeout(localeResetTimer);
          localeResetTimer = window.setTimeout(finishLocaleReload, 20000);
        });
        localeListenerBound = true;
      }
    }
    if (localeReload) {
      window.setTimeout(() => {
        if (localeReload && graphNodesById().size) finishLocaleReload();
      }, 500);
    }
  },
  beforeConfigureGraph() {
    // Locale reloads are matched using stable per-node input signatures.
  },
  afterConfigureGraph() {
    if (!localeReload) return;
    finishLocaleReload();
  },
  nodeCreated(node) {
    if (node.comfyClass !== "SmartLabelerApply" || node.__smartLabelerBound) return;
    node.__smartLabelerBound = true;
    const state = getState(node);
    node.addWidget("button", t("openPanel"), null, () => openPanel(getState(node)), {serialize: false});
    const button = node.widgets?.find(widget => widget.name === t("openPanel"));
    if (button) {
      button.serialize = false;
      button.options = {...(button.options || {}), serialize: false};
      state.openWidget = button;
    }
    const priorExecuted = node.onExecuted;
    node.onExecuted = function(message) {
      priorExecuted?.call(this, message);
      const current = getState(this);
      current.token++;
      current.abort?.abort();
      if (activePanel?.state === current) closePanel(false);
      fetchLatest(current, current.token).catch(() => { current.sceneId = null; });
    };
    const priorRemoved = node.onRemoved;
    node.onRemoved = function() {
      priorRemoved?.call(this);
      if (localeReload) {
        state.removedForLocale = true;
        return;
      }
      disposeState(state);
    };
  },
});

api.addEventListener("execution_start", () => closePanel(false));
