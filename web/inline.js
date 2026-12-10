import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { SurfaceLive } from "./live-surface.js";
import { inputSignature, matchingLocalePlacement } from "./scene-state.js";

const API = "/smartlabeler/v1";
const states = new Map();
const SNAPSHOT_KEY = "smartlabeler.inline.locale.v2";
const BINDINGS_KEY = "smartlabeler.inline.scenes.v1";
let configurationGeneration = 0;
const LAYOUT_REVISION = "stable-height-v2";
const DEFAULT_NODE_WIDTH = 440;
const MIN_NODE_WIDTH = 360;
const MIN_PREVIEW_HEIGHT = 220;
const DEFAULT_PREVIEW_HEIGHT = 440;
const WHEEL_MIN_SIZE = 0.4;
const FALLBACK = {
  firstRun: "Run the workflow to build this image's placement surface.",
  loading: "Loading placement scene…", ready: "Drag the visible label to place it, then confirm.",
  serverPreview: "Live GPU preview is unavailable; using server-rendered previews.",
  previewFailed: "Preview failed. The draft is preserved; retry or check the server log.",
  invalid: "This placement is unavailable: {reason}", confirming: "Updating the workflow…",
  confirm: "Confirm", cancel: "Cancel", reset: "Reset", horizontal: "Horizontal position",
  vertical: "Vertical position", size: "Label size", margin: "Edge margin",
  originalAlt: "Original product image with label placement preview", previewAlt: "Server-rendered label preview",
  invalidPlacement: "This placement is unavailable: {reason}",
  status: {pendingRun:"Run workflow",loading:"Loading",ready:"Ready to place",pendingReview:"Review needed",serverPreview:"Server preview",confirming:"Updating",operationFailed:"Action failed"},
  help: "Drag the label to move it. Scroll over the label to resize it; scroll elsewhere to zoom the canvas. Wheel resizing stops at 0.40; use the size slider for smaller labels. Confirm to update both outputs.",
  instructions: "Drag label to move. Scroll over label to resize. Confirm to update output.",
  helpLabel: "Labeling controls help", reason: {
    central_metric_unavailable: "surface mapping is unavailable", no_valid_label_placement: "the label does not fit the valid surface area",
    bottom_wrap_unavailable: "the bottom edge cannot be wrapped", invalid_placement_mode: "placement mode is unavailable",
    label_visibility_below_minimum: "too little of the label is visible",
  }, error: {
    noScene: "No placement scene yet. Run the workflow first.", sceneRead: "Could not load the placement scene.",
    sceneExpired: "The placement scene expired. Run the node again.", queueFailed: "Could not queue the workflow.",
    unexpected: "The inline placement control encountered an error.",
  },
};

let catalogs = {};
let locale = "en";
let translationsReady;
let localeBound = false;
let executionHooksBound = false;

function normalizeLocale(value) { return String(value || "en").toLowerCase().startsWith("zh") ? "zh" : "en"; }
function currentLocale() { return normalizeLocale(app.ui?.settings?.getSettingValue?.("Comfy.Locale")); }
function atPath(object, path) { return path.split(".").reduce((value, part) => value?.[part], object); }
function t(key, vars = {}) {
  const value = atPath(catalogs[locale]?.smartlabeler, key) ?? atPath(catalogs.en?.smartlabeler, key) ?? atPath(FALLBACK, key) ?? key;
  return String(value).replace(/\{(\w+)\}/g, (_m, name) => String(vars[name] ?? ""));
}
async function loadTranslations() {
  try {
    const response = await fetch("/i18n", {cache: "no-store"});
    if (response.ok) catalogs = await response.json();
  } catch (error) { console.warn("SmartLabeler translations unavailable", error); }
  locale = currentLocale();
}

const style = document.createElement("style");
style.textContent = `
.sl-inline{box-sizing:border-box;width:100%;height:100%;min-width:260px;min-height:0;padding:8px;color:var(--input-text, #ddd);font:12px system-ui,sans-serif;display:flex;flex-direction:column;gap:8px;overflow:hidden;container-type:inline-size}
.sl-inline-head,.sl-inline-instructions,.sl-inline-detail,.sl-inline-controls,.sl-inline-actions{flex:0 0 auto}
.sl-inline *{box-sizing:border-box}.sl-inline-head{position:relative;display:grid;grid-template-columns:minmax(0,1fr) auto 24px;align-items:center;gap:8px;width:100%;min-width:0}
.sl-inline-title{min-width:0;font-size:12px;font-weight:600;line-height:1.2;white-space:normal;overflow-wrap:anywhere}.sl-inline-status{min-width:0;max-width:48cqw;font-size:11px;line-height:1.35;white-space:normal;overflow-wrap:anywhere;color:#d9b775;text-align:right}
.sl-inline-help-wrap{position:relative;width:24px;height:24px}.sl-inline .sl-inline-help{width:24px;height:24px;min-height:24px;padding:0;border-radius:50%;font-weight:700;line-height:1}.sl-inline-help-tip{display:none;position:absolute;z-index:5;right:0;top:calc(100% + 4px);width:260px;max-width:calc(100vw - 32px);padding:8px 10px;border:1px solid #606869;border-radius:3px;background:#252a2b;color:#eee;text-align:left;line-height:1.4;white-space:normal;overflow-wrap:anywhere;box-shadow:0 4px 12px #0008;pointer-events:none}.sl-inline-help-wrap:hover .sl-inline-help-tip,.sl-inline-help-wrap:focus-within .sl-inline-help-tip{display:block}
.sl-inline-detail{min-width:0;color:#d9b775;font-size:11px;line-height:1.4;white-space:normal;overflow-wrap:anywhere}.sl-inline-detail[hidden]{display:none!important}
.sl-inline-instructions{min-width:0;margin:0;color:#b9c1c2;font-size:11px;line-height:1.4;white-space:normal;overflow-wrap:anywhere;overflow:visible}
.sl-inline-preview{position:relative;flex:1 1 0;min-height:${MIN_PREVIEW_HEIGHT}px;height:auto;overflow:hidden;background:#101314;border:1px solid #4a5152;border-radius:3px;display:grid;place-items:center;touch-action:pan-x pan-y}
.sl-inline-stage{position:absolute;display:block;overflow:hidden;touch-action:none}.sl-inline-original,.sl-inline-fallback{position:absolute;inset:0;width:100%;height:100%;object-fit:fill;user-select:none;-webkit-user-drag:none}
.sl-inline-canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.sl-inline-fallback{display:none}.sl-inline-empty{position:absolute;inset:0;display:grid;place-items:center;padding:18px;text-align:center;color:#aab2b3;line-height:1.45;pointer-events:none}
.sl-inline-controls{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px 10px}.sl-inline-control{display:grid;grid-template-columns:minmax(0,1fr) 42px;grid-template-rows:auto auto;align-items:center;gap:3px 5px;min-width:0}
.sl-inline-control span{grid-column:1/-1;line-height:1.2;overflow-wrap:anywhere}.sl-inline-control input{width:100%;min-width:40px;margin:0;accent-color:#55b991}.sl-inline-control output{text-align:right;font-variant-numeric:tabular-nums}
.sl-inline-actions{display:flex;justify-content:flex-end;gap:6px;flex-wrap:wrap;min-width:0}.sl-inline button{font:inherit;min-height:28px;padding:4px 9px;color:#eee;background:#3a4142;border:1px solid #606869;border-radius:3px;cursor:pointer;white-space:normal;overflow-wrap:anywhere}.sl-inline button:hover{background:#4b5556}.sl-inline .sl-inline-confirm{background:#267856;border-color:#3c9c71}.sl-inline button:disabled{opacity:.52;cursor:wait}
.sl-inline [hidden]{display:none!important}.sl-inline-preview.is-dragging{cursor:grabbing}.sl-inline-preview.can-drag{cursor:grab}
@container (max-width:380px){.sl-inline-controls{grid-template-columns:repeat(2,minmax(0,1fr))}.sl-inline-status{max-width:42cqw}.sl-inline-actions button{flex:1 1 auto}}
`;
document.head.append(style);

function queryId(node) { return String(node.id); }
function withNode(url, id) {
  const parsed = new URL(url, location.origin);
  if (!parsed.searchParams.has("node_id")) parsed.searchParams.set("node_id", id);
  return parsed.pathname + parsed.search;
}
function widget(node, name) { return node.widgets?.find(item => item.name === name); }
function readPose(node) {
  return {center:[Number(widget(node,"center_u")?.value ?? 0.5), Number(widget(node,"center_v")?.value ?? 0.5)],
    size:Number(widget(node,"size")?.value ?? 0.6), margin:Number(widget(node,"margin")?.value ?? 0)};
}
function copyPose(pose) { return {center:[...pose.center],size:pose.size,margin:pose.margin}; }
function samePose(a,b) { return !!a&&!!b&&a.center[0]===b.center[0]&&a.center[1]===b.center[1]&&a.size===b.size&&a.margin===b.margin; }
function setWidget(node, name, value) {
  const item = widget(node, name);
  if (!item) throw new Error(`missing_widget:${name}`);
  item.value = value;
  item.callback?.(value, app.canvas, node, app.canvas?.graph_mouse);
}

function graphSignature(node) { return inputSignature(node, node.graph || app.graph); }

function rememberedScene(state) {
  try {
    const bindings = JSON.parse(sessionStorage.getItem(BINDINGS_KEY) || "[]");
    return bindings.find(item => item.nodeId === queryId(state.node) && item.signature === state.signature)?.sceneId || null;
  } catch { return null; }
}
function rememberScene(state) {
  if (!state.sceneId) return;
  try {
    const bindings = JSON.parse(sessionStorage.getItem(BINDINGS_KEY) || "[]")
      .filter(item => item.nodeId !== queryId(state.node) || item.signature !== state.signature);
    bindings.unshift({nodeId:queryId(state.node),signature:state.signature,sceneId:state.sceneId});
    sessionStorage.setItem(BINDINGS_KEY, JSON.stringify(bindings.slice(0,16)));
  } catch (error) { console.warn("SmartLabeler scene binding could not be saved",error); }
}

function updateStatus(state, message, reason = null) {
  if (!state.refs) return;
  state.statusMessage = message;
  state.statusReason = reason;
  let statusKey = "status.pendingRun";
  let detail = "";
  if (message === "loading") statusKey = "status.loading";
  else if (message === "confirming") statusKey = "status.confirming";
  else if (message === "ready") statusKey = state.visualReviewPending ? "status.pendingReview" : "status.ready";
  else if (message === "invalid") {
    statusKey = state.visualReviewPending ? "status.pendingReview" : "status.ready";
    detail = t("invalidPlacement", {reason: reason ? t(`reason.${reason}`) : ""});
  } else if (message === "serverPreview") {
    statusKey = state.visualReviewPending ? "status.pendingReview" : "status.serverPreview";
    detail = t(message);
  } else if (message === "previewFailed") {
    statusKey = "status.operationFailed";
    detail = t(message);
  } else if (message.startsWith("error.")) {
    if (message !== "error.noScene") statusKey = "status.operationFailed";
    detail = message === "error.noScene" ? "" : t(message);
  }
  state.refs.status.textContent = t(statusKey);
  if (state.visualReviewPending && ["ready", "invalid", "serverPreview"].includes(message)) {
    state.refs.status.setAttribute("aria-description", t("pendingReview"));
  } else {
    state.refs.status.removeAttribute("aria-description");
  }
  state.refs.detail.textContent = detail;
  state.refs.detail.hidden = !detail;
}

function syncDraftControls(state) {
  for (const item of state.refs.controls) {
    const value = item.key === "center_u" ? state.draft.center[0] : item.key === "center_v" ? state.draft.center[1] : state.draft[item.key];
    item.input.value = String(value);
    item.output.value = Number(value).toFixed(item.digits);
  }
}

function setConfirming(state, confirming) {
  if(confirming)resetWheelGesture(state);
  state.confirming = confirming;
  for (const item of state.refs.controls) item.input.disabled = confirming;
  state.refs.reset.disabled = confirming;
  state.refs.cancel.disabled = confirming;
  state.refs.confirm.textContent = confirming ? t("confirming") : t("confirm");
  state.refs.confirm.disabled = confirming;
}
function setFallbackVisible(state, visible) {
  if (!state.refs) return;
  state.refs.fallback.style.display = visible ? "block" : "none";
  state.refs.original.style.visibility = visible ? "hidden" : "visible";
}

function applyLocale() {
  locale = currentLocale();
  for (const state of states.values()) {
    if (!state.refs) continue;
    for (const [key, element] of state.refs.labels) element.textContent = t(key);
    state.refs.title.textContent = t("panelTitle");
    state.refs.help.setAttribute("aria-label", t("helpLabel"));
    state.refs.help.title = t("helpLabel");
    state.refs.helpTip.textContent = t("help");
    state.refs.original.alt = t("originalAlt");
    state.refs.fallback.alt = t("previewAlt");
    state.refs.reset.textContent = t("reset");
    state.refs.cancel.textContent = t("cancel");
    state.refs.confirm.textContent = state.confirming ? t("confirming") : t("confirm");
    if (state.statusMessage) updateStatus(state, state.statusMessage, state.statusReason);
  }
}

function makeSnapshot() {
  const nodes = {};
  for (const [id, state] of states) nodes[id] = {signature:graphSignature(state.node),sceneId:state.sceneId,draft:copyPose(state.pendingPose || state.draft),committed:copyPose(state.confirming ? readPose(state.node) : state.committed)};
  try { sessionStorage.setItem(SNAPSHOT_KEY, JSON.stringify({version:2,at:Date.now(),nodes})); } catch {}
}
function readSnapshot() {
  try {
    const value = JSON.parse(sessionStorage.getItem(SNAPSHOT_KEY)||"null");
    if (value?.version === 2 && Date.now()-value.at < 60000) return value;
  } catch {}
  return null;
}

function fitStage(state) {
  if (!state.refs || !state.details) return;
  const wrap = state.refs.preview;
  const {width,height} = state.details.image_size;
  const boxWidth = wrap.clientWidth;
  const boxHeight = wrap.clientHeight;
  if (!boxWidth || !boxHeight) return;
  const scale = Math.min(boxWidth/width,boxHeight/height);
  const w = Math.max(1,Math.round(width*scale)), h = Math.max(1,Math.round(height*scale));
  Object.assign(state.refs.stage.style,{width:`${w}px`,height:`${h}px`,left:`${(boxWidth-w)/2}px`,top:`${(boxHeight-h)/2}px`});
  scheduleDraw(state);
}
function scheduleDraw(state) {
  if (state.raf || !state.refs || !state.details || document.hidden || !state.visible) return;
  state.raf = requestAnimationFrame(() => {
    state.raf = 0;
    if (state.confirming) return;
    if (state.live?.ready) {
      const result = state.live.evaluate(state.draft.center,state.draft.margin,state.draft.size,"visual-wrap",state.mappingMode);
      updateStatus(state,result.ok?"ready":"invalid",result.ok?null:result.reason);
      state.refs.confirm.disabled = !result.ok || state.confirming;
      if(state.live.render(state.draft.center,state.draft.margin,state.draft.size,state.refs.stage,state.refs.preview,"visual-wrap",state.mappingMode))state.displayedPose=copyPose(state.draft);
      setFallbackVisible(state,false);
    } else {
      updateStatus(state,"serverPreview");
      state.refs.confirm.disabled = state.confirming;
      requestServerPreview(state);
    }
  });
}
function updatePose(state, pose) {
  state.draft = copyPose(pose);
  syncDraftControls(state);
  scheduleDraw(state);
}

function requestServerPreview(state) {
  if (!state.sceneId || state.live?.ready || state.disposed) return;
  clearTimeout(state.previewTimer);
  const seq=++state.previewSeq;
  state.previewAbort?.abort();
  state.previewTimer = setTimeout(async () => {
    const abort = new AbortController();
    state.previewAbort = abort;
    const token = state.token, sceneId = state.sceneId;
    const pose = copyPose(state.draft);
    try {
      const response = await fetch(`${API}/scene/${encodeURIComponent(sceneId)}/render`,{
        method:"POST",headers:{"Content-Type":"application/json"},signal:abort.signal,
        body:JSON.stringify({node_id:queryId(state.node),center_u:pose.center[0],center_v:pose.center[1],size:pose.size,margin:pose.margin}),
      });
      if (!response.ok) throw new Error(`preview_http_${response.status}`);
      const blob = await response.blob();
      if (state.disposed || state.token!==token || state.sceneId!==sceneId || state.previewSeq!==seq) return;
      const url=URL.createObjectURL(blob), image=new Image();image.src=url;
      try { await image.decode(); }
      catch(error) { URL.revokeObjectURL(url);throw error; }
      if (state.disposed || state.token!==token || state.sceneId!==sceneId || state.previewSeq!==seq) { URL.revokeObjectURL(url);return; }
      const previousUrl=state.previewUrl;
      state.refs.fallback.src=url;state.previewUrl=url;setFallbackVisible(state,true);state.displayedPose=copyPose(pose);
      if(previousUrl)URL.revokeObjectURL(previousUrl);
      updateStatus(state,"serverPreview");
    } catch (error) {
      if (error.name!=="AbortError" && !state.disposed && state.token===token && state.previewSeq===seq) {
        console.warn("SmartLabeler inline preview failed",error);updateStatus(state,"previewFailed");
      }
    }
  },90);
}

async function fetchScene(state, preferredId = null) {
  resetWheelGesture(state);state.dragging=false;state.lastPointerArea=null;
  const id = queryId(state.node), token = ++state.token, signature = state.signature;
  state.previewAbort?.abort();clearTimeout(state.previewTimer);state.previewSeq++;
  state.sceneAbort?.abort();
  state.sceneAbort = new AbortController();
  updateStatus(state,"loading");
  let sceneId = preferredId || state.sceneId || rememberedScene(state);
  if (!sceneId) {
    throw new Error("no_scene");
  }
  const response=await fetch(withNode(`${API}/scene/${encodeURIComponent(sceneId)}`,id),{cache:"no-store",signal:state.sceneAbort.signal});
  if (!response.ok) throw new Error(response.status===404?"scene_expired":"scene_read");
  const details=await response.json();
  if (state.disposed || state.token!==token || String(details.node_id)!==id || details.scene_id!==sceneId || state.signature!==signature) return;
  state.sceneId=sceneId;rememberScene(state);state.details=details;state.visualReviewPending=details.visual_review?.status==="pending";
  state.refs.empty.hidden=true;
  state.live?.dispose();state.live=new SurfaceLive(state.refs.canvas,details.mesh);
  state.displayedPose=null;
  state.refs.original.src=withNode(details.original_url,id);
  state.refs.original.style.visibility="visible";
  state.refs.fallback.style.display="none";
  state.mappingMode=state.mappingMode||"circumferential-grid-v1";
  fitStage(state);
  let ready=false;
  try { ready=await state.live.initTexture(withNode(details.label_url,id),{isCurrent:()=>!state.disposed&&state.token===token&&state.sceneId===sceneId}); }
  catch(error) { console.warn("SmartLabeler WebGL setup failed; retaining CPU picking",error); }
  if (state.disposed || state.token!==token || state.sceneId!==sceneId) return;
  state.gpuReady=ready;
  // Scene/texture loading never changes placement: configure/execution owns it.
  // In CPU mode request a preview for this draft; the saved preview has no pose metadata.
  syncDraftControls(state);
  updateStatus(state,ready?"ready":"serverPreview");
  scheduleDraw(state);
}

function invalidateScene(state) {
  resetWheelGesture(state);state.dragging=false;state.lastPointerArea=null;
  state.token++;state.sceneAbort?.abort();state.previewAbort?.abort();clearTimeout(state.previewTimer);
  state.sceneId=null;state.details=null;state.live?.dispose();state.live=null;state.gpuReady=false;
  state.displayedPose=null;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);state.previewUrl=null;
  if (state.refs) { state.refs.original.removeAttribute("src");state.refs.fallback.removeAttribute("src");state.refs.fallback.style.display="none";state.refs.original.style.visibility="visible";state.refs.empty.hidden=false;updateStatus(state,"error.noScene"); }
}

function inputChanged(state) {
  if (state.disposed) return;
  if (Date.now()-(state.lastSignatureCheck||0)<250) return;
  state.lastSignatureCheck=Date.now();
  const next=graphSignature(state.node);
  if (next===state.signature) return;
  console.info("SmartLabeler scene input changed",{nodeId:queryId(state.node),before:state.signature,after:next});
  state.signature=next;
  invalidateScene(state);
}

function resetWheelGesture(state) {
  clearTimeout(state.wheelTimer);
  state.wheelTimer=0;
  state.wheelOwner=null;
  state.wheelLastAt=0;
  state.wheelAnchor=null;
}

function forwardToCanvas(type,event) {
  const canvas=app.canvas?.canvas;
  if (!canvas) return;
  const names={pointerdown:"mousedown",pointermove:"mousemove",pointerup:"mouseup",pointercancel:"mouseup"};
  const buttons=type==="pointerup"||type==="pointercancel"?0:event.buttons;
  canvas.dispatchEvent(new MouseEvent(names[type],{bubbles:true,cancelable:true,view:window,clientX:event.clientX,clientY:event.clientY,button:event.button||0,buttons:buttons||0,ctrlKey:event.ctrlKey,shiftKey:event.shiftKey,altKey:event.altKey,metaKey:event.metaKey}));
}

function forwardWheelToCanvas(event) {
  const canvas=app.canvas?.canvas;
  if(!canvas)return false;
  canvas.dispatchEvent(new WheelEvent("wheel",{
    bubbles:true,cancelable:true,composed:true,view:window,
    clientX:event.clientX,clientY:event.clientY,
    screenX:event.screenX,screenY:event.screenY,
    deltaX:event.deltaX,deltaY:event.deltaY,deltaZ:event.deltaZ,deltaMode:event.deltaMode,
    ctrlKey:event.ctrlKey,shiftKey:event.shiftKey,altKey:event.altKey,metaKey:event.metaKey,
  }));
  return true;
}

function normalizedWheelPixels(event,state) {
  if(event.deltaMode===WheelEvent.DOM_DELTA_LINE){
    const lineHeight=Number.parseFloat(getComputedStyle(state.refs.root).lineHeight)||16;
    return [event.deltaX*lineHeight,event.deltaY*lineHeight];
  }
  if(event.deltaMode===WheelEvent.DOM_DELTA_PAGE){
    const pageHeight=Math.max(1,state.refs.preview.clientHeight);
    return [event.deltaX*state.refs.preview.clientWidth,event.deltaY*pageHeight];
  }
  return [event.deltaX,event.deltaY];
}

function makeUI(state) {
  const root=document.createElement("section");root.className="sl-inline";
  const header=document.createElement("header");header.className="sl-inline-head";
  const title=document.createElement("strong");title.className="sl-inline-title";title.textContent=t("panelTitle");
  const status=document.createElement("span");status.className="sl-inline-status";status.setAttribute("role","status");status.setAttribute("aria-live","polite");
  const helpWrap=document.createElement("span");helpWrap.className="sl-inline-help-wrap";
  const help=document.createElement("button");help.type="button";help.className="sl-inline-help";help.textContent="i";help.setAttribute("aria-label",t("helpLabel"));help.title=t("helpLabel");
  const helpTip=document.createElement("span");helpTip.className="sl-inline-help-tip";helpTip.id=`smartlabeler-help-${queryId(state.node)}`;helpTip.setAttribute("role","tooltip");helpTip.textContent=t("help");help.setAttribute("aria-describedby",helpTip.id);
  helpWrap.append(help,helpTip);header.append(title,status,helpWrap);
  const instructions=document.createElement("p");instructions.className="sl-inline-instructions";instructions.textContent=t("instructions");
  const detail=document.createElement("div");detail.className="sl-inline-detail";detail.hidden=true;detail.setAttribute("role","status");detail.setAttribute("aria-live","polite");
  const preview=document.createElement("div");preview.className="sl-inline-preview";
  const stage=document.createElement("div");stage.className="sl-inline-stage";
  const original=document.createElement("img");original.className="sl-inline-original";original.alt=t("originalAlt");original.draggable=false;
  const fallback=document.createElement("img");fallback.className="sl-inline-fallback";fallback.alt=t("previewAlt");fallback.draggable=false;
  stage.append(original,fallback);
  const canvas=document.createElement("canvas");canvas.className="sl-inline-canvas";
  const empty=document.createElement("div");empty.className="sl-inline-empty";empty.textContent=t("firstRun");
  preview.append(stage,canvas,empty);
  const controls=document.createElement("div");controls.className="sl-inline-controls";
  const refs={root,title,status,instructions,detail,help,helpTip,preview,stage,original,fallback,canvas,empty,controlsContainer:controls,labels:[["instructions",instructions]],controlItems:[]};
  const ranges=[["center_u","horizontal",0,1,.001,3],["center_v","vertical",0,1,.001,3],["size","size",.1,1.5,.001,3]];
  for(const [key,label,min,max,step,digits] of ranges){
    const row=document.createElement("label");row.className="sl-inline-control";
    const caption=document.createElement("span");caption.textContent=t(label);
    const input=document.createElement("input");input.type="range";input.min=String(min);input.max=String(max);input.step=String(step);
    const output=document.createElement("output");
    input.addEventListener("input",()=>{
      const pose=copyPose(state.draft);const value=Number(input.value);
      if(key==="center_u")pose.center[0]=value;else if(key==="center_v")pose.center[1]=value;else pose[key]=value;
      updatePose(state,pose);
    });
    for(const eventName of ["pointerdown","pointerup","click","wheel"]) input.addEventListener(eventName,event=>event.stopPropagation());
    row.append(caption,input,output);controls.append(row);refs.labels.push([label,caption]);refs.controlItems.push({key,input,output,digits});
  }
  const actions=document.createElement("div");actions.className="sl-inline-actions";
  const reset=document.createElement("button");reset.type="button";reset.textContent=t("reset");
  const cancel=document.createElement("button");cancel.type="button";cancel.textContent=t("cancel");
  const confirm=document.createElement("button");confirm.type="button";confirm.className="sl-inline-confirm";confirm.textContent=t("confirm");
  refs.reset=reset;refs.cancel=cancel;refs.confirm=confirm;refs.controls=refs.controlItems;
  refs.header=header;refs.actions=actions;
  actions.append(reset,cancel,confirm);root.append(header,instructions,detail,preview,controls,actions);
  state.refs=refs;
  state.draft=readPose(state.node);state.committed=copyPose(state.draft);
  for(const item of refs.controlItems){const value=item.key==="center_u"?state.draft.center[0]:item.key==="center_v"?state.draft.center[1]:state.draft[item.key];item.input.value=String(value);item.output.value=Number(value).toFixed(item.digits);}
  reset.addEventListener("click",()=>{resetWheelGesture(state);const defaults={center:[.5,.5],size:.6,margin:state.committed.margin};updatePose(state,defaults);});
  cancel.addEventListener("click",()=>{resetWheelGesture(state);updatePose(state,state.committed);});
  confirm.addEventListener("click",()=>confirmDraft(state));
  for(const button of [reset,cancel,confirm])button.addEventListener("pointerdown",event=>event.stopPropagation());
  const observer=new ResizeObserver(()=>fitStage(state));observer.observe(preview);state.resizeObserver=observer;
  const visibility=new IntersectionObserver(entries=>{state.visible=entries[0]?.isIntersecting??true;if(state.visible)scheduleDraw(state);});visibility.observe(root);state.visibilityObserver=visibility;

  let drag=null,passThrough=false;
  const coords=event=>{if(!state.details)return null;const rect=stage.getBoundingClientRect();if(!rect.width||!rect.height||event.clientX<rect.left||event.clientX>rect.right||event.clientY<rect.top||event.clientY>rect.bottom)return null;return [(event.clientX-rect.left)/rect.width*state.details.image_size.width,(event.clientY-rect.top)/rect.height*state.details.image_size.height];};
  const visiblePose=()=>state.displayedPose||state.draft;
  const hitLabel=event=>{const point=coords(event),pose=visiblePose();return point&&state.live?.labelHitAt(point[0],point[1],pose.center,pose.margin,pose.size,state.mappingMode)?point:null;};
  const armWheelGesture=event=>{
    state.wheelOwner="label";
    state.wheelLastAt=Date.now();
    state.wheelAnchor=[event.clientX,event.clientY];
    clearTimeout(state.wheelTimer);
    state.wheelTimer=setTimeout(()=>resetWheelGesture(state),205);
  };
  preview.addEventListener("wheel",event=>{
    if(event.ctrlKey||event.metaKey){resetWheelGesture(state);event.stopPropagation();return;}
    const [deltaX,deltaY]=normalizedWheelPixels(event,state);
    const horizontal=Math.abs(deltaX)>Math.abs(deltaY);
    const point=hitLabel(event);
    const nearAnchor=state.wheelAnchor&&Math.hypot(event.clientX-state.wheelAnchor[0],event.clientY-state.wheelAnchor[1])<=2;
    const sticky=!point&&state.wheelOwner==="label"&&Date.now()-state.wheelLastAt<=200&&nearAnchor;
    if(horizontal||(!point&&!sticky)){
      resetWheelGesture(state);
      if(forwardWheelToCanvas(event)){event.preventDefault();event.stopPropagation();}
      return;
    }
    event.preventDefault();event.stopPropagation();
    armWheelGesture(event);
    if(state.confirming||state.dragging||Math.abs(deltaY)<1e-9)return;
    const normalized=Math.max(-100,Math.min(100,deltaY));
    const current=state.draft.size;
    const next=normalized>0
      ? (current<=WHEEL_MIN_SIZE?current:Math.max(WHEEL_MIN_SIZE,current*Math.pow(1.05,-normalized/100)))
      : Math.min(1.5,current*Math.pow(1.05,-normalized/100));
    if(next===current)return;
    const pose=copyPose(state.draft);pose.size=next;updatePose(state,pose);
  },{passive:false});
  preview.addEventListener("pointerdown",event=>{
    if(state.confirming){event.preventDefault();event.stopPropagation();return;}
    if(event.target.closest("button,input"))return;
    const point=coords(event),pose=visiblePose();const uv=point&&state.live?.uvAt(point[0],point[1],state.mappingMode);
    const label=point&&state.live?.labelHitAt(point[0],point[1],pose.center,pose.margin,pose.size,state.mappingMode);
    if(uv&&label){if(!samePose(state.draft,pose))updatePose(state,pose);drag={pointerId:event.pointerId,offset:[pose.center[0]-uv[0],pose.center[1]-uv[1]]};state.dragging=true;resetWheelGesture(state);preview.classList.add("is-dragging");preview.setPointerCapture?.(event.pointerId);event.preventDefault();event.stopPropagation();}
    else {resetWheelGesture(state);passThrough=true;preview.setPointerCapture?.(event.pointerId);forwardToCanvas("pointerdown",event);}
  });
  preview.addEventListener("pointermove",event=>{
    if(drag&&drag.pointerId===event.pointerId){const point=coords(event);const uv=point&&state.live?.uvAt(point[0],point[1],state.mappingMode);if(uv){const next=copyPose(state.draft);next.center=[Math.max(0,Math.min(1,uv[0]+drag.offset[0])),Math.max(0,Math.min(1,uv[1]+drag.offset[1]))];updatePose(state,next);}event.preventDefault();event.stopPropagation();}
    else if(passThrough)forwardToCanvas("pointermove",event);
    else {const point=hitLabel(event);if(point){state.lastPointerArea="label";}else{state.lastPointerArea="other";resetWheelGesture(state);}}
  });
  const endDrag=event=>{if(drag&&drag.pointerId===event.pointerId){drag=null;state.dragging=false;preview.classList.remove("is-dragging");if(preview.hasPointerCapture?.(event.pointerId))preview.releasePointerCapture(event.pointerId);}else if(passThrough){forwardToCanvas(event.type,event);passThrough=false;}};
  preview.addEventListener("pointerup",endDrag);preview.addEventListener("pointercancel",endDrag);
  preview.addEventListener("lostpointercapture",event=>{if(drag?.pointerId===event.pointerId){drag=null;state.dragging=false;preview.classList.remove("is-dragging");}if(passThrough){forwardToCanvas("pointercancel",event);passThrough=false;}});
  preview.addEventListener("pointerleave",()=>{if(!drag)preview.classList.remove("can-drag");resetWheelGesture(state);state.lastPointerArea=null;});
  preview.addEventListener("pointermove",event=>{if(drag)return;const point=coords(event),pose=visiblePose();const label=point&&state.live?.labelHitAt(point[0],point[1],pose.center,pose.margin,pose.size,state.mappingMode);preview.classList.toggle("can-drag",!!label);});
  return root;
}

function addDOMWidget(node,state){
  const root=makeUI(state);
  const dom=node.addDOMWidget("smartlabeler_inline_preview","smartlabeler_inline",root,{
    serialize:false,hideOnZoom:false,getMinHeight:()=>minimumWidgetHeight(state),
    surfaces:{canvas:"shown",vueNode:"never",panel:"never"},
  });
  if(dom){dom.serialize=false;dom.options={...(dom.options||{}),serialize:false};}
  for(const name of ["center_u","center_v","size","margin"]){const item=widget(node,name);if(item){item.hidden=true;item.computeSize=()=>[0,0];}}
  const open=widget(node,"打开贴标面板")||widget(node,"Open labeling panel");if(open){open.hidden=true;open.computeSize=()=>[0,0];open.serialize=false;}
  state.domWidget=dom;
}

function minimumWidgetHeight(state) {
  const refs=state.refs;
  if(!refs)return MIN_PREVIEW_HEIGHT+96;
  const style=getComputedStyle(refs.root);
  const px=value=>Number.parseFloat(value)||0;
  const padding=px(style.paddingTop)+px(style.paddingBottom);
  const gap=px(style.rowGap||style.gap);
  const header=refs.header.offsetHeight||28;
  const instructions=refs.instructions.offsetHeight||16;
  const detail=refs.detail.hidden?0:refs.detail.offsetHeight;
  const controls=refs.controlsContainer.scrollHeight||44;
  const actions=refs.actions.offsetHeight||32;
  const visibleRows=refs.detail.hidden?5:6;
  return Math.ceil(padding+header+instructions+detail+controls+actions+gap*(visibleRows-1)+MIN_PREVIEW_HEIGHT);
}

function nodeMinimumHeight(node,state) {
  try {
    const height=Number(node.computeSize?.()?.[1]);
    if(Number.isFinite(height)&&height>0)return height;
  } catch(error) { console.warn("SmartLabeler could not measure minimum node size",error); }
  return minimumWidgetHeight(state)+96;
}

function reasonableNodeSize(size) {
  return Array.isArray(size)&&size.length===2&&size.every(value=>Number.isFinite(Number(value))&&Number(value)>0)
    &&Number(size[0])>=MIN_NODE_WIDTH&&Number(size[1])<=Math.max(4096,Number(size[0])*8);
}

function scheduleLayoutMigration(node,state) {
  if(!state||state.disposed||state.layoutMigrationScheduled)return;
  if(node.properties?.smartlabeler_inline_layout_revision===LAYOUT_REVISION&&reasonableNodeSize([...node.size]))return;
  state.layoutMigrationScheduled=true;
  const waitForStableContent=(done,previous=null,stableFrames=0,attempt=0)=>requestAnimationFrame(()=>{
    if(state.disposed){state.layoutMigrationScheduled=false;return;}
    const metrics=[state.refs.header.offsetHeight,state.refs.instructions.offsetHeight,state.refs.controlsContainer.scrollHeight,state.refs.actions.offsetHeight];
    const stable=previous&&metrics.every((value,index)=>Math.abs(value-previous[index])<=1);
    if(stable&&document.fonts?.status!=='loading')stableFrames+=1;else stableFrames=0;
    if(stableFrames>=3||attempt>=90){done();return;}
    waitForStableContent(done,metrics,stableFrames,attempt+1);
  });
  const applyMigration=()=>{
    if(state.disposed){state.layoutMigrationScheduled=false;return;}
    const currentWidth=Number(node.size?.[0]);
    const width=Number.isFinite(currentWidth)&&currentWidth>=MIN_NODE_WIDTH?currentWidth:DEFAULT_NODE_WIDTH;
    const finishMigration=()=>{
      node.properties=node.properties||{};
      node.properties.smartlabeler_inline_layout_revision=LAYOUT_REVISION;
      node.properties.smartlabeler_inline_saved_size=[...node.size];
      state.layoutMigrationScheduled=false;
      state.layoutMigrated=true;
      node.setDirtyCanvas?.(true,true);
    };
    const previousRevision=node.properties?.smartlabeler_inline_layout_revision;
    if(previousRevision==="stable-height-v1"||previousRevision===LAYOUT_REVISION){
      const current=[...node.size],saved=node.properties?.smartlabeler_inline_saved_size;
      const preserved=reasonableNodeSize(current)?current:reasonableNodeSize(saved)?saved:null;
      if(preserved){node.setSize?.(preserved.map(Number));node.arrange?.();finishMigration();return;}
    }
    node.setSize?.([width,Math.ceil(nodeMinimumHeight(node,state)+DEFAULT_PREVIEW_HEIGHT-MIN_PREVIEW_HEIGHT)]);
    node.arrange?.();
    const settlePreview=(pass=0,previous=null,stableFrames=0,attempt=0)=>requestAnimationFrame(()=>{
      if(state.disposed){state.layoutMigrationScheduled=false;return;}
      const preview=state.refs.preview;
      const previewHeight=preview.clientHeight;
      const dimensions=[preview.clientWidth,previewHeight];
      const stable=previous&&dimensions.every((value,index)=>Math.abs(value-previous[index])<=1);
      stableFrames=stable?stableFrames+1:0;
      if((!previewHeight||stableFrames<2)&&attempt<120){settlePreview(pass,dimensions,stableFrames,attempt+1);return;}
      const correction=previewHeight?DEFAULT_PREVIEW_HEIGHT-previewHeight:0;
      if(previewHeight&&Math.abs(correction)>1&&pass<6){
        node.setSize?.([width,Math.ceil(node.size[1]+correction)]);
        node.arrange?.();
        settlePreview(pass+1,null,0,0);
        return;
      }
      if(!previewHeight||Math.abs(correction)>1){
        state.layoutMigrationScheduled=false;
        return;
      }
      finishMigration();
    });
    settlePreview();
  };
  const waitForWidget=(attempt=0)=>requestAnimationFrame(()=>{
    if(state.disposed){state.layoutMigrationScheduled=false;return;}
    const root=state.refs?.root;
    if((!root?.isConnected||!root.clientWidth)&&attempt<20){waitForWidget(attempt+1);return;}
    Promise.resolve(document.fonts?.ready).catch(()=>{}).then(()=>waitForStableContent(applyMigration));
  });
  waitForWidget();
}

async function confirmDraft(state){
  if(state.confirming||!state.sceneId)return;
  const pendingPose=copyPose(state.draft);pendingPose.size=Math.max(0.1,Math.min(1.5,Math.round(pendingPose.size*1000)/1000));
  if(!samePose(state.draft,pendingPose))updatePose(state,pendingPose);
  const validation=state.live?.evaluate(pendingPose.center,pendingPose.margin,pendingPose.size,"visual-wrap",state.mappingMode);
  if(validation&&!validation.ok){updateStatus(state,"invalid",validation.reason);return;}
  state.pendingPose=copyPose(pendingPose);state.pendingPromptId=null;state.outputsByPrompt.clear();state.terminalsByPrompt.clear();
  setConfirming(state,true);updateStatus(state,"confirming");
  try{
    setWidget(state.node,"center_u",state.pendingPose.center[0]);setWidget(state.node,"center_v",state.pendingPose.center[1]);setWidget(state.node,"size",state.pendingPose.size);setWidget(state.node,"margin",state.pendingPose.margin);
    const accepted=await app.queuePrompt(0,1);
    if(accepted===false&&!state.pendingPromptId&&!app.processingQueue&&!(app.queueItems?.length))failConfirmation(state,"error.queueFailed");
  }catch(error){
    console.error("SmartLabeler workflow queue failed",error);failConfirmation(state,"error.queueFailed");
  }
}

function failConfirmation(state,statusKey){
  if(!state.confirming)return;
  state.draft=copyPose(state.pendingPose||state.draft);
  state.pendingPose=null;state.pendingPromptId=null;state.outputsByPrompt.clear();state.terminalsByPrompt.clear();
  setConfirming(state,false);syncDraftControls(state);updateStatus(state,statusKey);scheduleDraw(state);
}

function finishConfirmation(state,promptId,success){
  if(!state.confirming||state.pendingPromptId!==String(promptId))return;
  const output=state.outputsByPrompt.get(String(promptId));
  if(!success){failConfirmation(state,"interrupted");return;}
  state.committed=readPose(state.node);state.draft=copyPose(state.committed);
  state.pendingPose=null;state.pendingPromptId=null;state.outputsByPrompt.clear();state.terminalsByPrompt.clear();
  setConfirming(state,false);syncDraftControls(state);updateStatus(state,"loading");
  const sceneId=output?.smartlabeler_scene_id?.[0]||output?.ui?.smartlabeler_scene_id?.[0]||null;
  fetchScene(state,sceneId).catch(error=>{
    if(error.name==="AbortError")return;
    console.warn("SmartLabeler output succeeded but its preview could not be refreshed",error);
    updateStatus(state,"error.previewRefreshFailed");
  });
}

function rememberPromptEvent(map,promptId,value){
  if(!promptId)return;
  map.set(String(promptId),value);
  while(map.size>8)map.delete(map.keys().next().value);
}

function assignPromptId(state,promptId){
  if(!state.confirming||!promptId)return;
  const id=String(promptId);state.pendingPromptId=id;
  const terminal=state.terminalsByPrompt.get(id);
  if(terminal){finishConfirmation(state,id,terminal==="execution_success");return;}
  const output=state.outputsByPrompt.get(id);
  if(output)state.pendingOutput=output;
}

function bindExecutionHooks(){
  if(executionHooksBound)return;
  executionHooksBound=true;
  const originalQueuePrompt=api.queuePrompt;
  if(typeof originalQueuePrompt==="function")api.queuePrompt=async function(...args){
    const output=args[1]?.output||{};
    const waiting=[...states.values()].filter(state=>state.confirming&&Object.hasOwn(output,queryId(state.node)));
    try{
      const response=await originalQueuePrompt.apply(this,args);
      for(const state of waiting){
        if(response?.prompt_id)assignPromptId(state,response.prompt_id);
        else failConfirmation(state,"error.queueFailed");
      }
      return response;
    }catch(error){
      for(const state of waiting)failConfirmation(state,"error.queueFailed");
      throw error;
    }
  };
  api.addEventListener("executed",event=>{
    const detail=event.detail||{},state=states.get(String(detail.node??detail.display_node??""));
    if(state){
      clearLegacyPreview(state.node);
      requestAnimationFrame(()=>{if(!state.disposed)clearLegacyPreview(state.node);});
    }
    if(!state?.confirming||!detail.prompt_id)return;
    rememberPromptEvent(state.outputsByPrompt,detail.prompt_id,detail.output||{});
  });
  for(const type of ["execution_success","execution_error","execution_interrupted"])api.addEventListener(type,event=>{
    const promptId=String(event.detail?.prompt_id??"");if(!promptId)return;
    for(const state of states.values()){
      if(!state.confirming)continue;
      if(state.pendingPromptId===promptId)finishConfirmation(state,promptId,type==="execution_success");
      else if(!state.pendingPromptId)rememberPromptEvent(state.terminalsByPrompt,promptId,type);
    }
  });
}

function setSceneFromExecution(state,message){
  if(state.confirming)return;
  const sceneId=message?.smartlabeler_scene_id?.[0]||message?.ui?.smartlabeler_scene_id?.[0]||null;
  const mode=message?.mapping_mode?.[0]||message?.ui?.mapping_mode?.[0];if(mode)state.mappingMode=mode;
  state.signature=graphSignature(state.node);
  state.refs.empty.hidden=false;
  state.committed=readPose(state.node);state.draft=copyPose(state.committed);syncDraftControls(state);
  setConfirming(state,false);
  fetchScene(state,sceneId).catch(error=>{
    if(error.name==="AbortError")return;
    console.warn("SmartLabeler placement scene unavailable",error);
    const key=error.message==="no_scene"?"error.noScene":error.message==="scene_expired"?"error.sceneExpired":"error.sceneRead";
    updateStatus(state,key);
  });
}

function dispose(state){
  resetWheelGesture(state);state.dragging=false;state.lastPointerArea=null;
  state.disposed=true;state.token++;state.sceneAbort?.abort();state.previewAbort?.abort();clearTimeout(state.previewTimer);cancelAnimationFrame(state.raf);
  state.resizeObserver?.disconnect();state.visibilityObserver?.disconnect();state.live?.dispose();
  state.outputsByPrompt.clear();state.terminalsByPrompt.clear();
  if(state.previewUrl)URL.revokeObjectURL(state.previewUrl);state.root?.remove();
  for(const [id,current] of states)if(current===state)states.delete(id);
  if(state.node.__smartLabelerState===state)delete state.node.__smartLabelerState;
}
function stateForNode(node){
  const state=node.__smartLabelerState||states.get(queryId(node));
  if(!state)return null;
  for(const [id,current] of states)if(current===state&&id!==queryId(node))states.delete(id);
  states.set(queryId(node),state);
  return state;
}
function bindNode(node){
  if(node.comfyClass!=="SmartLabelerApply"||node.__smartLabelerBound)return;
  node.__smartLabelerBound=true;
  const state={node,signature:graphSignature(node),sceneId:null,details:null,live:null,previewUrl:null,previewTimer:0,previewSeq:0,raf:0,token:0,disposed:false,visible:true,mappingMode:"circumferential-grid-v1",draft:readPose(node),committed:readPose(node),displayedPose:null,visualReviewPending:false,wheelOwner:null,wheelLastAt:0,wheelAnchor:null,wheelTimer:0,dragging:false,lastPointerArea:null,outputsByPrompt:new Map(),terminalsByPrompt:new Map()};
  node.__smartLabelerState=state;states.set(queryId(node),state);addDOMWidget(node,state);state.root=state.refs.root;
  const oldExecuted=node.onExecuted;node.onExecuted=function(message){
    const visibleMessage=withoutLegacyImages(message);
    oldExecuted?.call(this,visibleMessage);
    clearLegacyPreview(this);setSceneFromExecution(state,message);
    requestAnimationFrame(()=>{if(!state.disposed)clearLegacyPreview(this);});
  };
  const oldError=node.onExecutionError;node.onExecutionError=function(...args){oldError?.apply(this,args);if(state.confirming)failConfirmation(state,"error.unexpected");};
  const oldRemoved=node.onRemoved;node.onRemoved=function(...args){oldRemoved?.apply(this,args);dispose(state);};
  const oldSerialize=node.onSerialize;node.onSerialize=function(info){oldSerialize?.call(this,info);if(info){info.properties=info.properties||{};info.properties.smartlabeler_inline_saved_size=[...this.size];}};
  const oldConnections=node.onConnectionsChange;node.onConnectionsChange=function(...args){oldConnections?.apply(this,args);state.lastSignatureCheck=0;queueMicrotask(()=>inputChanged(state));};
  const oldDraw=node.onDrawForeground;node.onDrawForeground=function(...args){oldDraw?.apply(this,args);inputChanged(state);};
  clearLegacyPreview(node);
  state.refs.empty.hidden=false;updateStatus(state,"error.noScene");
}

function withoutLegacyImages(message){
  if(!message||typeof message!=="object")return message;
  let result=message;
  if("images" in message){result={...result};delete result.images;}
  if(result.ui&&typeof result.ui==="object"&&"images" in result.ui){
    result={...result,ui:{...result.ui}};delete result.ui.images;
  }
  return result;
}

function clearLegacyPreview(node){
  node.imgs=[];
  const widgets=node.widgets||[];
  for(let index=widgets.length-1;index>=0;index--){
    const item=widgets[index];
    if(item.name!=="$$canvas-image-preview"&&item.options?.type!=="IMAGE_PREVIEW")continue;
    item.onRemove?.();widgets.splice(index,1);
  }
  node.setDirtyCanvas?.(true,true);
}

function restoreSavedNodeSize(node,state){
  if(!state||state.disposed||state.savedSizeRestoreScheduled||node.properties?.smartlabeler_inline_layout_revision!==LAYOUT_REVISION)return;
  const saved=node.properties?.smartlabeler_inline_saved_size;
  if(!reasonableNodeSize(saved))return;
  state.savedSizeRestoreScheduled=true;
  setTimeout(()=>requestAnimationFrame(()=>{
    state.savedSizeRestoreScheduled=false;
    if(state.disposed)return;
    const current=node.size||[];
    if(Math.abs(current[0]-saved[0])>1||Math.abs(current[1]-saved[1])>1){node.setSize?.([Number(saved[0]),Number(saved[1])]);node.setDirtyCanvas?.(true,true);}
  }),180);
}

function configureNodes(){
  const generation = ++configurationGeneration;
  const nodes = app.graph?._nodes || app.graph?.nodes || [];
  const snapshot = readSnapshot();
  const pending = [];
  let appliedSnapshot = false;
  for (const node of nodes) {
    bindNode(node);
    const state = stateForNode(node);
    if (!state) continue;
    const signature = graphSignature(node), committed = readPose(node);
    const saved = matchingLocalePlacement(snapshot?.nodes?.[queryId(node)],signature,committed);
    const retained = state.sceneId && state.signature === signature && samePose(state.committed,committed);
    if (!retained && state.sceneId && state.signature !== signature) invalidateScene(state);
    state.signature = signature;
    if (saved) {
      appliedSnapshot = true;
      state.committed = copyPose(saved.committed);state.draft = copyPose(saved.draft);
    } else if (!retained) {
      state.committed = copyPose(committed);state.draft = copyPose(committed);
    }
    // nodeCreated runs before LiteGraph restores widgets_values. Synchronize here,
    // before awaiting scene requests or painting a frame in the new language.
    syncDraftControls(state);
    scheduleLayoutMigration(node,state);restoreSavedNodeSize(node,state);
    if (retained && !saved) { scheduleDraw(state);continue; }
    const sceneId = saved?.sceneId || rememberedScene(state);
    if (!sceneId) { updateStatus(state,"error.noScene");continue; }
    pending.push(fetchScene(state,sceneId).catch(error => {
      if (error.name === "AbortError" || state.disposed || generation !== configurationGeneration) return;
      console.warn("SmartLabeler scene restore failed",{nodeId:queryId(node),reason:error.message});
      updateStatus(state,error.message === "scene_expired" ? "error.sceneExpired" : "error.sceneRead");
      throw error;
    }));
  }
  Promise.allSettled(pending).then(results => {
    if (appliedSnapshot && generation === configurationGeneration && results.every(result => result.status === "fulfilled")) {
      try { sessionStorage.removeItem(SNAPSHOT_KEY); } catch {}
    }
  });
}

app.registerExtension({
  name:"SmartLabeler.InlinePlacement",
  async setup(){
    translationsReady=loadTranslations();await translationsReady;
    bindExecutionHooks();
    if(!localeBound){app.ui?.settings?.addEventListener?.("Comfy.Locale.change",()=>{applyLocale();makeSnapshot();});localeBound=true;}
    configureNodes();
  },
  nodeCreated(node){bindNode(node);scheduleLayoutMigration(node,stateForNode(node));},
  afterConfigureGraph(){configureNodes();},
});

document.addEventListener("visibilitychange",()=>{if(!document.hidden)for(const state of states.values())scheduleDraw(state);});
api.addEventListener("execution_error",event=>{
  const detail=event.detail||{},state=states.get(String(detail.node_id??""));
  if(state?.confirming&&state.pendingPromptId===String(detail.prompt_id??""))failConfirmation(state,"error.unexpected");
});
