// Scene identity follows executable inputs, never preview/layout widgets.
export function executableWidgetValues(node) {
  const linked = new Set((node.inputs || []).filter(input => input.link != null).map(input => input.widget?.name));
  if (node.comfyClass === "SmartLabelerApply" || node.type === "SmartLabelerApply") return [];
  return (node.widgets || []).filter(item => item.serialize !== false && item.options?.serialize !== false
    && item.type !== "button" && item.name !== "$$canvas-image-preview"
    && item.options?.type !== "IMAGE_PREVIEW" && !linked.has(item.name))
    .map(item => [item.name, item.value]);
}

export function inputSignature(node, graph) {
  const raw = graph?.links;
  const links = (raw instanceof Map ? [...raw.values()] : Array.isArray(raw) ? raw : Object.values(raw || {}))
    .filter(Boolean).map(link => Array.isArray(link)
      ? {from:link[1],fromSlot:link[2],to:link[3],toSlot:link[4],type:link[5]}
      : {from:link.origin_id,fromSlot:link.origin_slot,to:link.target_id,toSlot:link.target_slot,type:link.type});
  const byId = new Map((graph?._nodes || graph?.nodes || []).map(item => [String(item.id), item]));
  const visit = (id, seen = new Set()) => {
    id = String(id);
    if (seen.has(id)) return {cycle:id};
    const item = byId.get(id);
    if (!item) return {missing:id};
    const next = new Set(seen).add(id);
    const incoming = links.filter(link => String(link.to) === id)
      .sort((a,b) => Number(a.toSlot)-Number(b.toSlot) || String(a.from).localeCompare(String(b.from)) || Number(a.fromSlot)-Number(b.fromSlot))
      .map(link => [String(link.from),link.fromSlot,link.toSlot,link.type,visit(link.from,next)]);
    return {id,type:item.comfyClass || item.type || "",mode:item.mode ?? 0,values:executableWidgetValues(item),incoming};
  };
  return JSON.stringify(visit(node.id));
}

export function copyPlacement(pose) { return {center:[...pose.center],size:pose.size,margin:pose.margin}; }
export function equalPlacement(a,b) {
  return !!a && !!b && a.center[0] === b.center[0] && a.center[1] === b.center[1] && a.size === b.size && a.margin === b.margin;
}

export function matchingLocalePlacement(saved, signature, committed) {
  return saved && saved.signature === signature && equalPlacement(saved.committed, committed)
    ? {committed:copyPlacement(committed),draft:copyPlacement(saved.draft),sceneId:saved.sceneId} : null;
}
