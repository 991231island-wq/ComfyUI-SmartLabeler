const usesContinuousMapping = mode => mode === "continuous-scale-v1" || mode === "continuous-grid-v1";
const usesCircumferentialMapping = mode => mode === "circumferential-grid-v1";
const usesSurfaceMapping = mode => usesContinuousMapping(mode) || usesCircumferentialMapping(mode);

class SurfaceLive {
  constructor(canvas, mesh) {
    this.canvas = canvas;
    this.mesh = mesh;
    this.width = mesh.image_size.width;
    this.height = mesh.image_size.height;
    this.vertices = new Float32Array(mesh.vertices.flat());
    this.continuousUvs = new Float32Array((mesh.continuous_uvs || []).flat());
    this.circumferentialUvs = new Float32Array((mesh.circumferential_uvs || []).flat());
    this.triangleCount = this.vertices.length / 12;
    this.bins = new Map();
    this.binSize = 24;
    this.gl = null;
    this.ready = false;
    this.disposed = false;
    this.aspect = 1;
    this.viewportSize = [0, 0];
    this.lastCenter = [0.5, 0.5];
    this.lastMargin = 0;
    this.lastSize = 1;
    this.mappingMode = "global-mean-v1";
    this.alphaData = null;
    this.alphaWidth = 0;
    this.alphaHeight = 0;
    this.alphaBounds = null;
    this.alphaReadable = false;
    this.buildBins();
  }

  buildBins() {
    const a = this.vertices;
    for (let i = 0; i < this.triangleCount; i++) {
      const j = i * 12;
      const xs = [a[j], a[j + 4], a[j + 8]];
      const ys = [a[j + 1], a[j + 5], a[j + 9]];
      const x0 = Math.floor(Math.min(...xs) / this.binSize);
      const x1 = Math.floor(Math.max(...xs) / this.binSize);
      const y0 = Math.floor(Math.min(...ys) / this.binSize);
      const y1 = Math.floor(Math.max(...ys) / this.binSize);
      for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
        const key = `${x},${y}`;
        if (!this.bins.has(key)) this.bins.set(key, []);
        this.bins.get(key).push(i);
      }
    }
  }

  hitAt(x, y, mappingMode = this.mappingMode) {
    const a = this.vertices;
    const ids = this.bins.get(`${Math.floor(x / this.binSize)},${Math.floor(y / this.binSize)}`) || [];
    for (const i of ids) {
      const j = i * 12;
      const x0 = a[j], y0 = a[j + 1], x1 = a[j + 4], y1 = a[j + 5], x2 = a[j + 8], y2 = a[j + 9];
      const den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
      if (Math.abs(den) < 1e-7) continue;
      const w0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den;
      const w1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den;
      const w2 = 1 - w0 - w1;
      if (Math.min(w0, w1, w2) < -0.001) continue;
      const dw0x = (y1 - y2) / den, dw0y = (x2 - x1) / den;
      const dw1x = (y2 - y0) / den, dw1y = (x0 - x2) / den;
      const dw2x = -dw0x - dw1x, dw2y = -dw0y - dw1y;
      const continuous = usesContinuousMapping(mappingMode) && this.continuousUvs.length === this.triangleCount * 6;
      const circumferential = usesCircumferentialMapping(mappingMode) && this.circumferentialUvs.length === this.triangleCount * 6;
      const mappedUvs = continuous ? this.continuousUvs : circumferential ? this.circumferentialUvs : null;
      const uv = mappedUvs ? [0, 1, 2].map(vertex => [mappedUvs[i * 6 + vertex * 2], mappedUvs[i * 6 + vertex * 2 + 1]]) : [[a[j + 2], a[j + 3]], [a[j + 6], a[j + 7]], [a[j + 10], a[j + 11]]];
      const du0 = uv[1][0] - uv[0][0], du1 = uv[2][0] - uv[0][0];
      const dv0 = uv[1][1] - uv[0][1], dv1 = uv[2][1] - uv[0][1];
      return {
        uv: [w0 * uv[0][0] + w1 * uv[1][0] + w2 * uv[2][0], w0 * uv[0][1] + w1 * uv[1][1] + w2 * uv[2][1]],
        jacobian: [du0 * dw0x + du1 * dw1x, du0 * dw0y + du1 * dw1y, dv0 * dw0x + dv1 * dw1x, dv0 * dw0y + dv1 * dw1y],
      };
    }
    return null;
  }

  uvAt(x, y, mappingMode = this.mappingMode) { return this.hitAt(x, y, mappingMode)?.uv || null; }

  labelHitAt(x, y, center, margin, size, mappingMode = this.mappingMode) {
    const hit = this.hitAt(x, y, mappingMode);
    if (!hit) return null;
    const clip = this.clipBounds(margin, "visual-wrap", mappingMode);
    if (hit.uv[0] < clip[0] || hit.uv[0] > clip[2] || hit.uv[1] < clip[1] || hit.uv[1] > clip[3]) return null;
    const point = this.texturePoint(hit.uv, center, margin, size, mappingMode);
    if (!point || point[0] < 0 || point[0] > 1 || point[1] < 0 || point[1] > 1) return null;
    if (this.alphaReadable && !this.alphaBounds) return null;
    const bounds = this.alphaBounds || [0, 0, 1, 1];
    if (point[0] < bounds[0] || point[0] > bounds[2] || point[1] < bounds[1] || point[1] > bounds[3]) return null;
    return hit.uv;
  }

  axisValue(knots, value) {
    const n = knots.length - 1, x = Math.max(0, Math.min(n, value * n)), i = Math.min(n - 1, Math.floor(x));
    return knots[i] + (knots[i + 1] - knots[i]) * (x - i);
  }

  clipBounds(margin, placementMode, mappingMode = this.mappingMode) {
    if (placementMode !== "visual-wrap") return [0, 0, 1, 1];
    const meshBoundary = this.mesh.bottom_boundary_policy === "mesh-boundary-v1";
    const wrapBottom = meshBoundary
      ? (usesSurfaceMapping(mappingMode) ? (this.mesh.continuous_wrap_bottom_v ?? this.mesh.v_knots?.at(-1) ?? 1) : 1)
      : usesSurfaceMapping(mappingMode)
        ? (Number.isFinite(this.mesh.continuous_wrap_bottom_v) ? this.mesh.continuous_wrap_bottom_v : (this.mesh.v_knots?.length ? this.axisValue(this.mesh.v_knots, this.mesh.wrap_bottom_v) : this.mesh.wrap_bottom_v))
        : this.mesh.wrap_bottom_v;
    const bottom = this.mesh.bottom_wrap_enabled ? Math.min(1 - margin, wrapBottom) : 1 - margin;
    return [margin, margin, 1 - margin, bottom];
  }

  box(center, margin, size) {
    const [width, height] = this.mesh.chart_extent_px;
    const usable = Math.max(0.2, Math.min(1, 1 - 2 * margin));
    let fw = Math.min(usable, usable * this.aspect * height / width);
    let fh = fw * width / (this.aspect * height);
    if (fh > usable) {
      fh = usable;
      fw = fh * this.aspect * height / width;
    }
    fw *= size;
    fh *= size;
    return [center[0] - fw / 2, center[1] - fh / 2, center[0] + fw / 2, center[1] + fh / 2];
  }

  transform(center, margin, size, mappingMode = "global-mean-v1") {
    if (mappingMode === "global-mean-v1") {
      const [u0, v0, u1, v1] = this.box(center, margin, size), fw = u1 - u0, fh = v1 - v0;
      return {uvToLabel: [[1 / fw, 0], [0, 1 / fh]], labelToUv: [[fw, 0], [0, fh]], quad: [[u0, v0], [u1, v0], [u1, v1], [u0, v1]]};
    }
    const continuous = usesContinuousMapping(mappingMode);
    const circumferential = usesCircumferentialMapping(mappingMode);
    const metric = circumferential ? this.mesh.circumferential_metric : continuous ? this.mesh.continuous_metric : this.mesh.central_metric;
    const j = metric?.jacobian;
    const basis = metric?.screen_basis;
    if (!Array.isArray(j) || j.length !== 2 || !j.every(row => Array.isArray(row) && row.length === 2)) return null;
    if (!circumferential && !Array.isArray(basis) && mappingMode !== "continuous-grid-v1") return null;
    if (Array.isArray(basis) && (basis.length !== 2 || !basis.every(row => Array.isArray(row) && row.length === 2))) return null;
    const det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
    if (!Number.isFinite(det) || Math.abs(det) < 1e-6) return null;
    const [chartWidth, chartHeight] = continuous || circumferential ? this.mesh.continuous_chart_extent_px : this.mesh.chart_extent_px;
    const usable = Math.max(0.2, Math.min(1, 1 - 2 * margin));
    let fw = Math.min(usable, usable * this.aspect * chartHeight / chartWidth);
    let fh = fw * chartWidth / (this.aspect * chartHeight);
    if (fh > usable) { fh = usable; fw = fh * this.aspect * chartHeight / chartWidth; }
    const sizeMetric = circumferential ? this.mesh.continuous_metric?.jacobian : j;
    if (!Array.isArray(sizeMetric) || sizeMetric.length !== 2) return null;
    const sizeDet = sizeMetric[0][0] * sizeMetric[1][1] - sizeMetric[0][1] * sizeMetric[1][0];
    const baseWidth = Math.sqrt(Math.abs(sizeDet) * fw * fh * this.aspect);
    const dx = baseWidth * size, dy = baseWidth * size / this.aspect;
    if (!(dx > 0 && dy > 0)) return null;
    const inv = [[j[1][1] / det, -j[0][1] / det], [-j[1][0] / det, j[0][0] / det]];
    if (mappingMode === "continuous-grid-v1" || circumferential) {
      const horizontalScale = Math.hypot(j[0][0], j[1][0]);
      const verticalScale = Math.hypot(j[0][1], j[1][1]);
      if (!(horizontalScale > 1e-6 && verticalScale > 1e-6)) return null;
      const labelToUv = [[dx / horizontalScale, 0], [0, dy / verticalScale]];
      const uvToLabel = [[horizontalScale / dx, 0], [0, verticalScale / dy]];
      const local = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
      const quad = local.map(([x, y]) => [center[0] + labelToUv[0][0] * x, center[1] + labelToUv[1][1] * y]);
      return {uvToLabel, labelToUv, quad};
    }
    const horizontal = [basis[0][0], basis[1][0]], vertical = [basis[0][1], basis[1][1]];
    const uvToLabel = [
      [(horizontal[0] * j[0][0] + horizontal[1] * j[1][0]) / dx, (horizontal[0] * j[0][1] + horizontal[1] * j[1][1]) / dx],
      [(vertical[0] * j[0][0] + vertical[1] * j[1][0]) / dy, (vertical[0] * j[0][1] + vertical[1] * j[1][1]) / dy],
    ];
    const labelToUv = [
      [inv[0][0] * horizontal[0] * dx + inv[0][1] * horizontal[1] * dx, inv[0][0] * vertical[0] * dy + inv[0][1] * vertical[1] * dy],
      [inv[1][0] * horizontal[0] * dx + inv[1][1] * horizontal[1] * dx, inv[1][0] * vertical[0] * dy + inv[1][1] * vertical[1] * dy],
    ];
    const local = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
    const quad = local.map(([x, y]) => [center[0] + labelToUv[0][0] * x + labelToUv[0][1] * y, center[1] + labelToUv[1][0] * x + labelToUv[1][1] * y]);
    return {uvToLabel, labelToUv, quad};
  }

  static clipAxis(poly, axis, value, greater) {
    if (!poly.length) return [];
    const out = [];
    let prev = poly[poly.length - 1], inside = greater ? prev[axis] >= value : prev[axis] <= value;
    for (const cur of poly) {
      const now = greater ? cur[axis] >= value : cur[axis] <= value;
      if (now !== inside) {
        const den = cur[axis] - prev[axis], t = Math.abs(den) < 1e-12 ? 0 : (value - prev[axis]) / den;
        out.push(prev.map((x, i) => x + t * (cur[i] - x)));
      }
      if (now) out.push(cur);
      prev = cur;
      inside = now;
    }
    return out;
  }

  static clipRect(poly, rect) {
    for (const [axis, value, greater] of [[0, rect[0], true], [0, rect[2], false], [1, rect[1], true], [1, rect[3], false]]) poly = SurfaceLive.clipAxis(poly, axis, value, greater);
    return poly;
  }

  static area(poly) {
    if (poly.length < 3) return 0;
    let sum = 0;
    for (let i = 0; i < poly.length; i++) { const a = poly[i], b = poly[(i + 1) % poly.length]; sum += a[0] * b[1] - a[1] * b[0]; }
    return Math.abs(sum) * 0.5;
  }

  texturePoint(uv, center, margin, size, mappingMode) {
    const transform = this.transform(center, margin, size, mappingMode);
    if (!transform) return null;
    const du = uv[0] - center[0], dv = uv[1] - center[1], m = transform.uvToLabel;
    return [m[0][0] * du + m[0][1] * dv + 0.5, m[1][0] * du + m[1][1] * dv + 0.5];
  }

  containsLabel(uv, center, margin, size, mappingMode) {
    const p = this.texturePoint(uv, center, margin, size, mappingMode);
    return !!p && p[0] >= -1e-6 && p[0] <= 1 + 1e-6 && p[1] >= -1e-6 && p[1] <= 1 + 1e-6;
  }

  cellsUnderPolygon(poly, mappingMode = this.mappingMode) {
    const {rows, cols} = this.mesh, mask = this.mesh.placement_mask;
    if (poly.length < 3) return null;
    const u = usesCircumferentialMapping(mappingMode) ? this.mesh.circumferential_u_knots : usesContinuousMapping(mappingMode) ? this.mesh.u_knots : null;
    const v = usesSurfaceMapping(mappingMode) ? this.mesh.v_knots : null;
    const c0 = Math.max(0, u ? this.axisIndex(u, Math.min(...poly.map(p => p[0])), false) : Math.floor(Math.min(...poly.map(p => p[0])) * cols));
    const c1 = Math.min(cols - 1, u ? this.axisIndex(u, Math.max(...poly.map(p => p[0])), true) : Math.ceil(Math.max(...poly.map(p => p[0])) * cols) - 1);
    const r0 = Math.max(0, v ? this.axisIndex(v, Math.min(...poly.map(p => p[1])), false) : Math.floor(Math.min(...poly.map(p => p[1])) * rows));
    const r1 = Math.min(rows - 1, v ? this.axisIndex(v, Math.max(...poly.map(p => p[1])), true) : Math.ceil(Math.max(...poly.map(p => p[1])) * rows) - 1);
    const covered = [];
    for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) {
      const overlap = SurfaceLive.clipRect(poly, [u ? u[c] : c / cols, v ? v[r] : r / rows, u ? u[c + 1] : (c + 1) / cols, v ? v[r + 1] : (r + 1) / rows]);
      if (SurfaceLive.area(overlap) > 1e-10) {
        if (!mask[r]?.[c]) return null;
        covered.push([r, c]);
      }
    }
    return covered.length ? covered : null;
  }

  axisIndex(axis, value, upper) {
    const last = axis.length - 2;
    let index = 0;
    while (index < last && (upper ? axis[index + 1] < value - 1e-10 : axis[index + 1] <= value + 1e-10)) index++;
    return index;
  }

  convertCenter(center, fromMode, toMode) {
    if (fromMode === toMode || !this.mesh.u_knots || !this.mesh.v_knots) return [...center];
    const axisFor = (axisIndex, mode) => axisIndex === 0
      ? (usesCircumferentialMapping(mode) ? this.mesh.circumferential_u_knots : usesContinuousMapping(mode) ? this.mesh.u_knots : null)
      : (usesSurfaceMapping(mode) ? this.mesh.v_knots : null);
    return center.map((value, axisIndex) => {
      const count = axisIndex === 0 ? this.mesh.cols : this.mesh.rows;
      const fromAxis = axisFor(axisIndex, fromMode), toAxis = axisFor(axisIndex, toMode);
      let position = Math.max(0, Math.min(count, value * count));
      if (fromAxis) {
        let i = 0;
        while (i < count - 1 && fromAxis[i + 1] < value) i++;
        const t = Math.max(0, Math.min(1, (value - fromAxis[i]) / (fromAxis[i + 1] - fromAxis[i])));
        position = i + t;
      }
      if (!toAxis) return position / count;
      const i = Math.min(count - 1, Math.floor(position)), t = position - i;
      return toAxis[i] + (toAxis[i + 1] - toAxis[i]) * t;
    });
  }

  evaluate(center, margin, size, placementMode = "contained", mappingMode = "global-mean-v1") {
    if (mappingMode === "visual-metric-v1" || usesSurfaceMapping(mappingMode)) {
      const transform = this.transform(center, margin, size, mappingMode);
      if (!transform) return {ok: false, reason: "central_metric_unavailable"};
      const quad = transform.quad, xs = quad.map(p => p[0]), ys = quad.map(p => p[1]);
      let visible = quad, bounds;
      if (placementMode === "contained") {
        bounds = [margin, margin, 1 - margin, 1 - margin];
        if (Math.min(...xs) < bounds[0] - 1e-8 || Math.max(...xs) > bounds[2] + 1e-8 || Math.min(...ys) < bounds[1] - 1e-8 || Math.max(...ys) > bounds[3] + 1e-8) return {ok: false, reason: "no_valid_label_placement"};
      } else if (placementMode === "visual-wrap") {
        if (!this.mesh.bottom_wrap_enabled && Math.max(...ys) > 1 - margin + 1e-8) return {ok: false, reason: "bottom_wrap_unavailable"};
        bounds = this.clipBounds(margin, placementMode, mappingMode);
        visible = SurfaceLive.clipRect(quad, bounds);
      } else return {ok: false, reason: "invalid_placement_mode"};
      const visibleFraction = SurfaceLive.area(visible) / Math.max(SurfaceLive.area(quad), 1e-12);
      if (visibleFraction < 0.30) return {ok: false, reason: "label_visibility_below_minimum", visible_fraction: visibleFraction};
      const covered = this.cellsUnderPolygon(visible, mappingMode);
      if (!covered) return {ok: false, reason: "no_valid_label_placement", visible_fraction: visibleFraction};
      return {ok: true, covered_cells: covered.length, visible_fraction: visibleFraction};
    }
    const [u0, v0, u1, v1] = this.box(center, margin, size);
    const {rows, cols, placement_mask: mask} = this.mesh;
    let visibleBox = [u0, v0, u1, v1], visibleFraction = 1;
    if (placementMode === "contained") {
      if (u0 < margin - 1e-8 || u1 > 1 - margin + 1e-8 || v0 < margin - 1e-8 || v1 > 1 - margin + 1e-8) return {ok: false, reason: "no_valid_label_placement"};
    } else if (placementMode === "visual-wrap") {
      if (!this.mesh.bottom_wrap_enabled && v1 > 1 - margin + 1e-8) return {ok: false, reason: "bottom_wrap_unavailable"};
      const clip = this.clipBounds(margin, placementMode, mappingMode);
      visibleBox = [Math.max(u0, clip[0]), Math.max(v0, clip[1]), Math.min(u1, clip[2]), Math.min(v1, clip[3])];
      visibleFraction = Math.max(0, visibleBox[2] - visibleBox[0]) * Math.max(0, visibleBox[3] - visibleBox[1]) / Math.max((u1 - u0) * (v1 - v0), 1e-12);
      if (visibleFraction < 0.30) return {ok: false, reason: "label_visibility_below_minimum", visible_fraction: visibleFraction};
    } else return {ok: false, reason: "invalid_placement_mode"};
    const clipU0 = placementMode === "visual-wrap" ? margin : 0;
    const clipU1 = placementMode === "visual-wrap" ? 1 - margin : 1;
    if (visibleBox[0] < clipU0 - 1e-8 || visibleBox[2] > clipU1 + 1e-8) {
      return {ok: false, reason: "no_valid_label_placement"};
    }
    const c0 = Math.max(0, Math.floor(visibleBox[0] * cols + 1e-8)), c1 = Math.min(cols - 1, Math.ceil(visibleBox[2] * cols - 1e-8) - 1);
    const r0 = Math.max(0, Math.floor(visibleBox[1] * rows + 1e-8)), r1 = Math.min(rows - 1, Math.ceil(visibleBox[3] * rows - 1e-8) - 1);
    if (c1 < c0 || r1 < r0) return {ok: false, reason: "label_visibility_below_minimum"};
    for (let r = r0; r <= r1; r++) for (let c = c0; c <= c1; c++) {
      if (!mask[r][c]) return {ok: false, reason: "no_valid_label_placement"};
    }
    return {ok: true, covered_cells: (r1 - r0 + 1) * (c1 - c0 + 1), visible_fraction: visibleFraction};
  }

  fits(center, margin, size, placementMode = "contained") {
    return this.evaluate(center, margin, size, placementMode).ok;
  }

  projectedBounds(center, margin, size, placementMode = "contained", mappingMode = "global-mean-v1") {
    const transform = this.transform(center, margin, size, mappingMode);
    if (!transform) return null;
    const a = this.vertices;
    const clipBounds = this.clipBounds(margin, placementMode, mappingMode);
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    const clip = (poly, axis, value, greater) => {
      const out = [];
      let prev = poly[poly.length - 1], inside = greater ? prev[axis] >= value : prev[axis] <= value;
      for (const cur of poly) {
        const now = greater ? cur[axis] >= value : cur[axis] <= value;
        if (now !== inside) {
          const t = (value - prev[axis]) / (cur[axis] - prev[axis]);
          out.push(prev.map((x, i) => x + t * (cur[i] - x)));
        }
        if (now) out.push(cur);
        prev = cur;
        inside = now;
      }
      return out;
    };
    for (let j = 0; j < a.length; j += 12) {
      const triangle = j / 12, useContinuous = usesContinuousMapping(mappingMode) && this.continuousUvs.length === this.triangleCount * 6;
      const useCircumferential = usesCircumferentialMapping(mappingMode) && this.circumferentialUvs.length === this.triangleCount * 6;
      let poly = [0, 1, 2].map(vertex => {
        const offset = j + vertex * 4, uvOffset = triangle * 6 + vertex * 2;
        const mapped = useContinuous ? this.continuousUvs : useCircumferential ? this.circumferentialUvs : null;
        const u = mapped ? mapped[uvOffset] : a[offset + 2];
        const v = mapped ? mapped[uvOffset + 1] : a[offset + 3];
        return [a[offset], a[offset + 1], u, v];
      }).map(v => {
        const m = transform.uvToLabel, du = v[2] - center[0], dv = v[3] - center[1];
        return [...v, m[0][0] * du + m[0][1] * dv + 0.5, m[1][0] * du + m[1][1] * dv + 0.5];
      });
      if (Math.max(...poly.map(v => v[4])) < 0 || Math.min(...poly.map(v => v[4])) > 1 || Math.max(...poly.map(v => v[5])) < 0 || Math.min(...poly.map(v => v[5])) > 1) continue;
      for (const [axis, value, greater] of [[4, 0, true], [4, 1, false], [5, 0, true], [5, 1, false], ...(placementMode === "visual-wrap" ? [[2, clipBounds[0], true], [2, clipBounds[2], false], [3, clipBounds[1], true], [3, clipBounds[3], false]] : [])]) {
        if (!poly.length) break;
        poly = clip(poly, axis, value, greater);
      }
      for (const p of poly) {
        minX = Math.min(minX, p[0]); minY = Math.min(minY, p[1]);
        maxX = Math.max(maxX, p[0]); maxY = Math.max(maxY, p[1]);
      }
    }
    return Number.isFinite(minX) ? [Math.floor(minX), Math.floor(minY), Math.ceil(maxX), Math.ceil(maxY)] : null;
  }

  async initTexture(url, {isCurrent = () => true} = {}) {
    if (this.disposed || !isCurrent()) return false;
    const image = new Image();
    image.src = url;
    await image.decode();
    // Decoding may finish after another image has taken ownership of this canvas.
    if (this.disposed || !isCurrent()) return false;
    this.aspect = image.naturalWidth / image.naturalHeight;
    this.textureSize = [image.naturalWidth, image.naturalHeight];
    try {
      const alphaCanvas = document.createElement("canvas");
      alphaCanvas.width = image.naturalWidth;
      alphaCanvas.height = image.naturalHeight;
      const alphaContext = alphaCanvas.getContext("2d", {willReadFrequently: true});
      alphaContext.drawImage(image, 0, 0);
      this.alphaData = alphaContext.getImageData(0, 0, alphaCanvas.width, alphaCanvas.height).data;
      this.alphaWidth = alphaCanvas.width;
      this.alphaHeight = alphaCanvas.height;
      this.alphaReadable = true;
      let minX = alphaCanvas.width, minY = alphaCanvas.height, maxX = -1, maxY = -1;
      for (let y = 0; y < alphaCanvas.height; y++) for (let x = 0; x < alphaCanvas.width; x++) {
        if (this.alphaData[(y * alphaCanvas.width + x) * 4 + 3] < 8) continue;
        minX = Math.min(minX, x); minY = Math.min(minY, y);
        maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
      }
      this.alphaBounds = maxX < minX ? null : [
        minX / alphaCanvas.width, minY / alphaCanvas.height,
        (maxX + 1) / alphaCanvas.width, (maxY + 1) / alphaCanvas.height,
      ];
    } catch (error) {
      this.alphaData = null;
      this.alphaWidth = 0;
      this.alphaHeight = 0;
      this.alphaBounds = null;
      this.alphaReadable = false;
      console.warn("SmartLabeler could not read label alpha; drag hit area uses the full texture", error);
    }
    const gl = this.canvas.getContext("webgl2", {alpha: true, premultipliedAlpha: false, antialias: false});
    if (!gl) return false;
    this.gl = gl;
    this.buffers = [];
    this.shaders = [];
    this.vao = gl.createVertexArray();
    gl.bindVertexArray(this.vao);
    const shader = (type, source) => {
      const result = gl.createShader(type);
      this.shaders.push(result);
      gl.shaderSource(result, source);
      gl.compileShader(result);
      if (!gl.getShaderParameter(result, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(result));
      return result;
    };
    const vs = shader(gl.VERTEX_SHADER, `#version 300 es
      precision highp float;
      in vec2 a_xy;
      in vec2 a_uv;
      in vec2 a_cuv;
      in vec2 a_puv;
      out vec2 v_uv;
      out vec2 v_cuv;
      out vec2 v_puv;
      uniform vec2 u_image;
      uniform vec2 u_viewport;
      uniform vec4 u_stage;
      void main() {
        vec2 screen = u_stage.xy + (a_xy / u_image) * u_stage.zw;
        gl_Position = vec4(screen.x / u_viewport.x * 2.0 - 1.0, 1.0 - screen.y / u_viewport.y * 2.0, 0.0, 1.0);
        v_uv = a_uv;
        v_cuv = a_cuv;
        v_puv = a_puv;
      }`);
    const frag = shader(gl.FRAGMENT_SHADER, `#version 300 es
      precision highp float;
      in vec2 v_uv;
      in vec2 v_cuv;
      in vec2 v_puv;
      uniform mat2 u_uv_to_label;
      uniform vec2 u_center;
      uniform vec4 u_clip;
      uniform int u_mapping_mode;
      uniform sampler2D u_label;
      out vec4 color;
      void main() {
        vec2 uv = u_mapping_mode == 1 ? v_cuv : (u_mapping_mode == 2 ? v_puv : v_uv);
        vec2 p = u_uv_to_label * (uv - u_center) + vec2(0.5);
        float edge = min(min(p.x, p.y), min(1.0 - p.x, 1.0 - p.y));
        float width = max(fwidth(edge), 0.000001);
        float coverage = smoothstep(0.0, width, edge);
        float clip_edge = min(min(uv.x - u_clip.x, u_clip.z - uv.x), min(uv.y - u_clip.y, u_clip.w - uv.y));
        float clip_width = max(fwidth(clip_edge), 0.000001);
        coverage *= smoothstep(0.0, clip_width, clip_edge);
        if (coverage <= 0.0) discard;
        vec4 sample_color = texture(u_label, p);
        color = vec4(sample_color.rgb, sample_color.a * coverage * 0.92);
      }`);
    const program = gl.createProgram();
    this.program = program;
    gl.attachShader(program, vs);
    gl.attachShader(program, frag);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const buffer = gl.createBuffer();
    this.buffers.push(buffer);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.vertices, gl.STATIC_DRAW);
    for (const [name, offset] of [["a_xy", 0], ["a_uv", 8]]) {
      const loc = gl.getAttribLocation(program, name);
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 16, offset);
    }
    const continuousBuffer = gl.createBuffer();
    this.buffers.push(continuousBuffer);
    gl.bindBuffer(gl.ARRAY_BUFFER, continuousBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.continuousUvs.length ? this.continuousUvs : new Float32Array(this.triangleCount * 6), gl.STATIC_DRAW);
    const continuousLoc = gl.getAttribLocation(program, "a_cuv");
    gl.enableVertexAttribArray(continuousLoc);
    gl.vertexAttribPointer(continuousLoc, 2, gl.FLOAT, false, 0, 0);
    const circumferentialBuffer = gl.createBuffer();
    this.buffers.push(circumferentialBuffer);
    gl.bindBuffer(gl.ARRAY_BUFFER, circumferentialBuffer);
    gl.bufferData(gl.ARRAY_BUFFER, this.circumferentialUvs.length ? this.circumferentialUvs : new Float32Array(this.triangleCount * 6), gl.STATIC_DRAW);
    const circumferentialLoc = gl.getAttribLocation(program, "a_puv");
    gl.enableVertexAttribArray(circumferentialLoc);
    gl.vertexAttribPointer(circumferentialLoc, 2, gl.FLOAT, false, 0, 0);
    gl.uniform2f(gl.getUniformLocation(program, "u_image"), this.width, this.height);
    this.viewportLocation = gl.getUniformLocation(program, "u_viewport");
    this.stageLocation = gl.getUniformLocation(program, "u_stage");
    this.mappingLocation = gl.getUniformLocation(program, "u_uv_to_label");
    this.centerLocation = gl.getUniformLocation(program, "u_center");
    this.clipLocation = gl.getUniformLocation(program, "u_clip");
    this.mappingLocationMode = gl.getUniformLocation(program, "u_mapping_mode");
    const texture = gl.createTexture();
    this.texture = texture;
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(gl.getUniformLocation(program, "u_label"), 0);
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    this.gl = gl;
    this.ready = true;
    return true;
  }

  render(center, margin, size, stage, wrap, placementMode = "contained", mappingMode = "global-mean-v1") {
    if (!this.ready || this.disposed) return false;
    const gl = this.gl;
    gl.useProgram(this.program);
    gl.bindVertexArray(this.vao);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    const stageRect = stage.getBoundingClientRect();
    const wrapRect = wrap.getBoundingClientRect();
    const scaleX = wrap.clientWidth > 0 ? wrapRect.width / wrap.clientWidth : 1;
    const scaleY = wrap.clientHeight > 0 ? wrapRect.height / wrap.clientHeight : 1;
    const dpr = Math.max(1, window.devicePixelRatio || 1);
    const width = Math.max(1, Math.round(wrap.clientWidth * dpr * scaleX));
    const height = Math.max(1, Math.round(wrap.clientHeight * dpr * scaleY));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      gl.viewport(0, 0, width, height);
    }
    gl.uniform2f(this.viewportLocation, wrap.clientWidth, wrap.clientHeight);
    gl.uniform4f(
      this.stageLocation,
      (stageRect.left - wrapRect.left - wrap.clientLeft * scaleX) / scaleX,
      (stageRect.top - wrapRect.top - wrap.clientTop * scaleY) / scaleY,
      stageRect.width / scaleX,
      stageRect.height / scaleY,
    );
    const transform = this.transform(center, margin, size, mappingMode);
    if (!transform) return false;
    const m = transform.uvToLabel;
    gl.uniformMatrix2fv(this.mappingLocation, false, new Float32Array([m[0][0], m[1][0], m[0][1], m[1][1]]));
    gl.uniform2f(this.centerLocation, center[0], center[1]);
    const clip = this.clipBounds(margin, placementMode, mappingMode);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform4f(this.clipLocation, clip[0], clip[1], clip[2], clip[3]);
    gl.uniform1i(this.mappingLocationMode, usesContinuousMapping(mappingMode) ? 1 : usesCircumferentialMapping(mappingMode) ? 2 : 0);
    gl.drawArrays(gl.TRIANGLES, 0, this.vertices.length / 4);
    this.lastCenter = [...center];
    this.lastMargin = margin;
    this.lastSize = size;
    this.mappingMode = mappingMode;
    return true;
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.ready = false;
    const gl = this.gl;
    if (!gl) return;
    for (const buffer of this.buffers || []) gl.deleteBuffer(buffer);
    for (const shader of this.shaders || []) gl.deleteShader(shader);
    if (this.texture) gl.deleteTexture(this.texture);
    if (this.program) gl.deleteProgram(this.program);
    if (this.vao) gl.deleteVertexArray(this.vao);
  }
}

export { SurfaceLive };
