import { useEffect, useRef, useState } from "react";
import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Scatter,
  ScatterChart,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  ReferenceLine,
} from "recharts";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Box, Compass, Activity } from "lucide-react";
import DecisionSurface from "../DecisionSurface";
import SubTabs from "./SubTabs";

const CLS_COLORS = ["#2563EB", "#D97706", "#059669", "#DC2626", "#7C3AED"];

function heatColor(t) {
  const clamp = Math.max(0, Math.min(1, t));
  // Red (0) -> Amber (0.5) -> Blue (1)
  if (clamp < 0.5) {
    const u = clamp / 0.5;
    const r = Math.round(239 + (251 - 239) * u);
    const g = Math.round(68 + (191 - 68) * u);
    const b = Math.round(68 + (36 - 68) * u);
    return `rgb(${r},${g},${b})`;
  }
  const u = (clamp - 0.5) / 0.5;
  const r = Math.round(251 + (37 - 251) * u);
  const g = Math.round(191 + (99 - 191) * u);
  const b = Math.round(36 + (235 - 36) * u);
  return `rgb(${r},${g},${b})`;
}

function Heatmap2DCanvas({ surface, points }) {
  const canvasRef = useRef(null);
  const [hover, setHover] = useState(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !surface) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    const padL = 52;
    const padR = 16;
    const padT = 16;
    const padB = 42;
    const pw = w - padL - padR;
    const ph = h - padT - padB;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(0, 0, w, h);

    const xs = surface.x_values;
    const ys = surface.y_values;
    const zs = surface.z_values;
    const rows = ys.length;
    const cols = xs.length;
    const flat = zs.flat();
    const minZ = Math.min(...flat);
    const maxZ = Math.max(...flat);
    const cw = pw / cols;
    const ch = ph / rows;

    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        const val = zs[r][c];
        const norm = maxZ === minZ ? 0.5 : (val - minZ) / (maxZ - minZ);
        ctx.fillStyle = surface.class_grid
          ? CLS_COLORS[surface.class_grid[r][c] % CLS_COLORS.length] + "55"
          : heatColor(norm);
        ctx.fillRect(padL + c * cw, padT + (rows - 1 - r) * ch, cw + 0.8, ch + 0.8);
      }
    }

    ctx.strokeStyle = "#CBD5E1";
    ctx.strokeRect(padL, padT, pw, ph);

    const xMin = xs[0];
    const xMax = xs.at(-1);
    const yMin = ys[0];
    const yMax = ys.at(-1);
    const labelMap = new Map();
    points.forEach((pt) => {
      const xr = xMax === xMin ? 0.5 : (pt.x - xMin) / (xMax - xMin);
      const yr = yMax === yMin ? 0.5 : (pt.y - yMin) / (yMax - yMin);
      if (xr < 0 || xr > 1 || yr < 0 || yr > 1) return;
      if (!labelMap.has(pt.label)) labelMap.set(pt.label, CLS_COLORS[labelMap.size % CLS_COLORS.length]);
      ctx.beginPath();
      ctx.arc(padL + xr * pw, padT + (1 - yr) * ph, 4, 0, Math.PI * 2);
      ctx.fillStyle = labelMap.get(pt.label);
      ctx.fill();
      ctx.lineWidth = 1.2;
      ctx.strokeStyle = "#FFFFFF";
      ctx.stroke();
    });

    ctx.fillStyle = "#172033";
    ctx.font = "600 12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(`X-Axis: ${surface.x_feature}`, padL + pw / 2, h - 10);

    ctx.save();
    ctx.translate(15, padT + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(`Y-Axis: ${surface.y_feature}`, 0, 0);
    ctx.restore();

    ctx.fillStyle = "#64748B";
    ctx.font = "500 10px JetBrains Mono, monospace";
    ctx.textAlign = "left";
    ctx.fillText(xMin.toFixed(2), padL, h - 26);
    ctx.textAlign = "right";
    ctx.fillText(xMax.toFixed(2), padL + pw, h - 26);
    ctx.textAlign = "right";
    ctx.fillText(yMax.toFixed(2), padL - 6, padT + 10);
    ctx.fillText(yMin.toFixed(2), padL - 6, padT + ph);
  }, [surface, points]);

  const handleMove = (e) => {
    const canvas = canvasRef.current;
    if (!canvas || !surface) return;
    const rect = canvas.getBoundingClientRect();
    const cx = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const cy = ((e.clientY - rect.top) / rect.height) * canvas.height;
    const padL = 52, padR = 16, padT = 16, padB = 42;
    const pw = canvas.width - padL - padR;
    const ph = canvas.height - padT - padB;
    const xr = (cx - padL) / pw;
    const yr = 1 - (cy - padT) / ph;
    if (xr < 0 || xr > 1 || yr < 0 || yr > 1) {
      setHover(null);
      return;
    }
    const col = Math.min(surface.x_values.length - 1, Math.max(0, Math.floor(xr * surface.x_values.length)));
    const row = Math.min(surface.y_values.length - 1, Math.max(0, Math.floor(yr * surface.y_values.length)));
    setHover({
      x: surface.x_values[col],
      y: surface.y_values[row],
      z: surface.z_values[row][col],
      left: e.clientX - rect.left + 12,
      top: e.clientY - rect.top - 12,
    });
  };

  return (
    <div style={{ position: "relative" }}>
      <canvas
        ref={canvasRef}
        width={560}
        height={340}
        onMouseMove={handleMove}
        onMouseLeave={() => setHover(null)}
        style={{ width: "100%", height: "auto", borderRadius: 8, border: "1px solid #E2E8F0", cursor: "crosshair" }}
      />
      {hover && (
        <div
          style={{
            position: "absolute",
            left: hover.left,
            top: hover.top,
            background: "rgba(15,23,42,0.92)",
            color: "#FFFFFF",
            padding: "6px 10px",
            borderRadius: 6,
            fontSize: 11,
            pointerEvents: "none",
            whiteSpace: "nowrap",
            zIndex: 10,
          }}
        >
          {surface.x_feature}: <strong>{hover.x.toFixed(2)}</strong> · {surface.y_feature}: <strong>{hover.y.toFixed(2)}</strong><br />
          {surface.z_label}: <strong>{hover.z.toFixed(3)}</strong>
        </div>
      )}
    </div>
  );
}

function FeatureScatter3D({ rows, features, target }) {
  const hostRef = useRef(null);
  const xLabelRef = useRef(null);
  const yLabelRef = useRef(null);
  const zLabelRef = useRef(null);
  const cameraRef = useRef(null);
  const controlsRef = useRef(null);
  const [autoRotate, setAutoRotate] = useState(false);
  const autoRotateRef = useRef(false);
  const [fx, fy, fz] = features;

  useEffect(() => {
    autoRotateRef.current = autoRotate;
    if (controlsRef.current) controlsRef.current.autoRotate = autoRotate;
  }, [autoRotate]);

  const classNames = Array.from(new Set(rows.map((r) => String(r[target] ?? "")))).slice(0, 6);

  useEffect(() => {
    const host = hostRef.current;
    if (!host || !fx || !fy || !fz) return undefined;
    const width = host.clientWidth || 640;
    const height = host.clientHeight || 460;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color("#FFFFFF");
    const camera = new THREE.PerspectiveCamera(40, width / height, 0.1, 100);
    camera.position.set(5.4, 4.2, 5.8);
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.innerHTML = "";
    host.appendChild(renderer.domElement);

    // High-contrast studio lighting for crisp 3D spheres
    scene.add(new THREE.HemisphereLight("#ffffff", "#cbd5e1", 1.8));
    const dir1 = new THREE.DirectionalLight("#ffffff", 1.6);
    dir1.position.set(6, 10, 8);
    scene.add(dir1);
    const dir2 = new THREE.DirectionalLight("#bfdbfe", 0.7);
    dir2.position.set(-6, -4, -6);
    scene.add(dir2);

    // Floor grid & subtle bounding box frame
    const grid = new THREE.GridHelper(4.0, 8, "#64748B", "#CBD5E1");
    grid.position.y = -2.0;
    scene.add(grid);

    const boxWire = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(4.0, 4.0, 4.0)),
      new THREE.LineBasicMaterial({ color: "#94A3B8", transparent: true, opacity: 0.4 })
    );
    scene.add(boxWire);

    // Colored X (Red), Y (Green), Z (Blue) axes with arrowhead cones from origin (-2, -2, -2)
    const origin = new THREE.Vector3(-2, -2, -2);
    const axisLen = 4.4;
    const addAxis = (dir, color, rotAxis, rotAngle) => {
      const end = origin.clone().addScaledVector(dir, axisLen);
      const geo = new THREE.BufferGeometry().setFromPoints([origin, end]);
      scene.add(new THREE.Line(geo, new THREE.LineBasicMaterial({ color, linewidth: 2 })));
      const cone = new THREE.Mesh(
        new THREE.ConeGeometry(0.11, 0.3, 14),
        new THREE.MeshBasicMaterial({ color })
      );
      cone.position.copy(end);
      if (rotAxis === "z") cone.rotation.z = rotAngle;
      if (rotAxis === "x") cone.rotation.x = rotAngle;
      scene.add(cone);
      return origin.clone().addScaledVector(dir, axisLen + 0.45);
    };

    const xTip = addAxis(new THREE.Vector3(1, 0, 0), "#DC2626", "z", -Math.PI / 2);
    const yTip = addAxis(new THREE.Vector3(0, 1, 0), "#059669", null, 0);
    const zTip = addAxis(new THREE.Vector3(0, 0, 1), "#2563EB", "x", Math.PI / 2);

    // Render 3D Spheres instead of flat squares
    const valid = rows
      .map((r) => ({ x: Number(r[fx]), y: Number(r[fy]), z: Number(r[fz]), lbl: String(r[target] ?? "") }))
      .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z));

    if (valid.length) {
      const minX = Math.min(...valid.map((p) => p.x)), maxX = Math.max(...valid.map((p) => p.x));
      const minY = Math.min(...valid.map((p) => p.y)), maxY = Math.max(...valid.map((p) => p.y));
      const minZ = Math.min(...valid.map((p) => p.z)), maxZ = Math.max(...valid.map((p) => p.z));
      const norm = (v, a, b) => (b === a ? 0 : ((v - a) / (b - a) - 0.5) * 3.6);
      const labelMap = new Map();
      const sphereGeo = new THREE.SphereGeometry(0.085, 14, 14);
      const matCache = new Map();

      valid.slice(0, 320).forEach((p) => {
        if (!labelMap.has(p.lbl)) {
          const hex = CLS_COLORS[labelMap.size % CLS_COLORS.length];
          labelMap.set(p.lbl, hex);
          matCache.set(
            p.lbl,
            new THREE.MeshStandardMaterial({
              color: new THREE.Color(hex),
              roughness: 0.25,
              metalness: 0.15,
            })
          );
        }
        const mesh = new THREE.Mesh(sphereGeo, matCache.get(p.lbl));
        mesh.position.set(norm(p.x, minX, maxX), norm(p.y, minY, maxY), norm(p.z, minZ, maxZ));
        scene.add(mesh);
      });
    }

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.autoRotate = autoRotateRef.current;
    controls.autoRotateSpeed = 1.6;
    controls.target.set(0, 0, 0);
    controls.minDistance = 3.5;
    controls.maxDistance = 15;
    controlsRef.current = controls;

    const proj = new THREE.Vector3();
    const placeLabel = (el, vec) => {
      if (!el) return;
      proj.copy(vec).project(camera);
      if (proj.z > 1) {
        el.style.display = "none";
        return;
      }
      const cw = renderer.domElement.clientWidth;
      const ch = renderer.domElement.clientHeight;
      el.style.display = "block";
      el.style.transform = `translate(-50%, -50%) translate(${(proj.x * 0.5 + 0.5) * cw}px, ${(-proj.y * 0.5 + 0.5) * ch}px)`;
    };

    const resizeObs = new ResizeObserver(() => {
      const nw = host.clientWidth;
      const nh = host.clientHeight;
      if (!nw || !nh) return;
      camera.aspect = nw / nh;
      camera.updateProjectionMatrix();
      renderer.setSize(nw, nh);
    });
    resizeObs.observe(host);

    let raf;
    const loop = () => {
      controls.update();
      renderer.render(scene, camera);
      placeLabel(xLabelRef.current, xTip);
      placeLabel(yLabelRef.current, yTip);
      placeLabel(zLabelRef.current, zTip);
      raf = requestAnimationFrame(loop);
    };
    loop();
    return () => {
      cancelAnimationFrame(raf);
      resizeObs.disconnect();
      controls.dispose();
      renderer.dispose();
    };
  }, [rows, fx, fy, fz, target]);

  const setCam = (x, y, z) => {
    if (!cameraRef.current || !controlsRef.current) return;
    cameraRef.current.position.set(x, y, z);
    controlsRef.current.target.set(0, 0, 0);
    controlsRef.current.update();
  };

  return (
    <div style={{ position: "relative" }}>
      <div ref={hostRef} className="surface-viewport" style={{ height: 470, borderColor: "#CBD5E1" }} />

      {/* Camera Toolbar */}
      <div
        style={{
          position: "absolute",
          top: 12,
          right: 12,
          display: "flex",
          gap: 6,
          background: "rgba(255,255,255,0.92)",
          border: "1px solid #CBD5E1",
          borderRadius: 8,
          padding: "4px 6px",
          boxShadow: "0 2px 8px rgba(15,23,42,0.08)",
        }}
      >
        <button type="button" className="btn btn-sm" onClick={() => setCam(5.4, 4.2, 5.8)}>Reset</button>
        <button type="button" className="btn btn-sm" onClick={() => setCam(0, 9.0, 0.01)}>Top</button>
        <button type="button" className="btn btn-sm" onClick={() => setCam(0, 0, 9.0)}>Front</button>
        <button
          type="button"
          className={`btn btn-sm ${autoRotate ? "btn-primary" : ""}`}
          onClick={() => setAutoRotate((r) => !r)}
        >
          {autoRotate ? "Rotate ON" : "Auto-Rotate"}
        </button>
      </div>

      {/* Floating 3D Axis Tip Labels */}
      <div ref={xLabelRef} style={{ position: "absolute", top: 0, left: 0, display: "none", pointerEvents: "none", background: "#DC2626", color: "#FFFFFF", padding: "3px 9px", borderRadius: 6, fontSize: 11, fontWeight: 700, whiteSpace: "nowrap", boxShadow: "0 2px 8px rgba(220,38,38,0.35)" }}>
        {fx} [X-Axis]
      </div>
      <div ref={yLabelRef} style={{ position: "absolute", top: 0, left: 0, display: "none", pointerEvents: "none", background: "#059669", color: "#FFFFFF", padding: "3px 9px", borderRadius: 6, fontSize: 11, fontWeight: 700, whiteSpace: "nowrap", boxShadow: "0 2px 8px rgba(5,150,105,0.35)" }}>
        {fy} [Y-Axis]
      </div>
      <div ref={zLabelRef} style={{ position: "absolute", top: 0, left: 0, display: "none", pointerEvents: "none", background: "#2563EB", color: "#FFFFFF", padding: "3px 9px", borderRadius: 6, fontSize: 11, fontWeight: 700, whiteSpace: "nowrap", boxShadow: "0 2px 8px rgba(37,99,235,0.35)" }}>
        {fz} [Z-Axis]
      </div>

      {/* Bottom Axis & Class Legend */}
      <div style={{ position: "absolute", bottom: 12, left: 12, right: 12, display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 8, pointerEvents: "none" }}>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <span className="badge badge-red" style={{ fontWeight: 700 }}>X-Axis: {fx}</span>
          <span className="badge badge-green" style={{ fontWeight: 700 }}>Y-Axis: {fy}</span>
          <span className="badge badge-blue" style={{ fontWeight: 700 }}>Z-Axis: {fz}</span>
        </div>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {classNames.map((cn, idx) => (
            <span key={cn} className="badge" style={{ background: "#FFFFFF", borderColor: "#CBD5E1", fontWeight: 700 }}>
              <span style={{ width: 8, height: 8, borderRadius: "50%", background: CLS_COLORS[idx % CLS_COLORS.length] }} />
              {cn}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

function ParallelCoordsSVG({ rows, columns, target }) {
  const cols = columns.slice(0, 6);
  if (cols.length < 2 || !rows.length) return null;
  const w = 720, h = 220, padX = 48, padY = 24;
  const innerW = w - padX * 2;
  const innerH = h - padY * 2;
  const mins = cols.map((c) => Math.min(...rows.map((r) => Number(r[c])).filter(Number.isFinite)));
  const maxs = cols.map((c) => Math.max(...rows.map((r) => Number(r[c])).filter(Number.isFinite)));
  const labelSet = new Map();

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: 220 }}>
      {rows.slice(0, 70).map((r, ri) => {
        const lbl = String(r[target] ?? "");
        if (!labelSet.has(lbl)) labelSet.set(lbl, CLS_COLORS[labelSet.size % CLS_COLORS.length]);
        const pts = cols.map((c, ci) => {
          const val = Number(r[c]);
          const norm = maxs[ci] === mins[ci] || !Number.isFinite(val) ? 0.5 : (val - mins[ci]) / (maxs[ci] - mins[ci]);
          const x = padX + (ci / (cols.length - 1)) * innerW;
          const y = padY + (1 - norm) * innerH;
          return `${x},${y}`;
        });
        return <polyline key={ri} points={pts.join(" ")} fill="none" stroke={labelSet.get(lbl)} strokeOpacity="0.32" strokeWidth="1.3" />;
      })}
      {cols.map((c, ci) => {
        const x = padX + (ci / (cols.length - 1)) * innerW;
        return (
          <g key={c}>
            <line x1={x} y1={padY} x2={x} y2={h - padY} stroke="#64748B" strokeWidth="1.5" />
            <text x={x} y={h - 6} textAnchor="middle" fontSize="10" fontWeight="600" fill="#172033">{c.length > 10 ? c.slice(0, 10) + "…" : c}</text>
          </g>
        );
      })}
    </svg>
  );
}

export default function GeometryView({
  result,
  rows,
  target,
  numericColumns,
  surfaceFeatures,
  onSurfaceFeaturesChange,
}) {
  const [view, setView] = useState("surface3d");

  if (!result) {
    return (
      <div className="empty-state">
        <Box size={32} color="#2563EB" />
        <strong>No trained model yet</strong>
        <span>Click “Train Model” to render 1D curves, 2D decision boundaries, 3D surfaces, and PCA projections.</span>
      </div>
    );
  }

  const sfX = surfaceFeatures[0] || result.surface?.x_feature || numericColumns[0];
  const sfY = surfaceFeatures[1] || result.surface?.y_feature || numericColumns[1];
  const overlayPoints = rows
    .slice(0, 220)
    .map((r) => ({
      x: Number(r[sfX]),
      y: Number(r[sfY]),
      label: String(r[target] ?? ""),
    }))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));

  const curve1dData = result.curve_1d
    ? result.curve_1d.x_values.map((xv, i) => ({ x: Number(xv.toFixed(3)), pred: result.curve_1d.y_values[i] }))
    : [];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <SubTabs
        items={[
          { id: "surface3d", label: "3D Response Surface" },
          { id: "boundary2d", label: "2D Decision Boundary" },
          { id: "pca2d", label: "2D PCA Projection" },
          { id: "curve1d", label: "1D Prediction Slice" },
          { id: "resid1d", label: "1D Residual Plot" },
          { id: "scatter3d", label: "3D Raw Feature Scatter" },
          { id: "parallel", label: "Parallel Coordinates" },
        ]}
        active={view}
        onChange={setView}
      />

      <div className="card" style={{ padding: "12px 16px" }}>
        <div className="card-header" style={{ marginBottom: 0 }}>
          <div>
            <h2 className="card-title"><Compass size={17} color="#2563EB" /> Geometry Explorer — Active Axes</h2>
            <p className="card-desc">Real predictions sampled from the trained LightGBM booster.</p>
          </div>
          <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
            <label className="field-label" style={{ color: "#DC2626" }}>X-Axis:</label>
            <select className="select" style={{ width: 150 }} value={sfX} onChange={(e) => onSurfaceFeaturesChange([e.target.value, sfY])}>
              {numericColumns.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
            <label className="field-label" style={{ color: "#059669" }}>Y-Axis:</label>
            <select className="select" style={{ width: 150 }} value={sfY} onChange={(e) => onSurfaceFeaturesChange([sfX, e.target.value])}>
              {numericColumns.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>
        </div>
      </div>

      {view === "surface3d" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">3D Prediction Surface (Interactive Orbit)</h3>
              <p className="card-desc">Colored X/Y/Z axes with live floating labels · Drag to orbit, scroll to zoom.</p>
            </div>
          </div>
          <DecisionSurface surface={result.surface} points={overlayPoints} height={470} />
        </div>
      )}

      {view === "boundary2d" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">
                {result.task_type === "classification" ? "2D Decision Boundary & Regions" : "2D Regression Contour Heatmap"}
              </h3>
              <p className="card-desc">Hover anywhere over the heatmap for exact coordinates and predicted probability/value.</p>
            </div>
          </div>
          {result.surface ? (
            <Heatmap2DCanvas surface={result.surface} points={overlayPoints} />
          ) : (
            <div className="empty-state">Select 2 distinct numeric features to render 2D geometry.</div>
          )}
        </div>
      )}

      {view === "pca2d" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">High-Dimensional 2D PCA Projection</h3>
              <p className="card-desc">
                {result.pca_2d
                  ? `PC1 (${(result.pca_2d.ev1 * 100).toFixed(1)}%) vs PC2 (${(result.pca_2d.ev2 * 100).toFixed(1)}%)`
                  : "Requires ≥ 2 numeric features."}
              </p>
            </div>
          </div>
          {result.pca_2d ? (
            <div style={{ height: 420 }}>
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis type="number" dataKey="x" name="PC1" label={{ value: `X-Axis: PC1 (${(result.pca_2d.ev1 * 100).toFixed(1)}%)`, position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                  <YAxis type="number" dataKey="y" name="PC2" label={{ value: `Y-Axis: PC2 (${(result.pca_2d.ev2 * 100).toFixed(1)}%)`, angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                  <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                  <Scatter data={result.pca_2d.points}>
                    {result.pca_2d.points.map((pt, i) => {
                      const uniq = Array.from(new Set(result.pca_2d.points.map((p) => p.label)));
                      const idx = uniq.indexOf(pt.label);
                      return <Cell key={i} fill={pt.correct ? CLS_COLORS[idx % CLS_COLORS.length] : "#DC2626"} />;
                    })}
                  </Scatter>
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="empty-state">Requires ≥ 2 numeric features.</div>
          )}
        </div>
      )}

      {view === "curve1d" && result.curve_1d && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title"><Activity size={18} color="#2563EB" /> 1D Prediction Slice — {result.curve_1d.feature}</h3>
              <p className="card-desc">X-Axis: {result.curve_1d.feature} · Y-Axis: {result.curve_1d.label}</p>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={curve1dData} margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="x" label={{ value: `X-Axis: ${result.curve_1d.feature}`, position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis label={{ value: `Y-Axis: ${result.curve_1d.label}`, angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip />
                <Line type="stepAfter" dataKey="pred" stroke="#2563EB" strokeWidth={3} dot={false} name="Model prediction" />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "resid1d" && result.curve_1d && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">1D Residual Plot — {result.curve_1d.feature}</h3>
              <p className="card-desc">Actual minus predicted (or probability residual for classification)</p>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" dataKey="x" name={result.curve_1d.feature} label={{ value: `X-Axis: ${result.curve_1d.feature}`, position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis type="number" dataKey="resid" name="Residual" label={{ value: "Y: Residual", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <ReferenceLine y={0} stroke="#DC2626" strokeDasharray="4 4" />
                <Tooltip />
                <Scatter data={result.curve_1d.points} fill="#D97706" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "scatter3d" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">3D Raw Feature Scatter</h3>
              <p className="card-desc">First 3 numeric features colored by true target class/label.</p>
            </div>
          </div>
          {numericColumns.length >= 3 ? (
            <FeatureScatter3D rows={rows} features={numericColumns.slice(0, 3)} target={target} />
          ) : (
            <div className="empty-state">Requires ≥ 3 numeric features.</div>
          )}
        </div>
      )}

      {view === "parallel" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Parallel Coordinates Flow</h3>
              <p className="card-desc">Normalized multi-feature profiles across up to 6 axes (first 70 rows).</p>
            </div>
          </div>
          {numericColumns.length >= 2 ? (
            <ParallelCoordsSVG rows={rows} columns={numericColumns} target={target} />
          ) : (
            <div className="empty-state">Requires ≥ 2 numeric features.</div>
          )}
        </div>
      )}
    </div>
  );
}
