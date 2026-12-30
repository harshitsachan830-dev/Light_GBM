import { useState } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
  Legend,
} from "recharts";
import { GitBranch, TrendingDown } from "lucide-react";
import SubTabs from "./SubTabs";

function measureLeaves(node) {
  if (!node || node.leaf) return 1;
  return measureLeaves(node.left) + measureLeaves(node.right);
}

function layoutTreeClean(node, depth = 0, xStart = 0, outNodes = [], outEdges = []) {
  if (!node) return { cx: 0, width: 0 };
  const leafGap = 148;
  const levelH = 104;
  if (node.leaf) {
    const cx = xStart + leafGap / 2;
    const cy = 48 + depth * levelH;
    outNodes.push({ id: `n-${outNodes.length}`, x: cx, y: cy, node });
    return { cx, cy, width: leafGap };
  }
  const leftLeaves = measureLeaves(node.left);
  const leftRes = layoutTreeClean(node.left, depth + 1, xStart, outNodes, outEdges);
  const rightRes = layoutTreeClean(node.right, depth + 1, xStart + leftLeaves * leafGap, outNodes, outEdges);
  const cx = (leftRes.cx + rightRes.cx) / 2;
  const cy = 48 + depth * levelH;
  outNodes.push({ id: `n-${outNodes.length}`, x: cx, y: cy, node });
  outEdges.push({ x1: cx, y1: cy + 24, x2: leftRes.cx, y2: leftRes.cy - 22, label: node.default_left ? "≤ (NaN)" : "≤" });
  outEdges.push({ x1: cx, y1: cy + 24, x2: rightRes.cx, y2: rightRes.cy - 22, label: !node.default_left ? "> (NaN)" : ">" });
  return { cx, cy, width: leftRes.width + rightRes.width };
}

function TreeSVG({ tree }) {
  const [zoom, setZoom] = useState(0.85);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragStart, setDragStart] = useState(null);

  if (!tree) return <div className="empty-state">No tree structure available.</div>;

  const outNodes = [];
  const outEdges = [];
  layoutTreeClean(tree, 0, 20, outNodes, outEdges);
  const maxX = Math.max(...outNodes.map((n) => n.x)) + 110;
  const maxY = Math.max(...outNodes.map((n) => n.y)) + 80;

  const handleWheel = (e) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.12 : -0.12;
    setZoom((z) => Math.max(0.25, Math.min(2.4, Number((z + delta).toFixed(2)))));
  };

  const onDown = (e) => {
    setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
  };
  const onMove = (e) => {
    if (!dragStart) return;
    setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
  };
  const onUp = () => setDragStart(null);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <span style={{ fontSize: 12, color: "#475569" }}>
          Drag to pan · Scroll to zoom · Full tree ({outNodes.length} nodes)
        </span>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setZoom((z) => Math.max(0.25, Number((z - 0.15).toFixed(2))))}
          >
            − Zoom Out
          </button>
          <span className="mono" style={{ minWidth: 52, textAlign: "center", fontWeight: 700, color: "#0F172A" }}>
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setZoom((z) => Math.min(2.4, Number((z + 0.15).toFixed(2))))}
          >
            + Zoom In
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setZoom(0.6);
              setPan({ x: 0, y: 0 });
            }}
          >
            Fit Whole Tree
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              setZoom(1.0);
              setPan({ x: 0, y: 0 });
            }}
          >
            Reset 100%
          </button>
        </div>
      </div>

      <div
        onWheel={handleWheel}
        onMouseDown={onDown}
        onMouseMove={onMove}
        onMouseUp={onUp}
        onMouseLeave={onUp}
        style={{
          overflow: "hidden",
          border: "1px solid #CBD5E1",
          borderRadius: 10,
          background: "linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%)",
          height: 500,
          cursor: dragStart ? "grabbing" : "grab",
          userSelect: "none",
          position: "relative",
        }}
      >
        <div
          style={{
            transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
            transformOrigin: "top center",
            display: "flex",
            justifyContent: "center",
            paddingTop: 12,
          }}
        >
          <svg width={maxX} height={maxY} viewBox={`0 0 ${maxX} ${maxY}`} style={{ overflow: "visible" }}>
            {outEdges.map((e, i) => (
              <g key={i}>
                <line x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} stroke="#64748B" strokeWidth="1.8" />
                <text
                  x={(e.x1 + e.x2) / 2}
                  y={(e.y1 + e.y2) / 2 - 4}
                  fontSize="10"
                  fill="#0F172A"
                  textAnchor="middle"
                  fontWeight="700"
                >
                  {e.label}
                </text>
              </g>
            ))}
            {outNodes.map(({ id, x, y, node }) =>
              node.leaf ? (
                <g key={id} transform={`translate(${x - 54}, ${y - 20})`}>
                  <rect width="108" height="40" rx="8" fill="#ECFDF5" stroke="#059669" strokeWidth="2" />
                  <text x="54" y="16" textAnchor="middle" fontSize="11" fontWeight="800" fill="#065F46">
                    Leaf: {node.value.toFixed(3)}
                  </text>
                  <text x="54" y="31" textAnchor="middle" fontSize="9.5" fontWeight="600" fill="#047857">
                    n = {node.samples}
                  </text>
                </g>
              ) : (
                <g key={id} transform={`translate(${x - 66}, ${y - 24})`}>
                  <rect width="132" height="48" rx="8" fill="#EFF6FF" stroke="#2563EB" strokeWidth="2" />
                  <text x="66" y="15" textAnchor="middle" fontSize="10" fontWeight="800" fill="#1E3A8A">
                    {node.feature.length > 14 ? node.feature.slice(0, 14) + "…" : node.feature} ≤ {node.threshold.toFixed(2)}
                  </text>
                  <text x="66" y="29" textAnchor="middle" fontSize="9.5" fontWeight="700" fill="#1D4ED8">
                    Gain: {node.gain.toFixed(2)}
                  </text>
                  <text x="66" y="41" textAnchor="middle" fontSize="9" fontWeight="600" fill="#475569">
                    n = {node.samples}
                  </text>
                </g>
              )
            )}
          </svg>
        </div>
      </div>
    </div>
  );
}

const SUB_TABS = [
  { id: "curves", label: "Learning Curves" },
  { id: "complexity", label: "Tree Complexity" },
  { id: "tree", label: "Interactive Tree Dump" },
  { id: "gradients", label: "Gradient Distribution" },
  { id: "hessians", label: "Hessian Distribution" },
  { id: "evolution", label: "Ensemble Evolution" },
];

export default function TreeTrainingView({ result }) {
  const [treeIdx, setTreeIdx] = useState(0);
  const [view, setView] = useState("curves");

  if (!result) {
    return (
      <div className="empty-state">
        <GitBranch size={32} color="#2563EB" />
        <strong>No model trained yet</strong>
        <span>Train a model to inspect learning curves, tree topology, gradients, and complexity trends.</span>
      </div>
    );
  }

  const trees = result.trees_list?.length ? result.trees_list : result.tree ? [result.tree] : [];
  const activeTree = trees[Math.min(treeIdx, trees.length - 1)];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <SubTabs items={SUB_TABS} active={view} onChange={setView} />

      {view === "curves" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title"><TrendingDown size={18} color="#2563EB" /> Learning Curves</h2>
              <p className="card-desc">
                Metric: <strong>{result.metric_name}</strong> · Best iteration: <strong>{result.best_iteration}</strong>
              </p>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={result.history} margin={{ top: 16, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="iteration" label={{ value: "Boosting Iteration", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis label={{ value: result.metric_name, angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip />
                <Legend verticalAlign="top" height={30} />
                <ReferenceLine x={result.best_iteration} stroke="#D97706" strokeDasharray="4 4" />
                <Line type="monotone" dataKey="train" stroke="#2563EB" strokeWidth={2.6} dot={false} name="Train" />
                <Line type="monotone" dataKey="valid" stroke="#DC2626" strokeWidth={2.6} dot={false} name="Validation" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "complexity" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Tree Complexity Trends</h2>
              <p className="card-desc">Actual leaves & max depth across the first {result.tree_complexity?.length || 0} trees</p>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={result.tree_complexity || []} margin={{ top: 16, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="tree" label={{ value: "Tree Index", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis label={{ value: "Count", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip />
                <Legend verticalAlign="top" height={30} />
                <Bar dataKey="leaves" fill="#2563EB" radius={[5, 5, 0, 0]} name="Leaves" />
                <Bar dataKey="depth" fill="#7C3AED" radius={[5, 5, 0, 0]} name="Max Depth" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "tree" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title"><GitBranch size={18} color="#059669" /> Interactive Tree Dump (Real Booster)</h2>
              <p className="card-desc">
                Split feature, threshold, gain, sample count, missing-value routing <code>(NaN)</code>, and leaf outputs (up to depth 4).
              </p>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <label className="field-label">Tree:</label>
              <select
                className="select"
                style={{ width: 120 }}
                value={treeIdx}
                onChange={(e) => setTreeIdx(Number(e.target.value))}
              >
                {trees.map((_, i) => <option key={i} value={i}>Tree #{i + 1}</option>)}
              </select>
            </div>
          </div>
          <TreeSVG tree={activeTree} />
        </div>
      )}

      {view === "gradients" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Real Gradient Distribution (gᵢ)</h2>
              <p className="card-desc">First-order loss derivatives computed from trained booster predictions on training rows</p>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={result.grad_hess_dist?.gradients || []} margin={{ top: 16, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="bin" fontSize={11} label={{ value: "Gradient g", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis fontSize={11} label={{ value: "Sample Count", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip />
                <Bar dataKey="count" fill="#DC2626" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "hessians" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Real Hessian Distribution (hᵢ)</h2>
              <p className="card-desc">Second-order curvature / leaf Hessian mass distribution</p>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={result.grad_hess_dist?.hessians || []} margin={{ top: 16, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="bin" fontSize={11} label={{ value: "Hessian h", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis fontSize={11} label={{ value: "Sample Count", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip />
                <Bar dataKey="count" fill="#0D9488" radius={[5, 5, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "evolution" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Ensemble Raw-Score Evolution (Rows #0–#2)</h2>
              <p className="card-desc">Cumulative additive raw score Fₜ(x) across boosting iterations</p>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={result.ensemble_evolution || []} margin={{ top: 16, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="iteration" label={{ value: "Iteration (t)", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis label={{ value: "Raw Score Fₜ(x)", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip />
                <Legend verticalAlign="top" height={30} />
                <Line type="monotone" dataKey="row_0" stroke="#2563EB" strokeWidth={2.6} name="Row #0" />
                <Line type="monotone" dataKey="row_1" stroke="#059669" strokeWidth={2.6} name="Row #1" />
                <Line type="monotone" dataKey="row_2" stroke="#D97706" strokeWidth={2.6} name="Row #2" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
