import { useState, useMemo } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ScatterChart,
  Scatter,
  Cell,
} from "recharts";
import { Cpu, GitBranch, Layers, Zap, HelpCircle } from "lucide-react";
import SubTabs from "./SubTabs";

const SUB_TABS = [
  { id: "hist", label: "Histogram Bins (Σg)" },
  { id: "gain", label: "Prefix-Sum Gain Curve" },
  { id: "growth", label: "Leaf-Wise vs Depth-Wise" },
  { id: "goss", label: "GOSS Sampling" },
  { id: "efb", label: "EFB Conflict Matrix" },
  { id: "missing", label: "Missing-Value Routing" },
];

export default function InternalsView() {
  const [view, setView] = useState("hist");
  const [nBins, setNBins] = useState(6);
  const [parentSplitIdx, setParentSplitIdx] = useState(2);
  const [growthStep, setGrowthStep] = useState(3);
  const [topRate, setTopRate] = useState(0.2);
  const [otherRate, setOtherRate] = useState(0.2);
  const [missingDir, setMissingDir] = useState("left");

  const histDemo = useMemo(() => {
    const raw = [
      { x: 1.2, g: 3.1, h: 1 }, { x: 1.8, g: 2.6, h: 1 }, { x: 2.4, g: 1.9, h: 1 },
      { x: 3.1, g: 1.4, h: 1 }, { x: 3.7, g: 0.7, h: 1 }, { x: 4.5, g: -0.2, h: 1 },
      { x: 5.2, g: -1.1, h: 1 }, { x: 5.9, g: -1.8, h: 1 }, { x: 6.4, g: -2.2, h: 1 },
      { x: 7.3, g: -2.5, h: 1 }, { x: 8.1, g: -3.0, h: 1 }, { x: 9.0, g: -3.4, h: 1 },
    ];
    const minX = 1.0, maxX = 9.5;
    const bins = Array.from({ length: nBins }, (_, bi) => ({
      bin: `B${bi + 1}`,
      range: `${(minX + (bi * (maxX - minX)) / nBins).toFixed(1)}–${(minX + ((bi + 1) * (maxX - minX)) / nBins).toFixed(1)}`,
      count: 0,
      G: 0,
      H: 0,
    }));
    raw.forEach((pt) => {
      const idx = Math.min(nBins - 1, Math.floor(((pt.x - minX) / (maxX - minX)) * nBins));
      bins[idx].count += 1;
      bins[idx].G += pt.g;
      bins[idx].H += pt.h;
    });
    const totalG = bins.reduce((a, b) => a + b.G, 0);
    const totalH = bins.reduce((a, b) => a + b.H, 0);
    let cumG = 0, cumH = 0;
    return bins.map((b) => {
      cumG += b.G;
      cumH += b.H;
      const gR = totalG - cumG;
      const hR = totalH - cumH;
      const gain = hR > 0 && cumH > 0 ? 0.5 * ((cumG ** 2) / cumH + (gR ** 2) / hR - (totalG ** 2) / totalH) : 0;
      return { ...b, G: Number(b.G.toFixed(2)), gain: Number(gain.toFixed(2)) };
    });
  }, [nBins]);

  const gossData = useMemo(() => {
    const pts = Array.from({ length: 40 }, (_, i) => {
      const grad = Math.abs(Math.sin(i * 0.7) * 3.5 + (i % 7 === 0 ? 2.8 : 0.2));
      return { id: i + 1, x: i + 1, grad: Number(grad.toFixed(2)) };
    }).sort((a, b) => b.grad - a.grad);
    const nTop = Math.max(1, Math.round(pts.length * topRate));
    const nOther = Math.max(1, Math.round(pts.length * otherRate));
    const weight = ((1 - topRate) / Math.max(0.05, otherRate)).toFixed(2);
    return {
      weight,
      points: pts.map((p, idx) => ({
        ...p,
        color: idx < nTop ? "#DC2626" : idx < nTop + nOther ? "#2563EB" : "#CBD5E1",
      })),
    };
  }, [topRate, otherRate]);

  const efbFeatures = ["f_web", "f_mobile", "f_kiosk", "f_age", "f_score"];
  const efbMatrix = [
    [1.0, 0.0, 0.02, 0.7, 0.8],
    [0.0, 1.0, 0.01, 0.65, 0.75],
    [0.02, 0.01, 1.0, 0.6, 0.7],
    [0.7, 0.65, 0.6, 1.0, 0.9],
    [0.8, 0.75, 0.7, 0.9, 1.0],
  ];

  const subLeft = histDemo.slice(0, Math.min(parentSplitIdx + 1, histDemo.length));
  const parentCount = histDemo.reduce((a, b) => a + b.count, 0);
  const leftCount = subLeft.reduce((a, b) => a + b.count, 0);
  const parentG = histDemo.reduce((a, b) => a + b.G, 0);
  const leftG = subLeft.reduce((a, b) => a + b.G, 0);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <SubTabs items={SUB_TABS} active={view} onChange={setView} />

      {view === "hist" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title"><Cpu size={18} color="#2563EB" /> Histogram Bin Gradient Sums (Σg)</h2>
              <p className="card-desc">Teaching simulation: sorted values grouped into discrete bins with aggregated gradient sums.</p>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="field-label">Bins (max_bin): {nBins}</span>
              <input type="range" className="range-slider" style={{ width: 120 }} min={3} max={10} value={nBins} onChange={(e) => setNBins(Number(e.target.value))} />
            </div>
          </div>
          <div style={{ height: 390 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={histDemo} margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="bin" label={{ value: "Histogram Bin", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis label={{ value: "Gradient Sum (G)", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip />
                <Bar dataKey="G" radius={[6, 6, 0, 0]}>
                  {histDemo.map((b) => (
                    <Cell key={b.bin} fill={b.G >= 0 ? "#DC2626" : "#2563EB"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="callout callout-info" style={{ marginTop: 12, alignItems: "center", justifyContent: "space-between", flexWrap: "wrap" }}>
            <div>
              <strong>Histogram Subtraction Trick:</strong>{" "}
              <span className="mono">
                Parent(N={parentCount}, G={parentG.toFixed(1)}) − Left(N={leftCount}, G={leftG.toFixed(1)}) = Right(N={parentCount - leftCount}, G={(parentG - leftG).toFixed(1)})
              </span>
            </div>
            <input type="range" min={0} max={Math.max(0, nBins - 2)} value={Math.min(parentSplitIdx, nBins - 2)} onChange={(e) => setParentSplitIdx(Number(e.target.value))} />
          </div>
        </div>
      )}

      {view === "gain" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Prefix-Sum Split Gain Curve Across Bins</h2>
              <p className="card-desc">Evaluates approximate split gain at every bin boundary using cumulative G and H sums.</p>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="field-label">Bins: {nBins}</span>
              <input type="range" className="range-slider" style={{ width: 120 }} min={3} max={10} value={nBins} onChange={(e) => setNBins(Number(e.target.value))} />
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={histDemo} margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="bin" label={{ value: "Split After Bin", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis label={{ value: "Split Gain", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip />
                <Bar dataKey="gain" fill="#059669" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "growth" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title"><GitBranch size={18} color="#7C3AED" /> Leaf-Wise vs Depth-Wise Tree Growth</h2>
              <p className="card-desc">Leaf-wise splits the highest-gain leaf first, lowering loss faster than balanced depth-wise growth.</p>
            </div>
            <div className="segmented" style={{ width: 220 }}>
              {[1, 2, 3].map((s) => (
                <button key={s} className={`segmented-btn ${growthStep === s ? "active" : ""}`} onClick={() => setGrowthStep(s)}>
                  Step {s}
                </button>
              ))}
            </div>
          </div>
          <div className="grid-2">
            <div style={{ border: "1px solid #BFDBFE", background: "#EFF6FF", borderRadius: 10, padding: 16 }}>
              <div style={{ fontWeight: 700, color: "#1D4ED8", fontSize: 14, marginBottom: 8 }}>Leaf-Wise (LightGBM)</div>
              <svg viewBox="0 0 320 180" style={{ width: "100%", height: 240 }}>
                <line x1="160" y1="26" x2="90" y2="76" stroke="#2563EB" strokeWidth="2.5" />
                <line x1="160" y1="26" x2="230" y2="76" stroke="#2563EB" strokeWidth="2.5" />
                {growthStep >= 2 && (<><line x1="90" y1="76" x2="45" y2="124" stroke="#2563EB" strokeWidth="2.5" /><line x1="90" y1="76" x2="135" y2="124" stroke="#2563EB" strokeWidth="2.5" /></>)}
                {growthStep >= 3 && (<><line x1="45" y1="124" x2="20" y2="162" stroke="#7C3AED" strokeWidth="2.5" /><line x1="45" y1="124" x2="72" y2="162" stroke="#7C3AED" strokeWidth="2.5" /></>)}
                <circle cx="160" cy="26" r="12" fill="#2563EB" />
                <circle cx="90" cy="76" r="10" fill={growthStep >= 2 ? "#2563EB" : "#059669"} />
                <circle cx="230" cy="76" r="10" fill="#94A3B8" />
                {growthStep >= 2 && (<><circle cx="45" cy="124" r="9" fill={growthStep >= 3 ? "#7C3AED" : "#059669"} /><circle cx="135" cy="124" r="9" fill="#94A3B8" /></>)}
                {growthStep >= 3 && (<><circle cx="20" cy="162" r="8" fill="#059669" /><circle cx="72" cy="162" r="8" fill="#059669" /></>)}
              </svg>
            </div>
            <div style={{ border: "1px solid #E2E8F0", background: "#F8FAFC", borderRadius: 10, padding: 16 }}>
              <div style={{ fontWeight: 700, color: "#334155", fontSize: 14, marginBottom: 8 }}>Depth-Wise (Level-Wise)</div>
              <svg viewBox="0 0 320 180" style={{ width: "100%", height: 240 }}>
                <line x1="160" y1="26" x2="90" y2="76" stroke="#64748B" strokeWidth="2.5" />
                <line x1="160" y1="26" x2="230" y2="76" stroke="#64748B" strokeWidth="2.5" />
                {growthStep >= 2 && (<><line x1="90" y1="76" x2="50" y2="128" stroke="#64748B" strokeWidth="2.5" /><line x1="90" y1="76" x2="128" y2="128" stroke="#64748B" strokeWidth="2.5" /><line x1="230" y1="76" x2="192" y2="128" stroke="#64748B" strokeWidth="2.5" /><line x1="230" y1="76" x2="270" y2="128" stroke="#64748B" strokeWidth="2.5" /></>)}
                <circle cx="160" cy="26" r="12" fill="#475569" />
                <circle cx="90" cy="76" r="10" fill="#64748B" />
                <circle cx="230" cy="76" r="10" fill="#64748B" />
                {growthStep >= 2 && (<><circle cx="50" cy="128" r="9" fill="#059669" /><circle cx="128" cy="128" r="9" fill="#059669" /><circle cx="192" cy="128" r="9" fill="#059669" /><circle cx="270" cy="128" r="9" fill="#059669" /></>)}
              </svg>
            </div>
          </div>
        </div>
      )}

      {view === "goss" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title"><Zap size={18} color="#DC2626" /> GOSS Sampling & Reweighting</h2>
              <p className="card-desc">
                Keep top {Math.round(topRate * 100)}% largest |g| rows (red), sample {Math.round(otherRate * 100)}% small |g| rows (blue) reweighted by <strong>{gossData.weight}×</strong>.
              </p>
            </div>
          </div>
          <div style={{ display: "flex", gap: 16, marginBottom: 12 }}>
            <label className="field-label" style={{ flex: 1 }}>
              top_rate (a): {topRate}
              <input className="range-slider" type="range" min={0.1} max={0.5} step={0.05} value={topRate} onChange={(e) => setTopRate(Number(e.target.value))} />
            </label>
            <label className="field-label" style={{ flex: 1 }}>
              other_rate (b): {otherRate}
              <input className="range-slider" type="range" min={0.1} max={0.45} step={0.05} value={otherRate} onChange={(e) => setOtherRate(Number(e.target.value))} />
            </label>
          </div>
          <div style={{ height: 360 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="x" name="Sample" label={{ value: "Sample Rank", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis dataKey="grad" name="|g|" label={{ value: "|Gradient|", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} />
                <Scatter data={gossData.points}>
                  {gossData.points.map((pt) => <Cell key={pt.id} fill={pt.color} />)}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "efb" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title"><Layers size={18} color="#0D9488" /> EFB Conflict Matrix & Bundle</h2>
              <p className="card-desc">Mutually exclusive sparse features (<code>f_web</code>, <code>f_mobile</code>, <code>f_kiosk</code>) bundle into 1 column.</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr><th>Feature</th>{efbFeatures.map((f) => <th key={f}>{f}</th>)}</tr>
              </thead>
              <tbody>
                {efbFeatures.map((rowF, ri) => (
                  <tr key={rowF}>
                    <td><strong>{rowF}</strong></td>
                    {efbMatrix[ri].map((v, ci) => (
                      <td key={ci} style={{ padding: "14px 10px", background: v < 0.05 ? "#ECFDF5" : v > 0.65 ? "#FEF2F2" : "#F8FAFC", color: v < 0.05 ? "#065F46" : v > 0.65 ? "#991B1B" : "#334155", fontWeight: 700, textAlign: "center" }}>
                        {v.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="callout callout-success" style={{ marginTop: 12 }}>
            <strong>Bundle Result:</strong> 5 features → 3 effective columns (f_web + f_mobile + f_kiosk merged with offset bins).
          </div>
        </div>
      )}

      {view === "missing" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title"><HelpCircle size={18} color="#D97706" /> Native Missing-Value Default Direction</h2>
              <p className="card-desc">LightGBM routes NaN both left and right at each split and keeps the higher-gain branch as <code>default_left</code>.</p>
            </div>
            <div className="segmented" style={{ width: 220 }}>
              <button className={`segmented-btn ${missingDir === "left" ? "active" : ""}`} onClick={() => setMissingDir("left")}>NaN → Left</button>
              <button className={`segmented-btn ${missingDir === "right" ? "active" : ""}`} onClick={() => setMissingDir("right")}>NaN → Right</button>
            </div>
          </div>
          <div className="eq-box" style={{ fontSize: 15, padding: 24 }}>
            Split Rule: <strong>petal_length ≤ 2.45</strong><br />
            Missing (NaN) routed to: <strong style={{ color: missingDir === "left" ? "#2563EB" : "#D97706" }}>{missingDir.toUpperCase()} child</strong><br />
            Example Split Gain: <strong>{missingDir === "left" ? "14.82 (chosen)" : "11.35 (suboptimal)"}</strong>
          </div>
        </div>
      )}
    </div>
  );
}
