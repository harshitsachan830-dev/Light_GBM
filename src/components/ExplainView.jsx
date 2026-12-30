import { useState, useMemo } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  ReferenceLine,
} from "recharts";
import { Sparkles } from "lucide-react";
import SubTabs from "./SubTabs";

const SUB_TABS = [
  { id: "importance", label: "Feature Importance" },
  { id: "permutation", label: "Permutation Importance" },
  { id: "shap_summary", label: "Global TreeSHAP" },
  { id: "waterfall", label: "Local SHAP Waterfall" },
  { id: "pdp", label: "PDP & ICE Curves" },
  { id: "beeswarm", label: "SHAP Beeswarm" },
  { id: "dependence", label: "SHAP Dependence" },
  { id: "synergy", label: "SHAP Synergy Matrix" },
];

export default function ExplainView({ result }) {
  const [view, setView] = useState("importance");
  const [impMode, setImpMode] = useState("gain");
  const [sampleIdx, setSampleIdx] = useState(0);
  const [centerICE, setCenterICE] = useState(false);
  const [depFeature, setDepFeature] = useState("");

  const activeImp = useMemo(() => {
    if (!result) return [];
    return impMode === "gain" ? result.feature_importance || [] : result.feature_importance_split || [];
  }, [result, impMode]);

  const samples = result?.shap_samples || [];
  const activeSample = samples[Math.min(sampleIdx, Math.max(0, samples.length - 1))];
  const waterfallData = activeSample
    ? [...activeSample.values].sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value))
    : [];

  const pdpData = useMemo(() => {
    const p = result?.pdp_ice;
    if (!p) return [];
    return p.grid.map((gx, gi) => {
      const row = { x: Number(gx.toFixed(2)), pdp: p.pdp[gi] };
      p.ice.slice(0, 8).forEach((curve, ci) => {
        row[`ice_${ci}`] = centerICE ? curve[gi] - curve[0] : curve[gi];
      });
      return row;
    });
  }, [result, centerICE]);

  const featureNames = result?.features || [];
  const activeDepFeat = featureNames.includes(depFeature)
    ? depFeature
    : result?.shap_summary?.[0]?.feature || featureNames[0] || "";

  const dependencePoints = useMemo(() => {
    if (!activeDepFeat || !samples.length) return [];
    return samples
      .map((s) => {
        const entry = s.values.find((v) => v.feature === activeDepFeat);
        return entry ? { x: entry.feature_value, shap: entry.shap_value, row: s.row_index } : null;
      })
      .filter(Boolean);
  }, [activeDepFeat, samples]);

  const beeswarmPoints = useMemo(() => {
    const topFeats = (result?.shap_summary || []).slice(0, 6).map((f) => f.feature);
    const pts = [];
    topFeats.forEach((fname, fi) => {
      const vals = samples.map((s) => s.values.find((v) => v.feature === fname)).filter(Boolean);
      const minV = Math.min(...vals.map((v) => v.feature_value));
      const maxV = Math.max(...vals.map((v) => v.feature_value));
      vals.slice(0, 45).forEach((v, idx) => {
        const norm = maxV === minV ? 0.5 : (v.feature_value - minV) / (maxV - minV);
        pts.push({
          shap: v.shap_value,
          y: topFeats.length - fi + ((idx % 7) - 3) * 0.06,
          feature: fname,
          color: norm > 0.66 ? "#DC2626" : norm > 0.33 ? "#7C3AED" : "#2563EB",
        });
      });
    });
    return { topFeats, pts };
  }, [result, samples]);

  if (!result) {
    return (
      <div className="empty-state">
        <Sparkles size={32} color="#2563EB" />
        <strong>No explanations yet</strong>
        <span>Train a model to explore Gain/Split importance, Permutation importance, TreeSHAP waterfalls, and PDP/ICE curves.</span>
      </div>
    );
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <SubTabs items={SUB_TABS} active={view} onChange={setView} />

      {view === "importance" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Feature Importance ({impMode.toUpperCase()})</h2>
              <p className="card-desc">Model-specific importance (not causal)</p>
            </div>
            <div className="segmented" style={{ width: 160 }}>
              <button className={`segmented-btn ${impMode === "gain" ? "active" : ""}`} onClick={() => setImpMode("gain")}>Gain</button>
              <button className={`segmented-btn ${impMode === "split" ? "active" : ""}`} onClick={() => setImpMode("split")}>Split</button>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={activeImp.slice(0, 12)} layout="vertical" margin={{ top: 10, right: 24, left: 28, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" />
                <YAxis type="category" dataKey="feature" width={125} fontSize={12} />
                <Tooltip />
                <Bar dataKey="value" fill="#2563EB" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "permutation" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Permutation Importance (Held-Out Test Set)</h2>
              <p className="card-desc">Held-out metric drop when each feature is shuffled (5 repeats)</p>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={(result.permutation_importance || []).slice(0, 12)} layout="vertical" margin={{ top: 10, right: 24, left: 28, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" />
                <YAxis type="category" dataKey="feature" width={125} fontSize={12} />
                <ReferenceLine x={0} stroke="#64748B" />
                <Tooltip />
                <Bar dataKey="mean" fill="#059669" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "shap_summary" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Global TreeSHAP Summary</h2>
              <p className="card-desc">Mean |SHAP| impact on <strong>{result.shap_class}</strong></p>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={(result.shap_summary || []).slice(0, 12)} layout="vertical" margin={{ top: 10, right: 24, left: 28, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" />
                <YAxis type="category" dataKey="feature" width={125} fontSize={12} />
                <Tooltip />
                <Bar dataKey="mean_abs_shap" fill="#7C3AED" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "waterfall" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Local SHAP Waterfall</h2>
              <p className="card-desc">
                {activeSample ? `Row #${activeSample.row_index} · Base value = ${activeSample.base_value?.toFixed(3)}` : "Select a row"}
              </p>
            </div>
            <select className="select" style={{ width: 140 }} value={sampleIdx} onChange={(e) => setSampleIdx(Number(e.target.value))}>
              {samples.slice(0, 40).map((s, idx) => (
                <option key={s.row_index} value={idx}>Row #{s.row_index}</option>
              ))}
            </select>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={waterfallData.slice(0, 12)} layout="vertical" margin={{ top: 10, right: 24, left: 28, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" />
                <YAxis type="category" dataKey="feature" width={125} fontSize={12} />
                <ReferenceLine x={0} stroke="#475569" />
                <Tooltip formatter={(val) => Number(val).toFixed(4)} />
                <Bar dataKey="shap_value" radius={[5, 5, 5, 5]}>
                  {waterfallData.slice(0, 12).map((d) => (
                    <Cell key={d.feature} fill={d.shap_value >= 0 ? "#DC2626" : "#2563EB"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "pdp" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Partial Dependence (PDP) & ICE Curves — {result.pdp_ice?.feature}</h2>
              <p className="card-desc">Bold blue line = average effect (PDP); thin lines = individual samples (ICE).</p>
            </div>
            <div className="segmented" style={{ width: 180 }}>
              <button className={`segmented-btn ${!centerICE ? "active" : ""}`} onClick={() => setCenterICE(false)}>Standard</button>
              <button className={`segmented-btn ${centerICE ? "active" : ""}`} onClick={() => setCenterICE(true)}>Centered ICE</button>
            </div>
          </div>
          {result.pdp_ice ? (
            <div style={{ height: 420 }}>
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={pdpData} margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="x" label={{ value: `X-Axis: ${result.pdp_ice.feature}`, position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                  <YAxis label={{ value: "Prediction / Prob", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                  <Tooltip />
                  {result.pdp_ice.ice.slice(0, 8).map((_, ci) => (
                    <Line key={ci} type="monotone" dataKey={`ice_${ci}`} stroke="#94A3B8" strokeWidth={1.2} dot={false} strokeOpacity={0.55} />
                  ))}
                  {!centerICE && <Line type="monotone" dataKey="pdp" stroke="#2563EB" strokeWidth={3.2} dot={{ r: 4 }} name="PDP Average" />}
                </LineChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="empty-state">No PDP/ICE data available.</div>
          )}
        </div>
      )}

      {view === "beeswarm" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">SHAP Beeswarm Plot (Top 6 Features)</h2>
              <p className="card-desc">Color = feature value (Blue low → Purple mid → Red high)</p>
            </div>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 14, right: 24, left: 24, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" dataKey="shap" name="SHAP" label={{ value: "SHAP Value Impact", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis
                  type="number"
                  dataKey="y"
                  domain={[0.5, Math.max(1, beeswarmPoints.topFeats.length) + 0.5]}
                  ticks={beeswarmPoints.topFeats.map((_, i) => beeswarmPoints.topFeats.length - i)}
                  tickFormatter={(val) => beeswarmPoints.topFeats[beeswarmPoints.topFeats.length - Math.round(val)] || ""}
                  width={125}
                  fontSize={11}
                />
                <ReferenceLine x={0} stroke="#475569" strokeDasharray="3 3" />
                <Tooltip />
                <Scatter data={beeswarmPoints.pts}>
                  {beeswarmPoints.pts.map((pt, i) => (
                    <Cell key={i} fill={pt.color} />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "dependence" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">SHAP Dependence Plot</h2>
              <p className="card-desc">Feature value vs its marginal SHAP contribution</p>
            </div>
            <select className="select" style={{ width: 160 }} value={activeDepFeat} onChange={(e) => setDepFeature(e.target.value)}>
              {featureNames.map((f) => <option key={f} value={f}>{f}</option>)}
            </select>
          </div>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis type="number" dataKey="x" name={activeDepFeat} label={{ value: `X-Axis: ${activeDepFeat}`, position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis type="number" dataKey="shap" name="SHAP" label={{ value: "Y: SHAP", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <ReferenceLine y={0} stroke="#94A3B8" strokeDasharray="3 3" />
                <Tooltip />
                <Scatter data={dependencePoints} fill="#7C3AED" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {view === "synergy" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">SHAP Feature Synergy Matrix</h2>
              <p className="card-desc">Absolute correlation of sample-level SHAP contributions across top features</p>
            </div>
          </div>
          {result.shap_interactions ? (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Feature</th>
                    {result.shap_interactions.features.map((f) => <th key={f}>{f}</th>)}
                  </tr>
                </thead>
                <tbody>
                  {result.shap_interactions.features.map((rf, ri) => (
                    <tr key={rf}>
                      <td><strong>{rf}</strong></td>
                      {result.shap_interactions.matrix[ri].map((val, ci) => (
                        <td
                          key={ci}
                          style={{
                            textAlign: "center",
                            fontWeight: 700,
                            padding: "14px 10px",
                            background: `rgba(124, 58, 237, ${val * 0.65})`,
                            color: val > 0.5 ? "#FFFFFF" : "#0F172A",
                          }}
                        >
                          {val.toFixed(2)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="empty-state">No synergy matrix available.</div>
          )}
        </div>
      )}
    </div>
  );
}
