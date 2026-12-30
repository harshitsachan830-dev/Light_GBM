import { useState, useMemo, useEffect } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
  ComposedChart,
  Line,
  Scatter,
} from "recharts";
import { Play, Pause, RotateCcw, SkipForward, Calculator } from "lucide-react";

function softThreshold(g, alpha) {
  if (Math.abs(g) <= alpha) return 0;
  return Math.sign(g) * (Math.abs(g) - alpha);
}

export default function MathLabView() {
  const [yVals, setYVals] = useState([2, 4, 8, 10]);
  const [lr, setLr] = useState(0.5);
  const [lambda, setLambda] = useState(0);
  const [alpha, setAlpha] = useState(0);
  const [minLeaf, setMinLeaf] = useState(1);
  const [manualThreshold, setManualThreshold] = useState(2.5);
  const [step, setStep] = useState(3); // 0: Init, 1: Gradients, 2: Candidate Splits, 3: Update F
  const [playing, setPlaying] = useState(false);

  const xs = [1, 2, 3, 4];

  useEffect(() => {
    if (!playing) return undefined;
    const t = setInterval(() => {
      setStep((s) => {
        if (s >= 3) {
          setPlaying(false);
          return 3;
        }
        return s + 1;
      });
    }, 1200);
    return () => clearInterval(t);
  }, [playing]);

  const calc = useMemo(() => {
    const f0 = yVals.reduce((a, b) => a + b, 0) / yVals.length;
    const grads = yVals.map((y) => f0 - y); // g = F - y
    const hess = yVals.map(() => 1); // h = 1 for L2
    const parentG = grads.reduce((a, b) => a + b, 0);
    const parentH = hess.reduce((a, b) => a + b, 0);
    const qParent = softThreshold(parentG, alpha) ** 2 / (parentH + lambda || 1e-9);
    const mseBefore = yVals.reduce((acc, y) => acc + (f0 - y) ** 2, 0) / yVals.length;

    const candidates = [1.5, 2.5, 3.5].map((thr) => {
      const leftIdx = xs.map((x, i) => (x < thr ? i : -1)).filter((i) => i >= 0);
      const rightIdx = xs.map((x, i) => (x >= thr ? i : -1)).filter((i) => i >= 0);
      const gL = leftIdx.reduce((a, i) => a + grads[i], 0);
      const hL = leftIdx.reduce((a, i) => a + hess[i], 0);
      const gR = rightIdx.reduce((a, i) => a + grads[i], 0);
      const hR = rightIdx.reduce((a, i) => a + hess[i], 0);
      const valid = leftIdx.length >= minLeaf && rightIdx.length >= minLeaf;
      const qL = softThreshold(gL, alpha) ** 2 / (hL + lambda || 1e-9);
      const qR = softThreshold(gR, alpha) ** 2 / (hR + lambda || 1e-9);
      const qChildren = qL + qR;
      const gain = 0.5 * (qChildren - qParent);
      const wL = -softThreshold(gL, alpha) / (hL + lambda || 1e-9);
      const wR = -softThreshold(gR, alpha) / (hR + lambda || 1e-9);
      return { thr, leftCount: leftIdx.length, rightCount: rightIdx.length, gL, hL, gR, hR, qL, qR, qChildren, gain, wL, wR, valid };
    });

    const validCands = candidates.filter((c) => c.valid);
    const best = validCands.length
      ? validCands.reduce((a, b) => (b.gain > a.gain ? b : a))
      : null;
    const active = candidates.find((c) => c.thr === manualThreshold) || best || candidates[1];

    const f1 = xs.map((x) => (x < active.thr ? f0 + lr * active.wL : f0 + lr * active.wR));
    const nextGrads = f1.map((f, i) => f - yVals[i]);
    const mseAfter = f1.reduce((acc, f, i) => acc + (f - yVals[i]) ** 2, 0) / f1.length;

    return { f0, grads, hess, parentG, parentH, qParent, mseBefore, candidates, best, active, f1, nextGrads, mseAfter };
  }, [yVals, lr, lambda, alpha, minLeaf, manualThreshold]);

  const stepLabels = [
    "0. Baseline F₀ (mean y)",
    "1. Gradients gᵢ & Hessians hᵢ",
    "2. Evaluate Splits (1.5, 2.5, 3.5)",
    "3. Update Predictions F₁ = F₀ + η·w",
  ];

  const rowsTable = xs.map((x, i) => ({
    x,
    y: yVals[i],
    f0: calc.f0,
    g: calc.grads[i],
    h: calc.hess[i],
    leaf: x < calc.active.thr ? "Left" : "Right",
    w: x < calc.active.thr ? calc.active.wL : calc.active.wR,
    f1: calc.f1[i],
    nextG: calc.nextGrads[i],
  }));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Header & Controls */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <Calculator size={18} color="#2563EB" />
              Mathematical Foundations & Worked Numerical Animation
            </h2>
            <p className="card-desc">
              Exact 4-sample L2 regression engine (Chapter 02–03): inspect gradients, Hessians, soft-thresholding, split gain Q(G,H), and prediction shrinkage interactively.
            </p>
          </div>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            <button
              className="btn btn-primary btn-sm"
              onClick={() => {
                if (step >= 3) setStep(0);
                setPlaying((p) => !p);
              }}
            >
              {playing ? <Pause size={13} /> : <Play size={13} />}
              {playing ? "Pause" : "Play"}
            </button>
            <button
              className="btn btn-sm"
              onClick={() => setStep((s) => (s + 1) % 4)}
            >
              <SkipForward size={13} /> Step
            </button>
            <button
              className="btn btn-sm"
              onClick={() => {
                setPlaying(false);
                setYVals([2, 4, 8, 10]);
                setLr(0.5);
                setLambda(0);
                setAlpha(0);
                setMinLeaf(1);
                setManualThreshold(2.5);
                setStep(3);
              }}
            >
              <RotateCcw size={13} /> Reset Defaults
            </button>
          </div>
        </div>

        {/* Stepper pills */}
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 14 }}>
          {stepLabels.map((lbl, idx) => (
            <button
              key={lbl}
              className={`btn btn-sm ${step === idx ? "btn-primary" : ""}`}
              onClick={() => {
                setPlaying(false);
                setStep(idx);
              }}
            >
              {lbl}
            </button>
          ))}
        </div>

        {/* Live Sliders */}
        <div className="grid-3" style={{ gap: 12 }}>
          <div className="field">
            <div className="field-row">
              <span className="field-label">Learning rate (η)</span>
              <span className="mono">{lr.toFixed(2)}</span>
            </div>
            <input className="range-slider" type="range" min={0.1} max={1.0} step={0.05} value={lr} onChange={(e) => setLr(Number(e.target.value))} />
          </div>
          <div className="field">
            <div className="field-row">
              <span className="field-label">L2 Regularization (λ)</span>
              <span className="mono">{lambda.toFixed(1)}</span>
            </div>
            <input className="range-slider" type="range" min={0} max={10} step={0.5} value={lambda} onChange={(e) => setLambda(Number(e.target.value))} />
          </div>
          <div className="field">
            <div className="field-row">
              <span className="field-label">L1 Penalty (α)</span>
              <span className="mono">{alpha.toFixed(1)}</span>
            </div>
            <input className="range-slider" type="range" min={0} max={8} step={0.5} value={alpha} onChange={(e) => setAlpha(Number(e.target.value))} />
          </div>
          <div className="field">
            <div className="field-row">
              <span className="field-label">Min Samples / Leaf</span>
              <span className="mono">{minLeaf}</span>
            </div>
            <input className="range-slider" type="range" min={1} max={3} step={1} value={minLeaf} onChange={(e) => setMinLeaf(Number(e.target.value))} />
          </div>
          <div className="field">
            <label className="field-label">Active Split Threshold</label>
            <div className="segmented">
              {[1.5, 2.5, 3.5].map((thr) => (
                <button
                  key={thr}
                  className={`segmented-btn ${manualThreshold === thr ? "active" : ""}`}
                  onClick={() => setManualThreshold(thr)}
                >
                  x &lt; {thr}
                </button>
              ))}
            </div>
          </div>
          <div className="field">
            <label className="field-label">Editable Targets (y₁..y₄)</label>
            <div style={{ display: "flex", gap: 6 }}>
              {yVals.map((yv, idx) => (
                <input
                  key={idx}
                  type="number"
                  className="num-input"
                  style={{ width: "100%" }}
                  value={yv}
                  onChange={(e) => {
                    const next = [...yVals];
                    next[idx] = Number(e.target.value) || 0;
                    setYVals(next);
                  }}
                />
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* KPI Summary */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Initial F₀</span>
          <span className="kpi-value">{calc.f0.toFixed(2)}</span>
          <span className="kpi-sub">Mean of y</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Best Threshold</span>
          <span className="kpi-value" style={{ color: "#2563EB" }}>
            {calc.best ? calc.best.thr.toFixed(1) : "None"}
          </span>
          <span className="kpi-sub">
            {calc.best ? `Gain = ${calc.best.gain.toFixed(2)}` : "Rejected by min leaf"}
          </span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">MSE Before</span>
          <span className="kpi-value">{calc.mseBefore.toFixed(2)}</span>
          <span className="kpi-sub">Parent Q = {calc.qParent.toFixed(2)}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">MSE After (η={lr})</span>
          <span className="kpi-value" style={{ color: "#059669" }}>
            {calc.mseAfter.toFixed(2)}
          </span>
          <span className="kpi-sub">
            Δ = {(calc.mseBefore - calc.mseAfter).toFixed(2)} reduction
          </span>
        </div>
      </div>

      {/* Equations + Live Substitution */}
      <div className="grid-2">
        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 10 }}>Core LightGBM Equations</h3>
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <div className="eq-box">
              <strong>Additive Model:</strong> Fₜ(x) = Fₜ₋₁(x) + η · fₜ(x)
            </div>
            <div className="eq-box">
              <strong>L2 Objective:</strong> L = ½(F − y)² &nbsp;|&nbsp; g = F − y &nbsp;|&nbsp; h = 1
            </div>
            <div className="eq-box">
              <strong>Soft-Threshold Leaf Weight:</strong> S(G,α) = sign(G)·max(|G|−α, 0)<br />
              w* = −S(G,α) / (H + λ)
            </div>
            <div className="eq-box" style={{ borderLeftColor: "#059669" }}>
              <strong>Split Score (Active x &lt; {calc.active.thr}):</strong><br />
              Q(L) = {calc.active.qL.toFixed(3)}, Q(R) = {calc.active.qR.toFixed(3)}<br />
              Gain = ½[Q(L)+Q(R)−Q(parent)] = <strong>{calc.active.gain.toFixed(3)}</strong>
            </div>
          </div>
        </div>

        {/* Candidate Gain Chart */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Candidate Split Score Q(L)+Q(R)</h3>
              <p className="card-desc">X-Axis: Split threshold · Y-Axis: Total child score Q(L)+Q(R)</p>
            </div>
          </div>
          <div style={{ height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={calc.candidates} margin={{ top: 10, right: 16, left: 6, bottom: 18 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis
                  dataKey="thr"
                  tickFormatter={(v) => `x < ${v}`}
                  label={{ value: "Candidate Threshold", position: "insideBottom", offset: -10, fill: "#475569", fontSize: 11 }}
                />
                <YAxis label={{ value: "Q(L)+Q(R)", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 11 }} />
                <Tooltip formatter={(val) => Number(val).toFixed(3)} />
                <Bar dataKey="qChildren" radius={[6, 6, 0, 0]}>
                  {calc.candidates.map((c) => (
                    <Cell
                      key={c.thr}
                      fill={
                        !c.valid
                          ? "#CBD5E1"
                          : calc.best && c.thr === calc.best.thr
                          ? "#2563EB"
                          : "#60A5FA"
                      }
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          {!calc.active.valid && (
            <div className="callout callout-warn" style={{ marginTop: 8 }}>
              Candidate x &lt; {calc.active.thr} rejected: left ({calc.active.leftCount}) or right ({calc.active.rightCount}) has fewer than min_leaf={minLeaf} samples.
            </div>
          )}
        </div>
      </div>

      {/* Synchronized Sample Table + Before/After Chart */}
      <div className="grid-2">
        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 10 }}>Synchronized Sample Table</h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>x</th>
                  <th>y</th>
                  <th>F₀</th>
                  <th>g = F₀−y</th>
                  <th>h</th>
                  <th>Leaf</th>
                  {step >= 3 && <th>F₁</th>}
                  {step >= 3 && <th>Next g</th>}
                </tr>
              </thead>
              <tbody>
                {rowsTable.map((r) => (
                  <tr key={r.x}>
                    <td>{r.x}</td>
                    <td><strong>{r.y}</strong></td>
                    <td>{r.f0.toFixed(2)}</td>
                    <td style={{ color: r.g > 0 ? "#DC2626" : "#059669", fontWeight: 600 }}>
                      {step >= 1 ? r.g.toFixed(2) : "—"}
                    </td>
                    <td>{step >= 1 ? r.h : "—"}</td>
                    <td>
                      <span className={`badge ${r.leaf === "Left" ? "badge-blue" : "badge-amber"}`}>
                        {r.leaf}
                      </span>
                    </td>
                    {step >= 3 && <td style={{ color: "#2563EB", fontWeight: 700 }}>{r.f1.toFixed(2)}</td>}
                    {step >= 3 && <td>{r.nextG.toFixed(2)}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 4 }}>Prediction Step Visualization</h3>
          <p className="card-desc" style={{ marginBottom: 10 }}>
            Compare true targets y against baseline F₀ and updated step prediction F₁
          </p>
          <div style={{ height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={rowsTable} margin={{ top: 10, right: 16, left: 6, bottom: 18 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="x" label={{ value: "Feature x", position: "insideBottom", offset: -10, fill: "#475569", fontSize: 11 }} />
                <YAxis label={{ value: "Target / Prediction", angle: -90, position: "insideLeft", fill: "#475569", fontSize: 11 }} />
                <Tooltip />
                <Line type="stepAfter" dataKey="f0" stroke="#94A3B8" strokeDasharray="5 5" name="Baseline F₀" dot={false} />
                {step >= 3 && (
                  <Line type="stepAfter" dataKey="f1" stroke="#2563EB" strokeWidth={3} name="Updated F₁" dot={{ r: 4 }} />
                )}
                <Scatter dataKey="y" fill="#DC2626" name="Actual y" />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Reference Objectives */}
      <div className="card">
        <h3 className="card-title" style={{ marginBottom: 10 }}>Objective Derivatives Reference</h3>
        <div className="grid-3">
          <div className="eq-box" style={{ fontSize: 12 }}>
            <strong>Binary Log Loss</strong><br />
            p = σ(F) = 1 / (1 + e⁻ᶠ)<br />
            g = p − y &nbsp;|&nbsp; h = p(1 − p)<br />
            F₀ = log(pos / neg)
          </div>
          <div className="eq-box" style={{ fontSize: 12, borderLeftColor: "#7C3AED" }}>
            <strong>Multiclass Softmax</strong><br />
            pₖ = exp(Fₖ) / Σⱼ exp(Fⱼ)<br />
            gₖ = pₖ − 1[y=k]<br />
            Diagonal Hessian approx.
          </div>
          <div className="eq-box" style={{ fontSize: 12, borderLeftColor: "#059669" }}>
            <strong>Split Gain Convention</strong><br />
            LightGBM uses Q(L)+Q(R)−Q(P)<br />
            or ½[Q(L)+Q(R)−Q(P)].<br />
            Split accepted if Gain &gt; min_gain.
          </div>
        </div>
      </div>
    </div>
  );
}
