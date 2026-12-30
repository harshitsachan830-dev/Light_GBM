import { useState, useMemo } from "react";
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ReferenceLine,
} from "recharts";
import { CheckCircle2, SlidersHorizontal } from "lucide-react";
import SubTabs from "./SubTabs";

export default function EvaluationView({ result }) {
  const [normCM, setNormCM] = useState(false);
  const [threshold, setThreshold] = useState(0.5);
  const [clsView, setClsView] = useState("confusion");
  const [regView, setRegView] = useState("actual");
  const [rankView, setRankView] = useState("ndcg");

  const threshStats = useMemo(() => {
    const probs = result?.test_probabilities || [];
    if (!probs.length) return null;
    let tp = 0, fp = 0, tn = 0, fn = 0;
    probs.forEach(({ y_true, prob }) => {
      const pred = prob >= threshold ? 1 : 0;
      if (pred === 1 && y_true === 1) tp += 1;
      else if (pred === 1 && y_true === 0) fp += 1;
      else if (pred === 0 && y_true === 0) tn += 1;
      else fn += 1;
    });
    const prec = tp + fp ? tp / (tp + fp) : 0;
    const rec = tp + fn ? tp / (tp + fn) : 0;
    const f1 = prec + rec ? (2 * prec * rec) / (prec + rec) : 0;
    return { tp, fp, tn, fn, prec, rec, f1, posRate: (tp + fp) / probs.length };
  }, [result, threshold]);

  if (!result) {
    return (
      <div className="empty-state">
        <CheckCircle2 size={32} color="#2563EB" />
        <strong>No evaluation results yet</strong>
        <span>Train a model to inspect confusion matrices, ROC/PR curves, threshold tuning, calibration, and residuals.</span>
      </div>
    );
  }

  // Ranking Evaluation
  if (result.task_type === "ranking") {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div className="kpi-grid">
          <div className="kpi-card"><span className="kpi-label">NDCG@1</span><span className="kpi-value">{result.ndcg_1.toFixed(3)}</span></div>
          <div className="kpi-card"><span className="kpi-label">NDCG@3</span><span className="kpi-value">{result.ndcg_3.toFixed(3)}</span></div>
          <div className="kpi-card"><span className="kpi-label">NDCG@5</span><span className="kpi-value" style={{ color: "#2563EB" }}>{result.ndcg_5.toFixed(3)}</span></div>
        </div>
        <SubTabs
          items={[
            { id: "ndcg", label: "NDCG@k Curve" },
            { id: "queries", label: "Per-Query Ordering" },
          ]}
          active={rankView}
          onChange={setRankView}
        />
        {rankView === "ndcg" && (
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 10 }}>Ranking Curve: NDCG@k</h2>
            <div style={{ height: 390 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={result.ndcg_by_k} margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="k" tickFormatter={(k) => `NDCG@${k}`} label={{ value: "Cutoff k", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                  <YAxis domain={[0, 1]} label={{ value: "Score", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                  <Tooltip />
                  <Bar dataKey="ndcg" fill="#2563EB" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
        {rankView === "queries" && (
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 10 }}>Per-Query Document Ordering (Held-Out Test Queries)</h2>
            <div className="grid-2">
              {(result.ranking_queries || []).slice(0, 4).map((q) => (
                <div key={q.query_id} className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr><th colSpan={3}>Query #{q.query_id}</th></tr>
                      <tr><th>Rank</th><th>Score</th><th>Relevance</th></tr>
                    </thead>
                    <tbody>
                      {q.docs.slice(0, 6).map((d) => (
                        <tr key={d.rank}>
                          <td>#{d.rank}</td>
                          <td>{d.score.toFixed(3)}</td>
                          <td><span className={`badge ${d.relevance >= 2 ? "badge-green" : "badge-amber"}`}>rel = {d.relevance}</span></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    );
  }

  // Regression Evaluation
  if (result.task_type === "regression") {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
        <div className="kpi-grid">
          <div className="kpi-card"><span className="kpi-label">R² (Test)</span><span className="kpi-value" style={{ color: "#2563EB" }}>{result.r2.toFixed(3)}</span></div>
          <div className="kpi-card"><span className="kpi-label">RMSE</span><span className="kpi-value">{result.rmse.toFixed(3)}</span></div>
          <div className="kpi-card"><span className="kpi-label">MAE</span><span className="kpi-value">{result.mae.toFixed(3)}</span></div>
          <div className="kpi-card"><span className="kpi-label">MSE</span><span className="kpi-value">{result.mse.toFixed(3)}</span></div>
        </div>
        <SubTabs
          items={[
            { id: "actual", label: "Actual vs Predicted" },
            { id: "resid", label: "Residuals vs Predicted" },
            { id: "hist", label: "Residual Histogram" },
            { id: "qq", label: "Normal Q-Q Plot" },
          ]}
          active={regView}
          onChange={setRegView}
        />

        {regView === "actual" && (
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 10 }}>Actual vs Predicted</h2>
            <div style={{ height: 420 }}>
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="actual" type="number" name="Actual" label={{ value: "Actual y", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                  <YAxis dataKey="predicted" type="number" name="Predicted" label={{ value: "Predicted ŷ", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                  <Tooltip />
                  <Scatter data={result.residuals} fill="#2563EB" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {regView === "resid" && (
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 10 }}>Residuals vs Predicted</h2>
            <div style={{ height: 420 }}>
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="predicted" type="number" name="Predicted" label={{ value: "Predicted ŷ", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                  <YAxis dataKey="residual" type="number" name="Residual" label={{ value: "Residual (y−ŷ)", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                  <ReferenceLine y={0} stroke="#DC2626" strokeDasharray="4 4" />
                  <Tooltip />
                  <Scatter data={result.residuals} fill="#D97706" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {regView === "hist" && (
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 10 }}>Residual Distribution Histogram</h2>
            <div style={{ height: 420 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={result.residual_hist} margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="bin" fontSize={11} label={{ value: "Residual Bin", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                  <YAxis label={{ value: "Count", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#7C3AED" radius={[5, 5, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}

        {regView === "qq" && (
          <div className="card">
            <h2 className="card-title" style={{ marginBottom: 10 }}>Normal Q-Q Plot (Standardized Residuals)</h2>
            <div style={{ height: 420 }}>
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="theoretical" type="number" name="Theoretical" label={{ value: "Theoretical Quantiles", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                  <YAxis dataKey="sample" type="number" name="Sample" label={{ value: "Std. Residuals", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                  <Tooltip />
                  <Scatter data={result.qq_plot || []} fill="#0D9488" />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>
    );
  }

  // Classification Evaluation
  const cm = result.confusion_matrix || [];
  const classes = result.class_names || [];
  const errorsOnly = (result.predictions || []).filter((p) => !p.correct).slice(0, 30);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="kpi-grid">
        <div className="kpi-card"><span className="kpi-label">Test Accuracy</span><span className="kpi-value" style={{ color: "#2563EB" }}>{(result.accuracy * 100).toFixed(1)}%</span></div>
        <div className="kpi-card"><span className="kpi-label">Macro F1</span><span className="kpi-value">{result.f1.toFixed(3)}</span></div>
        <div className="kpi-card"><span className="kpi-label">ROC-AUC</span><span className="kpi-value" style={{ color: "#059669" }}>{result.roc_auc.toFixed(3)}</span></div>
        <div className="kpi-card"><span className="kpi-label">Log Loss</span><span className="kpi-value">{result.log_loss.toFixed(3)}</span></div>
        <div className="kpi-card"><span className="kpi-label">Brier Score</span><span className="kpi-value">{result.brier.toFixed(3)}</span></div>
      </div>

      <SubTabs
        items={[
          { id: "confusion", label: "Confusion Matrix" },
          { id: "threshold", label: "Threshold Explorer" },
          { id: "roc", label: `ROC Curve (AUC ${result.roc_auc.toFixed(2)})` },
          { id: "pr", label: `PR Curve (AP ${result.pr_auc.toFixed(2)})` },
          { id: "calibration", label: "Calibration Curve" },
          { id: "errors", label: `Error Explorer (${errorsOnly.length})` },
        ]}
        active={clsView}
        onChange={setClsView}
      />

      {clsView === "confusion" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Confusion Matrix (Held-Out Test)</h2>
              <p className="card-desc">n = {result.test_samples} test rows</p>
            </div>
            <div className="segmented" style={{ width: 180 }}>
              <button className={`segmented-btn ${!normCM ? "active" : ""}`} onClick={() => setNormCM(false)}>Counts</button>
              <button className={`segmented-btn ${normCM ? "active" : ""}`} onClick={() => setNormCM(true)}>Normalized</button>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table" style={{ fontSize: 14 }}>
              <thead>
                <tr>
                  <th>Actual ↓ / Pred →</th>
                  {classes.map((c) => <th key={c} style={{ textAlign: "center" }}>{c}</th>)}
                </tr>
              </thead>
              <tbody>
                {cm.map((row, ri) => {
                  const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                  return (
                    <tr key={ri}>
                      <td><strong>{classes[ri]}</strong></td>
                      {row.map((val, ci) => {
                        const frac = val / rowSum;
                        const isDiag = ri === ci;
                        return (
                          <td
                            key={ci}
                            style={{
                              padding: "22px 16px",
                              background: isDiag ? `rgba(37,99,235,${0.12 + frac * 0.6})` : val > 0 ? `rgba(220,38,38,${0.1 + frac * 0.48})` : "#FFFFFF",
                              color: frac > 0.5 && isDiag ? "#FFFFFF" : "#0F172A",
                              fontWeight: 800,
                              fontSize: 18,
                              textAlign: "center",
                            }}
                          >
                            {normCM ? `${(frac * 100).toFixed(1)}%` : val}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {clsView === "threshold" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title"><SlidersHorizontal size={18} color="#2563EB" /> Live Threshold Explorer</h2>
              <p className="card-desc">Adjust decision threshold without retraining (instant precision/recall tradeoff).</p>
            </div>
          </div>
          <div className="field" style={{ marginBottom: 18 }}>
            <div className="field-row">
              <span className="field-label">Probability Threshold</span>
              <span className="mono" style={{ fontWeight: 800, fontSize: 18, color: "#2563EB" }}>{threshold.toFixed(2)}</span>
            </div>
            <input className="range-slider" type="range" min={0.05} max={0.95} step={0.01} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
          </div>
          {threshStats && (
            <div className="kpi-grid">
              <div className="kpi-card"><span className="kpi-label">True Positives (TP)</span><span className="kpi-value" style={{ color: "#059669" }}>{threshStats.tp}</span></div>
              <div className="kpi-card"><span className="kpi-label">False Positives (FP)</span><span className="kpi-value" style={{ color: "#DC2626" }}>{threshStats.fp}</span></div>
              <div className="kpi-card"><span className="kpi-label">False Negatives (FN)</span><span className="kpi-value" style={{ color: "#D97706" }}>{threshStats.fn}</span></div>
              <div className="kpi-card"><span className="kpi-label">True Negatives (TN)</span><span className="kpi-value" style={{ color: "#2563EB" }}>{threshStats.tn}</span></div>
              <div className="kpi-card"><span className="kpi-label">Precision / Recall / F1</span><span className="kpi-value" style={{ fontSize: 16 }}>{threshStats.prec.toFixed(2)} / {threshStats.rec.toFixed(2)} / {threshStats.f1.toFixed(2)}</span></div>
            </div>
          )}
        </div>
      )}

      {clsView === "roc" && (
        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 8 }}>ROC Curve (AUC = {result.roc_auc.toFixed(3)})</h2>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={result.roc_curve} margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="fpr" type="number" domain={[0, 1]} label={{ value: "False Positive Rate (FPR)", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis domain={[0, 1]} label={{ value: "True Positive Rate (TPR)", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip formatter={(v) => Number(v).toFixed(3)} />
                <Line type="monotone" dataKey="tpr" stroke="#2563EB" strokeWidth={3} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {clsView === "pr" && (
        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 8 }}>Precision-Recall Curve (AP = {result.pr_auc.toFixed(3)})</h2>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={result.pr_curve} margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="recall" type="number" domain={[0, 1]} label={{ value: "Recall", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis domain={[0, 1]} label={{ value: "Precision", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip formatter={(v) => Number(v).toFixed(3)} />
                <Line type="monotone" dataKey="precision" stroke="#059669" strokeWidth={3} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {clsView === "calibration" && (
        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 8 }}>Calibration / Reliability Curve (Brier = {result.brier.toFixed(3)})</h2>
          <div style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={result.calibration_curve} margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="bin_mean" type="number" domain={[0, 1]} label={{ value: "Mean Predicted Probability", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                <YAxis domain={[0, 1]} label={{ value: "True Positive Fraction", angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                <Tooltip formatter={(v) => Number(v).toFixed(3)} />
                <Line type="monotone" dataKey="true_frac" stroke="#7C3AED" strokeWidth={3} dot={{ r: 5 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {clsView === "errors" && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Error Explorer (Misclassified Examples)</h2>
              <p className="card-desc">{errorsOnly.length} errors displayed across full dataset predictions.</p>
            </div>
          </div>
          {errorsOnly.length === 0 ? (
            <div className="callout callout-success">Perfect classification — 0 misclassified rows!</div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr><th>Row #</th><th>Actual</th><th>Predicted</th><th>Confidence</th></tr>
                </thead>
                <tbody>
                  {errorsOnly.map((e) => (
                    <tr key={e.row_index}>
                      <td>{e.row_index}</td>
                      <td><span className="badge badge-blue">{e.actual}</span></td>
                      <td><span className="badge badge-red">{e.prediction}</span></td>
                      <td>{(e.confidence * 100).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
