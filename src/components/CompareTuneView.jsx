import { useState } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
} from "recharts";
import { Scale, Grid3X3, Play } from "lucide-react";
import SubTabs from "./SubTabs";

const COLORS = ["#2563EB", "#7C3AED", "#059669", "#D97706"];

const SUB_TABS = [
  { id: "modes", label: "Mode Score Comparison" },
  { id: "pareto", label: "Pareto (Score vs Time)" },
  { id: "heatmap", label: "2D Sweep Heatmap" },
  { id: "trials", label: "Trial History Table" },
];

export default function CompareTuneView({
  comparison,
  comparing,
  onRunCompare,
  tuneResult,
  tuning,
  onRunTune,
  taskType,
}) {
  const [view, setView] = useState("modes");
  const metricKey = taskType === "classification" ? "accuracy" : taskType === "ranking" ? "ndcg_5" : "r2";
  const metricLabel = taskType === "classification" ? "Accuracy" : taskType === "ranking" ? "NDCG@5" : "R²";
  const models = (comparison?.models || []).filter((m) => !m.error);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <SubTabs items={SUB_TABS} active={view} onChange={setView} />

      {(view === "modes" || view === "pareto") && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <Scale size={18} color="#2563EB" />
                {view === "modes" ? "GBDT vs DART vs RF vs GOSS — Score Comparison" : "Pareto Frontier: Score vs Runtime"}
              </h2>
              <p className="card-desc">Evaluates all 4 LightGBM boosting strategies on identical splits.</p>
            </div>
            <button className="btn btn-primary btn-sm" onClick={onRunCompare} disabled={comparing}>
              {comparing ? <span className="spinner" /> : <Play size={13} />}
              {comparing ? "Comparing…" : "Compare All 4 Modes"}
            </button>
          </div>

          {models.length > 0 ? (
            view === "modes" ? (
              <div style={{ height: 390 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={models} margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="label" />
                    <YAxis domain={[0, "auto"]} label={{ value: metricLabel, angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                    <Tooltip />
                    <Bar dataKey={metricKey} radius={[8, 8, 0, 0]}>
                      {models.map((m, i) => <Cell key={m.mode} fill={COLORS[i % COLORS.length]} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div style={{ height: 390 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 14, right: 24, left: 10, bottom: 24 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="training_time" type="number" tickFormatter={(v) => `${(v * 1000).toFixed(0)}ms`} label={{ value: "Training Time (ms)", position: "insideBottom", offset: -14, fontSize: 12, fill: "#475569" }} />
                    <YAxis dataKey={metricKey} type="number" name={metricLabel} label={{ value: metricLabel, angle: -90, position: "insideLeft", fontSize: 12, fill: "#475569" }} />
                    <Tooltip />
                    <Scatter data={models}>
                      {models.map((m, i) => <Cell key={m.mode} fill={COLORS[i % COLORS.length]} />)}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            )
          ) : (
            <div className="empty-state" style={{ padding: 48 }}>
              Click “Compare All 4 Modes” to benchmark GBDT, DART, RF, and GOSS side by side.
            </div>
          )}
        </div>
      )}

      {(view === "heatmap" || view === "trials") && (
        <div className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">
                <Grid3X3 size={18} color="#7C3AED" />
                {view === "heatmap" ? "2D Hyperparameter Sweep Heatmap" : "Sorted Trial History Table"}
              </h2>
              <p className="card-desc">Real evaluated grid across <code>num_leaves</code> ∈ [7, 15, 31] × <code>learning_rate</code> ∈ [0.03, 0.08, 0.15].</p>
            </div>
            <button className="btn btn-primary btn-sm" onClick={onRunTune} disabled={tuning}>
              {tuning ? <span className="spinner" /> : <Play size={13} />}
              {tuning ? "Sweeping…" : "Run 3×3 Grid Sweep"}
            </button>
          </div>

          {tuneResult?.grid?.length ? (
            view === "heatmap" ? (
              <div className="table-wrap">
                <table className="data-table" style={{ fontSize: 14 }}>
                  <thead>
                    <tr>
                      <th>num_leaves ↓ / lr →</th>
                      {tuneResult.values_y.map((vy) => <th key={vy} style={{ textAlign: "center" }}>lr = {vy}</th>)}
                    </tr>
                  </thead>
                  <tbody>
                    {tuneResult.values_x.map((vx) => (
                      <tr key={vx}>
                        <td><strong>num_leaves = {vx}</strong></td>
                        {tuneResult.values_y.map((vy) => {
                          const cell = tuneResult.grid.find((g) => g.x === vx && g.y === vy);
                          const isBest = tuneResult.best && tuneResult.best.x === vx && tuneResult.best.y === vy;
                          return (
                            <td
                              key={vy}
                              style={{
                                textAlign: "center",
                                padding: "22px 14px",
                                fontSize: 16,
                                fontWeight: 800,
                                background: isBest ? "#2563EB" : "#EFF6FF",
                                color: isBest ? "#FFFFFF" : "#1E3A8A",
                              }}
                            >
                              {cell?.score !== null && cell?.score !== undefined ? cell.score.toFixed(3) : "ERR"}
                              {isBest && " ★"}
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr><th>Trial</th><th>num_leaves</th><th>learning_rate</th><th>{metricLabel}</th><th>Trees</th><th>Time (ms)</th></tr>
                  </thead>
                  <tbody>
                    {[...tuneResult.grid]
                      .filter((g) => g.score !== null && g.score !== undefined)
                      .sort((a, b) => b.score - a.score)
                      .map((g, idx) => (
                        <tr key={idx} className={idx === 0 ? "selected-row" : ""}>
                          <td>#{idx + 1}</td>
                          <td>{g.x}</td>
                          <td>{g.y}</td>
                          <td><strong>{g.score.toFixed(3)}</strong></td>
                          <td>{g.trees}</td>
                          <td>{((g.training_time || 0) * 1000).toFixed(0)}</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            )
          ) : (
            <div className="empty-state" style={{ padding: 48 }}>
              Click “Run 3×3 Grid Sweep” to evaluate real parameter combinations.
            </div>
          )}
        </div>
      )}
    </div>
  );
}
