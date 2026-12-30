import { useState, useMemo } from "react";
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Cell,
} from "recharts";
import { Database, Download, Sparkles, AlertTriangle } from "lucide-react";

const PALETTE = ["#2563EB", "#059669", "#D97706", "#DC2626", "#7C3AED", "#0D9488"];

export default function DatasetView({
  rows,
  columns,
  numericColumns,
  target,
  onTargetChange,
  onImpute,
  onDownloadCSV,
  result,
}) {
  const [selectedFeature, setSelectedFeature] = useState(numericColumns[0] || "");
  const activeFeat = numericColumns.includes(selectedFeature) ? selectedFeature : numericColumns[0] || "";

  const profile = useMemo(() => {
    let totalMissing = 0;
    const cols = columns.map((col) => {
      const vals = rows.map((r) => r[col]);
      const missing = vals.filter((v) => v === null || v === undefined || v === "" || Number.isNaN(v)).length;
      totalMissing += missing;
      const nonNull = vals.filter((v) => v !== null && v !== undefined && v !== "" && !Number.isNaN(v));
      const unique = new Set(nonNull.map(String)).size;
      const isNum = numericColumns.includes(col);
      let min = null;
      let max = null;
      let mean = null;
      let q1 = null;
      let med = null;
      let q3 = null;
      if (isNum && nonNull.length) {
        const nums = nonNull.map(Number).sort((a, b) => a - b);
        min = nums[0];
        max = nums[nums.length - 1];
        mean = nums.reduce((a, b) => a + b, 0) / nums.length;
        q1 = nums[Math.floor(nums.length * 0.25)];
        med = nums[Math.floor(nums.length * 0.5)];
        q3 = nums[Math.floor(nums.length * 0.75)];
      }
      return { col, isNum, unique, missing, pctMissing: rows.length ? (missing / rows.length) * 100 : 0, min, q1, med, q3, max, mean, isConstant: unique <= 1 };
    });
    const constantCols = cols.filter((c) => c.isConstant).map((c) => c.col);
    const idLikeCols = cols.filter((c) => c.col !== target && /(?:^|[_\s-])id$/i.test(c.col)).map((c) => c.col);
    return { cols, totalMissing, constantCols, idLikeCols };
  }, [rows, columns, numericColumns, target]);

  const missingMatrix = useMemo(() => {
    const sample = rows.slice(0, 32);
    return sample.map((r, ri) => ({
      ri,
      cells: columns.slice(0, 10).map((col) => {
        const v = r[col];
        return v === null || v === undefined || v === "" || Number.isNaN(v);
      }),
    }));
  }, [rows, columns]);

  const histogram = useMemo(() => {
    if (!activeFeat) return [];
    const nums = rows.map((r) => Number(r[activeFeat])).filter((v) => Number.isFinite(v));
    if (!nums.length) return [];
    const min = Math.min(...nums);
    const max = Math.max(...nums);
    const bins = 12;
    const step = (max - min || 1) / bins;
    const counts = Array(bins).fill(0);
    nums.forEach((v) => {
      const i = Math.min(bins - 1, Math.floor((v - min) / step));
      counts[i] += 1;
    });
    return counts.map((count, i) => ({
      range: `${(min + i * step).toFixed(1)}`,
      count,
    }));
  }, [rows, activeFeat]);

  const targetDist = useMemo(() => {
    if (!target) return [];
    const counts = new Map();
    rows.forEach((r) => {
      const key = String(r[target] ?? "Missing");
      counts.set(key, (counts.get(key) || 0) + 1);
    });
    return Array.from(counts.entries())
      .slice(0, 12)
      .map(([name, count]) => ({ name, count }));
  }, [rows, target]);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Rows</span>
          <span className="kpi-value">{rows.length.toLocaleString()}</span>
          <span className="kpi-sub">Active dataset</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Columns</span>
          <span className="kpi-value">{columns.length}</span>
          <span className="kpi-sub">{numericColumns.length} numeric</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Missing Cells</span>
          <span className="kpi-value" style={{ color: profile.totalMissing > 0 ? "#D97706" : "#059669" }}>
            {profile.totalMissing}
          </span>
          <span className="kpi-sub">{profile.totalMissing > 0 ? "Native NaN or impute" : "Clean dataset"}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Target Column</span>
          <span className="kpi-value" style={{ fontSize: 18, color: "#2563EB" }}>{target || "—"}</span>
          <span className="kpi-sub">Editable below</span>
        </div>
      </div>

      {/* Preparation Toolbar */}
      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title"><Database size={18} color="#2563EB" /> Dataset Preparation & Quality</h2>
            <p className="card-desc">Inspect schema, handle missing values, switch target column, and export cleaned CSV.</p>
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <label className="field-label">Target:</label>
            <select
              className="select"
              style={{ width: 160 }}
              value={target}
              onChange={(e) => onTargetChange(e.target.value)}
            >
              {columns.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
            <button className="btn btn-sm" onClick={() => onImpute("mean")}>
              <Sparkles size={13} /> Fill Mean
            </button>
            <button className="btn btn-sm" onClick={() => onImpute("median")}>Fill Median</button>
            <button className="btn btn-sm" onClick={() => onImpute("mode")}>Fill Mode</button>
            <button className="btn btn-sm btn-primary" onClick={onDownloadCSV}>
              <Download size={13} /> Export CSV
            </button>
          </div>
        </div>
      </div>

      {/* Data Quality Warnings (Constant & ID-like Leakage) */}
      {(profile.constantCols.length > 0 || profile.idLikeCols.length > 0) && (
        <div className="callout callout-warn">
          <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: 1 }} />
          <div>
            {profile.constantCols.length > 0 && (
              <div><strong>Constant column(s) detected:</strong> {profile.constantCols.join(", ")} (zero variance, add no split gain).</div>
            )}
            {profile.idLikeCols.length > 0 && (
              <div><strong>Possible ID / leakage column(s):</strong> {profile.idLikeCols.join(", ")} (consider excluding from model features).</div>
            )}
          </div>
        </div>
      )}

      {/* Feature Histogram + Target Distribution */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Feature Distribution</h3>
              <p className="card-desc">Histogram of selected numeric feature</p>
            </div>
            <select
              className="select"
              style={{ width: 160 }}
              value={activeFeat}
              onChange={(e) => setSelectedFeature(e.target.value)}
            >
              {numericColumns.map((c) => <option key={c} value={c}>{c}</option>)}
            </select>
          </div>
          <div style={{ height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={histogram} margin={{ top: 8, right: 12, left: 4, bottom: 18 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="range" fontSize={10} label={{ value: `X-Axis: ${activeFeat}`, position: "insideBottom", offset: -10, fontSize: 11, fill: "#475569" }} />
                <YAxis fontSize={10} label={{ value: "Y: Count", angle: -90, position: "insideLeft", fontSize: 11, fill: "#475569" }} />
                <Tooltip />
                <Bar dataKey="count" fill="#2563EB" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Target Distribution</h3>
              <p className="card-desc">Balance across classes / values of <strong>{target}</strong></p>
            </div>
          </div>
          <div style={{ height: 220 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={targetDist} margin={{ top: 8, right: 12, left: 4, bottom: 18 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="name" fontSize={10} label={{ value: `X-Axis: ${target}`, position: "insideBottom", offset: -10, fontSize: 11, fill: "#475569" }} />
                <YAxis fontSize={10} label={{ value: "Y: Rows", angle: -90, position: "insideLeft", fontSize: 11, fill: "#475569" }} />
                <Tooltip />
                <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                  {targetDist.map((d, i) => (
                    <Cell key={d.name} fill={PALETTE[i % PALETTE.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Correlation Heatmap (from real API result) */}
      {result?.correlation && (
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Numeric Feature Correlation Matrix</h3>
              <p className="card-desc">Pearson correlation (−1 red → 0 white → +1 blue)</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Feature</th>
                  {result.correlation.features.map((f) => <th key={f}>{f}</th>)}
                </tr>
              </thead>
              <tbody>
                {result.correlation.features.map((rf, ri) => (
                  <tr key={rf}>
                    <td><strong>{rf}</strong></td>
                    {result.correlation.matrix[ri].map((val, ci) => {
                      const abs = Math.abs(val);
                      const bg = val >= 0
                        ? `rgba(37, 99, 235, ${abs * 0.65})`
                        : `rgba(220, 38, 38, ${abs * 0.65})`;
                      const fg = abs > 0.45 ? "#FFFFFF" : "#0F172A";
                      return (
                        <td key={ci} style={{ background: bg, color: fg, textAlign: "center", fontWeight: 600 }}>
                          {val.toFixed(2)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Missingness Heatmap & Quartile Spread */}
      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Missingness Heatmap (First 32 Rows)</h3>
              <p className="card-desc">Amber = missing (NaN), Teal = present</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table" style={{ fontSize: 10 }}>
              <thead>
                <tr>
                  <th>Row</th>
                  {columns.slice(0, 10).map((col) => (
                    <th key={col} style={{ padding: "5px 6px" }}>{col.length > 8 ? col.slice(0, 8) + "…" : col}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {missingMatrix.slice(0, 16).map((rm) => (
                  <tr key={rm.ri}>
                    <td style={{ padding: "3px 6px" }}>{rm.ri}</td>
                    {rm.cells.map((isMiss, ci) => (
                      <td
                        key={ci}
                        style={{
                          padding: "3px 6px",
                          background: isMiss ? "#F59E0B" : "#CCFBF1",
                          textAlign: "center",
                          fontWeight: 700,
                          color: isMiss ? "#FFFFFF" : "#0F766E",
                        }}
                      >
                        {isMiss ? "NA" : "·"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <h3 className="card-title">Quartile / Box Spread Summary</h3>
              <p className="card-desc">Min, Q1, Median, Q3, and Max across numeric features</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr><th>Feature</th><th>Min</th><th>Q1</th><th>Median</th><th>Q3</th><th>Max</th></tr>
              </thead>
              <tbody>
                {profile.cols.filter((c) => c.isNum).map((c) => (
                  <tr key={c.col}>
                    <td><strong>{c.col}</strong></td>
                    <td>{c.min !== null ? c.min.toFixed(2) : "—"}</td>
                    <td>{c.q1 !== null ? c.q1.toFixed(2) : "—"}</td>
                    <td style={{ color: "#2563EB", fontWeight: 700 }}>{c.med !== null ? c.med.toFixed(2) : "—"}</td>
                    <td>{c.q3 !== null ? c.q3.toFixed(2) : "—"}</td>
                    <td>{c.max !== null ? c.max.toFixed(2) : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Column Profiler Table */}
      <div className="card">
        <h3 className="card-title" style={{ marginBottom: 10 }}>Schema & Column Quality Profiler</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Column</th>
                <th>Type</th>
                <th>Unique</th>
                <th>Missing</th>
                <th>Min</th>
                <th>Mean</th>
                <th>Max</th>
              </tr>
            </thead>
            <tbody>
              {profile.cols.map((c) => (
                <tr key={c.col}>
                  <td><strong>{c.col}</strong>{c.col === target && <span className="badge badge-blue" style={{ marginLeft: 6 }}>Target</span>}</td>
                  <td><span className={`badge ${c.isNum ? "badge-green" : "badge-purple"}`}>{c.isNum ? "Numeric" : "Categorical"}</span></td>
                  <td>{c.unique}</td>
                  <td style={{ color: c.missing > 0 ? "#D97706" : "#059669", fontWeight: 600 }}>
                    {c.missing} ({c.pctMissing.toFixed(1)}%)
                  </td>
                  <td>{c.min !== null ? c.min.toFixed(2) : "—"}</td>
                  <td>{c.mean !== null ? c.mean.toFixed(2) : "—"}</td>
                  <td>{c.max !== null ? c.max.toFixed(2) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
