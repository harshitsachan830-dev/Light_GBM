import { useState, useEffect, useCallback, useRef } from "react";
import Papa from "papaparse";
import {
  LayoutDashboard,
  Database,
  Calculator,
  Cpu,
  Compass,
  GitBranch,
  CheckCircle2,
  Sparkles,
  Scale,
  PanelLeftClose,
  PanelLeftOpen,
  Play,
  AlertCircle,
  Zap,
  Download,
} from "lucide-react";

import ControlsPanel from "./components/ControlsPanel";
import MathLabView from "./components/MathLabView";
import InternalsView from "./components/InternalsView";
import DatasetView from "./components/DatasetView";
import GeometryView from "./components/GeometryView";
import TreeTrainingView from "./components/TreeTrainingView";
import EvaluationView from "./components/EvaluationView";
import ExplainView from "./components/ExplainView";
import CompareTuneView from "./components/CompareTuneView";
import DecisionSurface from "./DecisionSurface";
import "./App.css";

const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");
const apiFetch = (path, options) => fetch(`${API_BASE}${path}`, options);

const DEFAULT_PARAMS = {
  boosting_mode: "gbdt",
  n_estimators: 100,
  learning_rate: 0.08,
  num_leaves: 15,
  max_depth: -1,
  min_data_in_leaf: 10,
  min_sum_hessian_in_leaf: 0.001,
  min_gain_to_split: 0.0,
  lambda_l1: 0.0,
  lambda_l2: 0.0,
  feature_fraction: 1.0,
  bagging_fraction: 1.0,
  bagging_freq: 0,
  top_rate: 0.2,
  other_rate: 0.1,
  max_bin: 255,
  drop_rate: 0.1,
  skip_drop: 0.5,
  early_stopping_rounds: 0,
  objective: "auto",
  seed: 42,
  train_ratio: 0.65,
  valid_ratio: 0.15,
};

const TABS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "dataset", label: "Dataset", icon: Database },
  { id: "math", label: "Mathematics", icon: Calculator },
  { id: "internals", label: "Internals", icon: Cpu },
  { id: "geometry", label: "1D / 2D / 3D", icon: Compass },
  { id: "trees", label: "Trees & Training", icon: GitBranch },
  { id: "evaluation", label: "Evaluation", icon: CheckCircle2 },
  { id: "explain", label: "Explainability", icon: Sparkles },
  { id: "compare", label: "Compare & Tune", icon: Scale },
];

export default function App() {
  const [apiStatus, setApiStatus] = useState({ online: false, version: "" });
  const [datasets, setDatasets] = useState([]);
  const [activeDatasetId, setActiveDatasetId] = useState("customer_churn_medium");
  const [datasetName, setDatasetName] = useState("Customer Churn (Medium)");
  const [imputeNotice, setImputeNotice] = useState("");

  const [rows, setRows] = useState([]);
  const [columns, setColumns] = useState([]);
  const [numericColumns, setNumericColumns] = useState([]);
  const [target, setTarget] = useState("species");
  const [groupColumn, setGroupColumn] = useState(null);
  const [taskType, setTaskType] = useState("classification");
  const [surfaceFeatures, setSurfaceFeatures] = useState([]);

  const [params, setParams] = useState(DEFAULT_PARAMS);
  const [activeTab, setActiveTab] = useState("overview");
  const [learningMode, setLearningMode] = useState("intermediate");

  const [training, setTraining] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [tuning, setTuning] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [tuneResult, setTuneResult] = useState(null);

  // Draggable 30 / 70 split state
  const [leftWidth, setLeftWidth] = useState(310);
  const [controlsOpen, setControlsOpen] = useState(true);
  const [dragging, setDragging] = useState(false);
  const splitRef = useRef(null);
  const didAutoTrain = useRef(false);

  const detectNumericCols = (sampleRows, cols, targetCol, grpCol) =>
    cols.filter((c) => {
      if (c === targetCol || c === grpCol) return false;
      const nonEmpty = sampleRows.map((r) => r[c]).filter((v) => v !== null && v !== undefined && v !== "");
      if (!nonEmpty.length) return false;
      const numCount = nonEmpty.filter((v) => Number.isFinite(Number(v))).length;
      return numCount / nonEmpty.length > 0.7;
    });

  // Check API health & load built-in dataset catalog
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [hRes, dRes] = await Promise.all([
          apiFetch("/api/health"),
          apiFetch("/api/datasets"),
        ]);
        if (!active) return;
        if (!hRes.ok || !dRes.ok) throw new Error("The model API did not respond successfully.");
        const [h, d] = await Promise.all([hRes.json(), dRes.json()]);
        setApiStatus({ online: true, version: h.version || "" });
        setDatasets(d.datasets || []);
      } catch {
        if (!active) return;
        setApiStatus({ online: false, version: "" });
        try {
          const csvRes = await fetch("/customer_churn_medium.csv");
          if (!csvRes.ok) throw new Error("The bundled sample CSV could not be loaded.");
          const parsed = Papa.parse(await csvRes.text(), { header: true, dynamicTyping: true, skipEmptyLines: true });
          const nullTokens = new Set(["", "na", "n/a", "null", "none", "nan"]);
          const sampleRows = parsed.data.map((row) => Object.fromEntries(
            Object.entries(row).map(([key, value]) => [
              key,
              typeof value === "string" && nullTokens.has(value.trim().toLowerCase()) ? null : value,
            ])
          ));
          if (!active) return;
          const cols = Object.keys(sampleRows[0] || {});
          const numCols = detectNumericCols(sampleRows, cols, "churn", null);
          setActiveDatasetId("customer_churn_medium");
          setDatasetName("Customer Churn (Medium, 1,000 rows)");
          setRows(sampleRows);
          setColumns(cols);
          setNumericColumns(numCols);
          setTarget("churn");
          setGroupColumn(null);
          setTaskType("classification");
          setSurfaceFeatures(numCols.slice(0, 2));
        } catch (fallbackError) {
          if (active) setError(fallbackError.message || "Could not load the bundled sample dataset.");
        }
      }
    })();
    return () => { active = false; };
  }, []);

  const loadBuiltinDataset = useCallback(async (id) => {
    setError("");
    try {
      const res = await apiFetch(`/api/datasets/${id}`);
      if (!res.ok) throw new Error("Failed to load dataset");
      const data = await res.json();
      const cols = data.rows.length ? Object.keys(data.rows[0]) : [];
      const numCols = detectNumericCols(data.rows, cols, data.target, data.group_column || null);
      setActiveDatasetId(id);
      setDatasetName(data.name);
      setRows(data.rows);
      setColumns(cols);
      setNumericColumns(numCols);
      setTarget(data.target);
      setGroupColumn(data.group_column || null);
      setTaskType(data.task_type);
      setSurfaceFeatures(numCols.slice(0, 2));
      setResult(null);
      setComparison(null);
      setTuneResult(null);
      return { data, numCols };
    } catch (e) {
      setError(e.message || "Could not load dataset.");
      return null;
    }
  }, []);

  useEffect(() => {
    if (apiStatus.online && !rows.length) {
      loadBuiltinDataset("customer_churn_medium");
    }
  }, [apiStatus.online, rows.length, loadBuiltinDataset]);

  const buildPayload = useCallback(
    (override = {}) => ({
      rows,
      target: override.target ?? target,
      features: override.features ?? numericColumns,
      task_type: override.task_type ?? taskType,
      group_column: override.group_column ?? groupColumn,
      surface_features: override.surface_features ?? surfaceFeatures,
      params: override.params ?? params,
      include_details: true,
    }),
    [rows, target, numericColumns, taskType, groupColumn, surfaceFeatures, params]
  );

  const handleTrain = useCallback(
    async (override = {}) => {
      if (!rows.length || !(override.features ?? numericColumns).length) return;
      setTraining(true);
      setError("");
      try {
        const res = await apiFetch("/api/train", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(buildPayload(override)),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "Training failed.");
        setResult(data);
      } catch (e) {
        setError(e.message || "Training failed.");
      } finally {
        setTraining(false);
      }
    },
    [rows.length, numericColumns, buildPayload]
  );

  // Auto-train Iris once on first load so the dashboard is immediately alive
  useEffect(() => {
    if (apiStatus.online && rows.length && numericColumns.length && !didAutoTrain.current) {
      didAutoTrain.current = true;
      handleTrain();
    }
  }, [apiStatus.online, rows.length, numericColumns.length, handleTrain]);

  const handleCompare = async () => {
    setComparing(true);
    setError("");
    try {
      const res = await apiFetch("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(buildPayload()),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Comparison failed.");
      setComparison(data);
    } catch (e) {
      setError(e.message || "Comparison failed.");
    } finally {
      setComparing(false);
    }
  };

  const handleTune = async () => {
    setTuning(true);
    setError("");
    try {
      const res = await apiFetch("/api/tune", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          base: buildPayload(),
          param_x: "num_leaves",
          values_x: [7, 15, 31],
          param_y: "learning_rate",
          values_y: [0.03, 0.08, 0.15],
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Tuning failed.");
      setTuneResult(data);
    } catch (e) {
      setError(e.message || "Tuning failed.");
    } finally {
      setTuning(false);
    }
  };

  const handleUploadCSV = (file) => {
    Papa.parse(file, {
      header: true,
      dynamicTyping: true,
      skipEmptyLines: true,
      complete: (parsed) => {
        const nullTokens = new Set(["", "na", "n/a", "null", "none", "nan"]);
        const cleanRows = (parsed.data || []).slice(0, 5000).map((row) => {
          const out = {};
          Object.entries(row).forEach(([k, v]) => {
            if (typeof v === "string" && nullTokens.has(v.trim().toLowerCase())) {
              out[k] = null;
            } else {
              out[k] = v;
            }
          });
          return out;
        });
        if (cleanRows.length < 6) {
          setError("CSV needs at least 6 valid rows.");
          return;
        }
        const cols = Object.keys(cleanRows[0]);
        const defaultTarget = cols[cols.length - 1];
        const numCols = detectNumericCols(cleanRows, cols, defaultTarget, null);
        const targetVals = cleanRows.map((r) => r[defaultTarget]).filter((v) => v !== null && v !== undefined);
        const uniqueCount = new Set(targetVals.map(String)).size;
        const isNumTarget = targetVals.every((v) => Number.isFinite(Number(v)));
        const inferredTask = isNumTarget && uniqueCount > 12 ? "regression" : "classification";

        setActiveDatasetId("custom_csv");
        setDatasetName(file.name.replace(/\.csv$/i, ""));
        setRows(cleanRows);
        setColumns(cols);
        setNumericColumns(numCols);
        setTarget(defaultTarget);
        setGroupColumn(null);
        setTaskType(inferredTask);
        setSurfaceFeatures(numCols.slice(0, 2));
        setResult(null);
        setComparison(null);
        setTuneResult(null);
        setImputeNotice("");
        setError("");
      },
      error: (err) => setError(`CSV parse error: ${err.message}`),
    });
  };

  const isMissingCell = (v) =>
    v === null || v === undefined || v === "" || (typeof v === "number" && Number.isNaN(v));

  const missingCount = rows.reduce(
    (sum, r) => sum + columns.reduce((cs, col) => cs + (isMissingCell(r[col]) ? 1 : 0), 0),
    0
  );

  const handleImpute = (strategy) => {
    if (!rows.length) return;
    const fillMap = {};
    columns.forEach((col) => {
      const vals = rows.map((r) => r[col]).filter((v) => !isMissingCell(v));
      if (!vals.length) return;
      if (numericColumns.includes(col)) {
        const nums = vals.map(Number).filter(Number.isFinite).sort((a, b) => a - b);
        if (!nums.length) return;
        if (strategy === "mean") fillMap[col] = Number((nums.reduce((a, b) => a + b, 0) / nums.length).toFixed(4));
        else if (strategy === "median") fillMap[col] = nums[Math.floor(nums.length / 2)];
        else {
          const counts = new Map();
          nums.forEach((n) => counts.set(n, (counts.get(n) || 0) + 1));
          fillMap[col] = Array.from(counts.entries()).sort((a, b) => b[1] - a[1])[0][0];
        }
      } else {
        const counts = new Map();
        vals.forEach((v) => counts.set(String(v), (counts.get(String(v)) || 0) + 1));
        fillMap[col] = Array.from(counts.entries()).sort((a, b) => b[1] - a[1])[0][0];
      }
    });
    let filled = 0;
    const nextRows = rows.map((r) => {
      const copy = { ...r };
      columns.forEach((col) => {
        if (isMissingCell(copy[col]) && fillMap[col] !== undefined) {
          copy[col] = fillMap[col];
          filled += 1;
        }
      });
      return copy;
    });
    setRows(nextRows);
    setImputeNotice(`Filled ${filled} missing cell${filled === 1 ? "" : "s"} using ${strategy.toUpperCase()} imputation.`);
  };

  const handleDownloadCSV = () => {
    const csv = Papa.unparse(rows);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${datasetName.toLowerCase().replace(/\s+/g, "_")}_cleaned.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleDownloadJSON = () => {
    if (!result) return;
    const report = {
      dataset: datasetName,
      task_type: taskType,
      learning_mode: learningMode,
      params,
      metrics: {
        accuracy: result.accuracy,
        f1: result.f1,
        roc_auc: result.roc_auc,
        log_loss: result.log_loss,
        brier: result.brier,
        r2: result.r2,
        rmse: result.rmse,
        mae: result.mae,
        ndcg_5: result.ndcg_5,
      },
      trees: result.trees,
      best_iteration: result.best_iteration,
      training_time: result.training_time,
    };
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${datasetName.toLowerCase().replace(/\s+/g, "_")}_lightgbm_report.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Drag handler for divider
  useEffect(() => {
    if (!dragging) return undefined;
    const onMove = (e) => {
      const rect = splitRef.current?.getBoundingClientRect();
      if (!rect) return;
      const w = Math.max(250, Math.min(520, e.clientX - rect.left));
      setLeftWidth(w);
    };
    const onUp = () => setDragging(false);
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [dragging]);

  const primaryMetricLabel =
    taskType === "classification" ? "Test Accuracy" : taskType === "ranking" ? "NDCG@5" : "Test R²";
  const primaryMetricValue = result
    ? taskType === "classification"
      ? `${(result.accuracy * 100).toFixed(1)}%`
      : taskType === "ranking"
      ? result.ndcg_5.toFixed(3)
      : result.r2.toFixed(3)
    : "—";

  const overlayPoints = rows
    .slice(0, 180)
    .map((r) => ({
      x: Number(r[result?.surface?.x_feature]),
      y: Number(r[result?.surface?.y_feature]),
      label: String(r[target] ?? ""),
    }))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));

  return (
    <div className="lab-shell">
      {/* Top Header */}
      <header className="lab-header">
        <div className="brand-cluster">
          <button
            type="button"
            className="btn btn-icon btn-ghost"
            onClick={() => setControlsOpen((o) => !o)}
            title={controlsOpen ? "Collapse controls" : "Show controls"}
            aria-label={controlsOpen ? "Collapse controls" : "Show controls"}
          >
            {controlsOpen ? <PanelLeftClose size={17} /> : <PanelLeftOpen size={17} />}
          </button>
          <div className="brand-mark">
            <Zap size={18} strokeWidth={2.5} />
          </div>
          <div>
            <h1 className="brand-title">LightGBM Interactive Lab</h1>
            <div className="brand-subtitle">Model Mind · High-Contrast ML Visualization Suite</div>
          </div>
        </div>

        <div className="header-meta">
          <span className="badge badge-blue">{datasetName}</span>
          <span className="badge badge-purple">{taskType.toUpperCase()}</span>
          <span className="badge badge-amber">{params.boosting_mode.toUpperCase()}</span>
          <span className={`badge ${apiStatus.online ? "badge-green" : "badge-red"}`}>
            <span className={`status-dot ${apiStatus.online ? "online" : "offline"}`} />
            {apiStatus.online ? `LightGBM ${apiStatus.version}` : "API Offline"}
          </span>
        </div>

        <div className="header-actions">
          <div className="segmented" style={{ width: 220 }} title="Learning mode">
            {["beginner", "intermediate", "advanced"].map((m) => (
              <button
                key={m}
                type="button"
                className={`segmented-btn ${learningMode === m ? "active" : ""}`}
                onClick={() => setLearningMode(m)}
                style={{ textTransform: "capitalize" }}
              >
                {m.slice(0, 5)}
              </button>
            ))}
          </div>
          {result && (
            <button className="btn btn-sm" onClick={handleDownloadJSON} title="Export JSON Report">
              <Download size={13} /> JSON
            </button>
          )}
          <button
            className="btn btn-primary btn-sm"
            onClick={async () => {
              await handleTrain();
              handleCompare();
            }}
            disabled={training || !apiStatus.online}
          >
            {training ? <span className="spinner" /> : <Play size={13} />}
            Train & Compare
          </button>
        </div>
      </header>

      {/* Main Draggable 30 / 70 Split */}
      <div className="workspace-split" ref={splitRef}>
        {controlsOpen && (
          <>
            <aside className="left-controls-pane" style={{ width: leftWidth }}>
              <ControlsPanel
                datasets={datasets}
                activeDatasetId={activeDatasetId}
                onSelectDataset={loadBuiltinDataset}
                onUploadCSV={handleUploadCSV}
                taskType={taskType}
                onTaskTypeChange={(t) => {
                  setTaskType(t);
                  setResult(null);
                }}
                params={params}
                onParamChange={(k, v) => setParams((prev) => ({ ...prev, [k]: v }))}
                onResetParams={() => setParams(DEFAULT_PARAMS)}
                onTrain={() => handleTrain()}
                training={training}
                apiOnline={apiStatus.online}
              />
            </aside>
            <div
              className={`split-divider ${dragging ? "dragging" : ""}`}
              onMouseDown={() => setDragging(true)}
              title="Drag to resize controls panel"
            />
          </>
        )}

        <main className="right-results-pane">
          {/* Navigation Tabs */}
          <nav className="tabs-bar" aria-label="Lab modules">
            {TABS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                className={`tab-btn ${activeTab === id ? "active" : ""}`}
                onClick={() => setActiveTab(id)}
              >
                <Icon size={14} />
                {label}
              </button>
            ))}
          </nav>

          {/* Scrollable Results Content */}
          <div className="results-scroll">
            {error && (
              <div className="callout callout-error">
                <AlertCircle size={15} style={{ flexShrink: 0, marginTop: 1 }} />
                <span>{error}</span>
              </div>
            )}

            {result?.warnings?.map((w, i) => (
              <div key={i} className="callout callout-warn">
                <AlertCircle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
                <span>{w}</span>
              </div>
            ))}

            {missingCount > 0 && (
              <div className="callout callout-warn" style={{ alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
                <span>
                  <strong>{missingCount} missing value{missingCount === 1 ? "" : "s"} detected</strong> in <strong>{datasetName}</strong>. LightGBM can handle NaNs natively, or fill them right now:
                </span>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  <button className="btn btn-sm" onClick={() => handleImpute("mean")}>Fill Mean</button>
                  <button className="btn btn-sm" onClick={() => handleImpute("median")}>Fill Median</button>
                  <button className="btn btn-sm" onClick={() => handleImpute("mode")}>Fill Mode</button>
                  <a className="btn btn-sm" href="/customer_churn_medium.csv" download>Sample CSV</a>
                </div>
              </div>
            )}

            {imputeNotice && missingCount === 0 && (
              <div className="callout callout-success" style={{ alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10 }}>
                <span>{imputeNotice}</span>
                <button className="btn btn-sm" onClick={handleDownloadCSV}>Download Cleaned CSV</button>
              </div>
            )}

            {learningMode === "beginner" && (
              <div className="callout callout-info">
                <span>
                  <strong>Guided Beginner Tip:</strong> Start with the <strong>Mathematics</strong> tab to watch one tree split step-by-step, then explore <strong>1D / 2D / 3D</strong> to see how LightGBM draws axis-aligned regions.
                </span>
              </div>
            )}

            {activeTab === "overview" && (
              <>
                <div className="kpi-grid">
                  <div className="kpi-card">
                    <span className="kpi-label">{primaryMetricLabel}</span>
                    <span className="kpi-value" style={{ color: "#2563EB" }}>{primaryMetricValue}</span>
                    <span className="kpi-sub">Held-out test split</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">{taskType === "classification" ? "Log Loss" : "RMSE"}</span>
                    <span className="kpi-value">
                      {result ? (taskType === "classification" ? result.log_loss.toFixed(3) : (result.rmse ?? 0).toFixed(3)) : "—"}
                    </span>
                    <span className="kpi-sub">Lower is better</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Trees Built</span>
                    <span className="kpi-value">{result ? result.trees : "—"}</span>
                    <span className="kpi-sub">Best iter: {result?.best_iteration ?? "—"}</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Training Time</span>
                    <span className="kpi-value">{result ? `${(result.training_time * 1000).toFixed(0)}ms` : "—"}</span>
                    <span className="kpi-sub">{result?.samples ?? rows.length} total rows</span>
                  </div>
                  <div className="kpi-card">
                    <span className="kpi-label">Features</span>
                    <span className="kpi-value">{numericColumns.length}</span>
                    <span className="kpi-sub">Mode: {params.boosting_mode.toUpperCase()}</span>
                  </div>
                </div>

                {/* Hero Overview Card: Live 3D Decision Surface */}
                <div className="card">
                  <div className="card-header">
                    <div>
                      <h2 className="card-title">Live 3D Response Surface & Feature Space</h2>
                      <p className="card-desc">
                        Interactive LightGBM decision surface with labeled X/Y/Z axes. Switch tabs above to explore Mathematics, Internals, 1D/2D/3D Geometry, Trees, Evaluation, Explainability, and Hyperparameter Tuning.
                      </p>
                    </div>
                    <button className="btn btn-sm" onClick={() => setActiveTab("geometry")}>
                      Open Full 1D/2D/3D Explorer →
                    </button>
                  </div>
                  <DecisionSurface surface={result?.surface} points={overlayPoints} height={410} />
                </div>

                {/* Quick Jump Module Cards */}
                <div className="grid-3">
                  <div className="card" style={{ cursor: "pointer" }} onClick={() => setActiveTab("math")}>
                    <h3 className="card-title"><Calculator size={16} color="#2563EB" /> Math Walkthrough</h3>
                    <p className="card-desc">Interactive 4-sample L2 regression animation with gradients, Hessians, and live split gain.</p>
                  </div>
                  <div className="card" style={{ cursor: "pointer" }} onClick={() => setActiveTab("internals")}>
                    <h3 className="card-title"><Cpu size={16} color="#7C3AED" /> Algorithm Internals</h3>
                    <p className="card-desc">Histograms, subtraction trick, leaf-wise vs depth-wise growth, GOSS & EFB matrices.</p>
                  </div>
                  <div className="card" style={{ cursor: "pointer" }} onClick={() => setActiveTab("evaluation")}>
                    <h3 className="card-title"><CheckCircle2 size={16} color="#059669" /> Evaluation Suite</h3>
                    <p className="card-desc">Confusion matrix, ROC/PR curves, live threshold explorer, calibration & residuals.</p>
                  </div>
                </div>
              </>
            )}

            {activeTab === "dataset" && (
              <DatasetView
                rows={rows}
                columns={columns}
                numericColumns={numericColumns}
                target={target}
                onTargetChange={(t) => {
                  setTarget(t);
                  setNumericColumns(detectNumericCols(rows, columns, t, groupColumn));
                }}
                onImpute={handleImpute}
                onDownloadCSV={handleDownloadCSV}
                result={result}
              />
            )}

            {activeTab === "math" && <MathLabView />}

            {activeTab === "internals" && <InternalsView />}

            {activeTab === "geometry" && (
              <GeometryView
                result={result}
                rows={rows}
                target={target}
                numericColumns={numericColumns}
                surfaceFeatures={surfaceFeatures}
                onSurfaceFeaturesChange={(sf) => {
                  setSurfaceFeatures(sf);
                  handleTrain({ surface_features: sf });
                }}
              />
            )}

            {activeTab === "trees" && <TreeTrainingView result={result} />}

            {activeTab === "evaluation" && <EvaluationView result={result} />}

            {activeTab === "explain" && <ExplainView result={result} />}

            {activeTab === "compare" && (
              <CompareTuneView
                comparison={comparison}
                comparing={comparing}
                onRunCompare={handleCompare}
                tuneResult={tuneResult}
                tuning={tuning}
                onRunTune={handleTune}
                taskType={taskType}
              />
            )}
          </div>
        </main>
      </div>
    </div>
  );
}
