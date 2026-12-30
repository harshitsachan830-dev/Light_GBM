import { useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Upload,
  RotateCcw,
  AlertTriangle,
  Play,
  Sliders,
  Database,
  Layers,
} from "lucide-react";

function SliderField({ label, value, min, max, step = 1, onChange, hint, format }) {
  return (
    <div className="field">
      <div className="field-row">
        <label className="field-label">{label}</label>
        <input
          type="number"
          className="num-input"
          value={value}
          min={min}
          max={max}
          step={step}
          onChange={(e) => {
            const v = Number(e.target.value);
            if (!Number.isNaN(v)) onChange(v);
          }}
        />
      </div>
      <input
        type="range"
        className="range-slider"
        min={min}
        max={max}
        step={step}
        value={Math.min(max, Math.max(min, Number(value)))}
        onChange={(e) => onChange(Number(e.target.value))}
      />
      {(hint || format) && (
        <div className="field-hint">{hint || format?.(value)}</div>
      )}
    </div>
  );
}

function Section({ title, icon: Icon, defaultOpen = true, children }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="control-section">
      <button
        type="button"
        className="control-section-head"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
      >
        <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
          {Icon && <Icon size={13} />}
          {title}
        </span>
        {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
      </button>
      {open && <div className="control-section-body">{children}</div>}
    </div>
  );
}

export default function ControlsPanel({
  datasets,
  activeDatasetId,
  onSelectDataset,
  onUploadCSV,
  taskType,
  onTaskTypeChange,
  params,
  onParamChange,
  onResetParams,
  onTrain,
  training,
  apiOnline,
}) {
  const warnings = [];
  if (params.max_depth > 0 && params.num_leaves > 2 ** params.max_depth) {
    warnings.push(
      `num_leaves (${params.num_leaves}) > 2^max_depth (${2 ** params.max_depth}). Effective leaves will be capped.`
    );
  }
  if (params.boosting_mode === "goss" && params.top_rate + params.other_rate >= 1) {
    warnings.push("GOSS requires top_rate + other_rate < 1.0.");
  }
  if (params.boosting_mode === "dart" && params.early_stopping_rounds > 0) {
    warnings.push("Early stopping is disabled in DART mode.");
  }
  if (params.boosting_mode === "rf" && (params.bagging_fraction >= 1 || params.bagging_freq === 0)) {
    warnings.push("RF mode auto-applies bagging (0.8 / freq 1) if unset.");
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
      <Section title="Dataset & Task" icon={Database} defaultOpen={true}>
        <div className="field">
          <label className="field-label" htmlFor="ctrl-dataset">Built-in Dataset</label>
          <select
            id="ctrl-dataset"
            className="select"
            value={activeDatasetId}
            onChange={(e) => onSelectDataset(e.target.value)}
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} ({d.row_count} rows)
              </option>
            ))}
            {activeDatasetId === "custom_csv" && (
              <option value="custom_csv">Uploaded CSV</option>
            )}
          </select>
        </div>

        <label className="btn btn-sm" style={{ width: "100%", cursor: "pointer" }}>
          <Upload size={13} /> Upload Custom CSV
          <input
            type="file"
            accept=".csv,text/csv"
            style={{ display: "none" }}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onUploadCSV(file);
              e.target.value = "";
            }}
          />
        </label>

        <div className="field">
          <label className="field-label">Task Mode</label>
          <div className="segmented">
            {[
              { id: "classification", label: "Classify" },
              { id: "regression", label: "Regress" },
              { id: "ranking", label: "Rank" },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                className={`segmented-btn ${taskType === t.id ? "active" : ""}`}
                onClick={() => onTaskTypeChange(t.id)}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        <div className="field">
          <label className="field-label">Boosting Strategy</label>
          <div className="segmented">
            {["gbdt", "dart", "rf", "goss"].map((m) => (
              <button
                key={m}
                type="button"
                className={`segmented-btn ${params.boosting_mode === m ? "active" : ""}`}
                onClick={() => onParamChange("boosting_mode", m)}
              >
                {m.toUpperCase()}
              </button>
            ))}
          </div>
        </div>
      </Section>

      <Section title="Core Hyperparameters" icon={Sliders} defaultOpen={true}>
        <SliderField
          label="n_estimators"
          value={params.n_estimators}
          min={10}
          max={400}
          step={5}
          onChange={(v) => onParamChange("n_estimators", v)}
          hint="Number of boosting rounds"
        />
        <SliderField
          label="learning_rate (η)"
          value={params.learning_rate}
          min={0.005}
          max={0.5}
          step={0.005}
          onChange={(v) => onParamChange("learning_rate", v)}
          hint="Shrinkage per tree"
        />
        <SliderField
          label="num_leaves"
          value={params.num_leaves}
          min={2}
          max={128}
          step={1}
          onChange={(v) => onParamChange("num_leaves", v)}
          hint="Leaf-wise complexity budget"
        />
        <SliderField
          label="max_depth (-1 = unlimited)"
          value={params.max_depth}
          min={-1}
          max={16}
          step={1}
          onChange={(v) => onParamChange("max_depth", v)}
        />
        <SliderField
          label="min_data_in_leaf"
          value={params.min_data_in_leaf}
          min={1}
          max={80}
          step={1}
          onChange={(v) => onParamChange("min_data_in_leaf", v)}
        />
      </Section>

      <Section title="Regularization & Stopping" icon={Layers} defaultOpen={false}>
        <SliderField
          label="lambda_l1 (α)"
          value={params.lambda_l1}
          min={0}
          max={20}
          step={0.2}
          onChange={(v) => onParamChange("lambda_l1", v)}
          hint="L1 soft-thresholding penalty"
        />
        <SliderField
          label="lambda_l2 (λ)"
          value={params.lambda_l2}
          min={0}
          max={20}
          step={0.2}
          onChange={(v) => onParamChange("lambda_l2", v)}
          hint="L2 leaf weight shrinkage"
        />
        <SliderField
          label="min_gain_to_split"
          value={params.min_gain_to_split}
          min={0}
          max={5}
          step={0.1}
          onChange={(v) => onParamChange("min_gain_to_split", v)}
        />
        <SliderField
          label="early_stopping_rounds"
          value={params.early_stopping_rounds}
          min={0}
          max={50}
          step={5}
          onChange={(v) => onParamChange("early_stopping_rounds", v)}
          hint="0 = off; uses validation split"
        />
        {taskType === "regression" && (
          <div className="field">
            <label className="field-label">Regression Objective</label>
            <select
              className="select"
              value={params.objective}
              onChange={(e) => onParamChange("objective", e.target.value)}
            >
              <option value="auto">L2 / Squared Error (default)</option>
              <option value="huber">Huber (robust)</option>
              <option value="quantile">Quantile (median)</option>
            </select>
          </div>
        )}
      </Section>

      <Section title="Sampling, GOSS, DART & Bins" icon={Sliders} defaultOpen={false}>
        <SliderField
          label="feature_fraction"
          value={params.feature_fraction}
          min={0.2}
          max={1.0}
          step={0.05}
          onChange={(v) => onParamChange("feature_fraction", v)}
        />
        {params.boosting_mode !== "goss" && (
          <>
            <SliderField
              label="bagging_fraction"
              value={params.bagging_fraction}
              min={0.2}
              max={1.0}
              step={0.05}
              onChange={(v) => onParamChange("bagging_fraction", v)}
            />
            <SliderField
              label="bagging_freq"
              value={params.bagging_freq}
              min={0}
              max={10}
              step={1}
              onChange={(v) => onParamChange("bagging_freq", v)}
            />
          </>
        )}
        {params.boosting_mode === "goss" && (
          <>
            <SliderField
              label="top_rate (a)"
              value={params.top_rate}
              min={0.05}
              max={0.6}
              step={0.05}
              onChange={(v) => onParamChange("top_rate", v)}
            />
            <SliderField
              label="other_rate (b)"
              value={params.other_rate}
              min={0.05}
              max={0.5}
              step={0.05}
              onChange={(v) => onParamChange("other_rate", v)}
            />
          </>
        )}
        {params.boosting_mode === "dart" && (
          <>
            <SliderField
              label="drop_rate"
              value={params.drop_rate}
              min={0}
              max={0.5}
              step={0.05}
              onChange={(v) => onParamChange("drop_rate", v)}
            />
            <SliderField
              label="skip_drop"
              value={params.skip_drop}
              min={0}
              max={1}
              step={0.05}
              onChange={(v) => onParamChange("skip_drop", v)}
            />
          </>
        )}
        <SliderField
          label="max_bin"
          value={params.max_bin}
          min={7}
          max={255}
          step={4}
          onChange={(v) => onParamChange("max_bin", v)}
          hint="Histogram bins per feature"
        />
        <div className="field-row">
          <label className="field-label">Random Seed</label>
          <input
            type="number"
            className="num-input"
            value={params.seed}
            onChange={(e) => onParamChange("seed", Number(e.target.value) || 42)}
          />
        </div>
      </Section>

      {warnings.map((w, i) => (
        <div key={i} className="callout callout-warn" style={{ fontSize: 11.5 }}>
          <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
          <span>{w}</span>
        </div>
      ))}

      <div style={{ display: "flex", gap: 8 }}>
        <button
          type="button"
          className="btn btn-primary"
          style={{ flex: 1 }}
          onClick={onTrain}
          disabled={training || !apiOnline}
        >
          {training ? <span className="spinner" /> : <Play size={14} />}
          {training ? "Training..." : "Train Model"}
        </button>
        <button
          type="button"
          className="btn btn-icon"
          onClick={onResetParams}
          title="Reset hyperparameters"
          aria-label="Reset hyperparameters"
        >
          <RotateCcw size={14} />
        </button>
      </div>
    </div>
  );
}
