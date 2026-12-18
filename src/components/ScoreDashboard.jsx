import React, { useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { buildSinglePhotoMarkdown, downloadTextFile } from "../utils/reportExport";

export default function ScoreDashboard({ result, onReset }) {
  const [showAudit, setShowAudit] = useState(false);

  const tierIcon =
    result.suitability_tier === "avoid" ? (
      <AlertTriangle size={16} />
    ) : (
      <CheckCircle2 size={16} />
    );

  const handleExportMd = () => {
    const md = buildSinglePhotoMarkdown(result);
    downloadTextFile(`datepe-report-${result.filename.replace(/\.[^.]+$/, "")}.md`, md);
  };

  return (
    <div className="results-grid">
      {/* Left Column: Photo Preview & Quick Telemetry */}
      <aside className="section-stack">
        <div className="card" style={{ padding: 14 }}>
          <div className="photo-preview-frame">
            {result.preview_data_url ? (
              <img src={result.preview_data_url} alt={result.filename} />
            ) : null}
            <div className="slot-overlay-badge">
              <span>{result.recommended_slot}</span>
              <span>{result.likeability_display}</span>
            </div>
          </div>

          <div className="telemetry-grid">
            <div className="telemetry-item">
              <div className="telemetry-label">Dimensions</div>
              <div className="telemetry-val">
                {result.cv_metrics.width}×{result.cv_metrics.height} ({result.cv_metrics.aspect_ratio})
              </div>
            </div>
            <div className="telemetry-item">
              <div className="telemetry-label">Faces / Area</div>
              <div className="telemetry-val">
                {result.cv_metrics.faces_detected} face · {result.cv_metrics.primary_face_area_pct}%
              </div>
            </div>
            <div className="telemetry-item">
              <div className="telemetry-label">Face Sharpness</div>
              <div className="telemetry-val">
                {result.cv_metrics.face_sharpness_laplacian} Lap.
              </div>
            </div>
            <div className="telemetry-item">
              <div className="telemetry-label">Backlight Ratio</div>
              <div className="telemetry-val">
                {result.cv_metrics.backlight_ratio}x
              </div>
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, marginTop: 14, flexWrap: "wrap" }}>
            <button type="button" className="ghost-btn" style={{ flex: 1, justifyContent: "center" }} onClick={onReset}>
              <RefreshCw size={15} />
              Analyze Another
            </button>
            <button type="button" className="primary-btn" style={{ flex: 1, justifyContent: "center", padding: "9px 14px" }} onClick={handleExportMd}>
              <Download size={15} />
              Export Report
            </button>
          </div>
        </div>

        {/* Safety & Fairness Card */}
        <div className="card" style={{ padding: 16 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700, marginBottom: 8 }}>
            <ShieldCheck size={18} color={result.safety.passed ? "#10946a" : "#cf2a42"} />
            Safety & Fairness Guardrails
          </div>
          <p style={{ margin: "0 0 10px", fontSize: "0.84rem", color: "var(--dp-text-muted)" }}>
            {result.safety.notes}
          </p>
          <div style={{ fontSize: "0.78rem", color: "var(--dp-text-muted)", borderTop: "1px solid var(--dp-border)", paddingTop: 10 }}>
            <strong>Fairness mode:</strong> {result.fairness.skin_tone_fairness_mode}. Zero face recognition or attractiveness scoring used.
          </div>
        </div>
      </aside>

      {/* Right Column: Verdict, Rating, Why, How to Improve */}
      <div className="section-stack">
        {/* 1 & 2. Suitability + Likeability Rating */}
        <section className="card verdict-card">
          <div style={{ flex: 1, minWidth: 240 }}>
            <span className={`tier-pill tier-${result.suitability_tier}`}>
              {tierIcon}
              {result.is_suitable ? "Suitable for DatePe" : "Not Recommended for DatePe"}
            </span>
            <h2 className="verdict-title">{result.suitability_verdict}</h2>
            <p style={{ margin: 0, color: "var(--dp-text-muted)", fontSize: "0.94rem" }}>
              {result.executive_summary}
            </p>
          </div>

          <div className="score-dial">
            <div className="score-big">{result.likeability_display}</div>
            <div className="score-sub">Likeability Rating</div>
            {result.potential_score > result.likeability_score && (
              <div className="potential-pill">
                Up to {result.potential_score.toFixed(1)}/10 with fixes
              </div>
            )}
          </div>
        </section>

        {/* 3. Why That Rating */}
        <section className="card">
          <h3 style={{ fontSize: "1.1rem", marginBottom: 10 }}>Why It Got {result.likeability_display}</h3>
          <ul className="list-clean" style={{ marginTop: 0 }}>
            {result.why_this_rating.map((reason, idx) => (
              <li key={idx}>
                <Sparkles size={16} color="#ff3b6b" style={{ flexShrink: 0, marginTop: 3 }} />
                <span>{reason}</span>
              </li>
            ))}
          </ul>

          <div className="two-col" style={{ marginTop: 18 }}>
            <div style={{ background: "#f5fcf9", border: "1px solid #d4f0e4", borderRadius: 14, padding: 14 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 7, fontWeight: 700, color: "#10946a" }}>
                <ThumbsUp size={16} />
                What Works Well
              </div>
              <ul className="list-clean">
                {result.strengths.map((s, idx) => (
                  <li key={idx}>
                    <CheckCircle2 size={15} color="#10946a" style={{ flexShrink: 0, marginTop: 3 }} />
                    <span>{s}</span>
                  </li>
                ))}
              </ul>
            </div>

            <div style={{ background: "#fff8f9", border: "1px solid #f7d9e0", borderRadius: 14, padding: 14 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 7, fontWeight: 700, color: "#cf2a42" }}>
                <ThumbsDown size={16} />
                What Holds It Back
              </div>
              <ul className="list-clean">
                {result.weaknesses.map((w, idx) => (
                  <li key={idx}>
                    <AlertTriangle size={15} color="#cf2a42" style={{ flexShrink: 0, marginTop: 3 }} />
                    <span>{w}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>

        {/* Weighted Category Breakdown */}
        <section className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <h3 style={{ fontSize: "1.08rem" }}>Signal Breakdown (6 Weighted Factors)</h3>
            <span style={{ fontSize: "0.8rem", color: "var(--dp-text-muted)" }}>
              Engine: {result.analysis_mode === "hybrid_cv_plus_vision_ai" ? "Hybrid CV + Vision AI" : "Deterministic CV Engine"}
            </span>
          </div>

          <div className="categories-grid">
            {result.categories.map((cat) => (
              <div key={cat.key} className="cat-card">
                <div className="cat-header">
                  <div>
                    <div className="cat-name">{cat.label}</div>
                    <div className="cat-weight">Weight: {Math.round(cat.weight * 100)}%</div>
                  </div>
                  <div className="cat-score-num">{cat.score.toFixed(1)}/10</div>
                </div>
                <div className="bar-track">
                  <div
                    className={`bar-fill bar-${cat.status}`}
                    style={{ width: `${Math.min(100, cat.score * 10)}%` }}
                  />
                </div>
                <p className="cat-evidence">{cat.evidence[0]}</p>
              </div>
            ))}
          </div>
        </section>

        {/* 4. Concrete Action Plan to Improve */}
        <section className="card">
          <h3 style={{ fontSize: "1.1rem" }}>How to Raise Your Score</h3>
          <p style={{ margin: "4px 0 0", fontSize: "0.88rem", color: "var(--dp-text-muted)" }}>
            Concrete changes prioritized by impact on dating app first impressions.
          </p>
          <div className="action-list">
            {result.how_to_improve.map((item, idx) => (
              <div key={idx} className="action-item">
                <div>
                  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
                    <span className={`prio-badge prio-${item.priority}`}>{item.priority} impact</span>
                    <span style={{ fontSize: "0.78rem", color: "var(--dp-text-muted)", fontWeight: 600 }}>
                      {item.category}
                    </span>
                  </div>
                  <div style={{ fontWeight: 700, fontSize: "0.95rem", marginBottom: 3 }}>
                    {item.title}
                  </div>
                  <div style={{ fontSize: "0.86rem", color: "var(--dp-text-muted)" }}>
                    {item.action}
                  </div>
                </div>
                <span className="gain-badge">
                  <ArrowUpRight size={13} style={{ verticalAlign: "text-bottom", marginRight: 2 }} />
                  {item.expected_gain}
                </span>
              </div>
            ))}
          </div>
        </section>

        {/* Signal Audit & Rule Reconciliation Drawer */}
        <section className="card">
          <button
            type="button"
            onClick={() => setShowAudit((v) => !v)}
            style={{
              width: "100%",
              background: "transparent",
              border: "none",
              padding: 0,
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              color: "var(--dp-text)",
            }}
          >
            <span style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700, fontSize: "0.98rem" }}>
              <Cpu size={17} color="#ff3b6b" />
              CV + Rule Reconciliation Audit ({result.signal_audit.length} checks)
            </span>
            {showAudit ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
          </button>

          {showAudit && (
            <div style={{ overflowX: "auto" }}>
              <table className="audit-table">
                <thead>
                  <tr>
                    <th>Signal</th>
                    <th>Deterministic CV Metric</th>
                    <th>Vision AI</th>
                    <th>Final Decision & Guardrail</th>
                  </tr>
                </thead>
                <tbody>
                  {result.signal_audit.map((entry, idx) => (
                    <tr key={idx}>
                      <td><strong>{entry.signal}</strong></td>
                      <td><code>{entry.cv_measurement}</code></td>
                      <td>{entry.vision_ai_assessment || "— (Offline CV)"}</td>
                      <td>
                        <div><strong>{entry.final_decision}</strong></div>
                        <div style={{ color: "var(--dp-text-muted)", marginTop: 2 }}>
                          {entry.reconciliation_note}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
