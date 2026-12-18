import React, { useRef, useState } from "react";
import { Award, Download, Images, RefreshCw, ShieldCheck, Sparkles, Upload } from "lucide-react";
import AnalysisProgress from "./AnalysisProgress";
import { buildLineupMarkdown, downloadTextFile } from "../utils/reportExport";
import { prepareUploadFile } from "../utils/imagePrepare";

export default function LineupCompare({ aiConfig }) {
  const [slots, setSlots] = useState([null, null, null]);
  const [previews, setPreviews] = useState([null, null, null]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [lineupResult, setLineupResult] = useState(null);
  const inputRefs = [useRef(null), useRef(null), useRef(null)];

  const handleSlotFile = (index, file) => {
    if (!file || !file.type.startsWith("image/")) return;
    const nextSlots = [...slots];
    nextSlots[index] = file;
    setSlots(nextSlots);

    const reader = new FileReader();
    reader.onload = () => {
      setPreviews((prev) => {
        const copy = [...prev];
        copy[index] = reader.result;
        return copy;
      });
    };
    reader.readAsDataURL(file);
  };

  const readyCount = slots.filter(Boolean).length;

  const handleCompare = async () => {
    const selected = slots.filter(Boolean);
    if (selected.length < 2) {
      setError("Please upload 3 photos (minimum 2) to rank your lineup.");
      return;
    }
    setError("");
    setLoading(true);
    setLineupResult(null);

    try {
      const prepared = await Promise.all(
        selected.map((f) => prepareUploadFile(f, 1.1 * 1024 * 1024))
      );
      const form = new FormData();
      prepared.forEach((f) => form.append("files", f));
      if (aiConfig?.provider) form.append("ai_provider", aiConfig.provider);
      if (aiConfig?.apiKey) form.append("api_key", aiConfig.apiKey);

      const resp = await fetch("/api/analyze-lineup", {
        method: "POST",
        body: form,
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || "Failed to analyze lineup.");
      }
      setLineupResult(data);
    } catch (err) {
      setError(err.message || "Unexpected error analyzing lineup.");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSlots([null, null, null]);
    setPreviews([null, null, null]);
    setLineupResult(null);
    setError("");
  };

  if (loading) {
    return <AnalysisProgress label="Rating & ordering your 3 photos by likeability..." />;
  }

  return (
    <div className="section-stack">
      {error && <div className="error-banner">{error}</div>}

      {!lineupResult ? (
        <div className="card">
          <div style={{ marginBottom: 16 }}>
            <h2 style={{ fontSize: "1.25rem", marginBottom: 4 }}>
              Bonus: 3-Photo Likeability Ranker
            </h2>
            <p style={{ margin: 0, color: "var(--dp-text-muted)", fontSize: "0.9rem" }}>
              Upload 3 different photos of yourself. DatePe rates each photo independently out of 10, orders them most likeable first, and explains why—with zero face recognition.
            </p>
          </div>

          <div className="lineup-upload-grid">
            {[0, 1, 2].map((idx) => (
              <div
                key={idx}
                className="slot-picker"
                role="button"
                tabIndex={0}
                onClick={() => inputRefs[idx].current?.click()}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") inputRefs[idx].current?.click();
                }}
              >
                <input
                  ref={inputRefs[idx]}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => {
                    handleSlotFile(idx, e.target.files?.[0]);
                    e.target.value = "";
                  }}
                />
                {previews[idx] ? (
                  <>
                    <img src={previews[idx]} alt={`Photo ${idx + 1}`} />
                    <div style={{ fontWeight: 700, fontSize: "0.86rem" }}>
                      {slots[idx]?.name}
                    </div>
                    <div style={{ fontSize: "0.76rem", color: "var(--dp-rose-dark)" }}>
                      Click to replace
                    </div>
                  </>
                ) : (
                  <>
                    <div className="dropzone-icon" style={{ width: 46, height: 46 }}>
                      <Upload size={20} />
                    </div>
                    <div style={{ fontWeight: 700 }}>Photo {idx + 1}</div>
                    <div style={{ fontSize: "0.8rem", color: "var(--dp-text-muted)" }}>
                      Click to select image
                    </div>
                  </>
                )}
              </div>
            ))}
          </div>

          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12 }}>
            <span className="fairness-chip">
              <ShieldCheck size={14} color="#10946a" />
              Treated as the same user's photos as given · No face recognition
            </span>
            <button
              type="button"
              className="primary-btn"
              disabled={readyCount < 2}
              onClick={handleCompare}
            >
              <Images size={16} />
              Rank {readyCount}/3 Photos by Likeability
            </button>
          </div>
        </div>
      ) : (
        <>
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 14, flexWrap: "wrap" }}>
              <div>
                <span className="tier-pill tier-lead">
                  <Award size={15} />
                  Lineup Ranked Most Likeable First
                </span>
                <h2 style={{ fontSize: "1.35rem", marginBottom: 6 }}>
                  {lineupResult.lineup_summary}
                </h2>
                <p style={{ margin: 0, color: "var(--dp-text-muted)", fontSize: "0.88rem" }}>
                  {lineupResult.fairness_note}
                </p>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button type="button" className="ghost-btn" onClick={handleReset}>
                  <RefreshCw size={15} />
                  New Lineup
                </button>
                <button
                  type="button"
                  className="primary-btn"
                  onClick={() =>
                    downloadTextFile("datepe-lineup-report.md", buildLineupMarkdown(lineupResult))
                  }
                >
                  <Download size={15} />
                  Export Lineup Report
                </button>
              </div>
            </div>

            <ul className="list-clean" style={{ marginTop: 14 }}>
              {lineupResult.ranking_explanation.map((note, idx) => (
                <li key={idx}>
                  <Sparkles size={15} color="#ff3b6b" style={{ flexShrink: 0, marginTop: 3 }} />
                  <span>{note}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="ranked-cards">
            {lineupResult.ranked_photos.map((entry) => (
              <article key={entry.rank} className={`rank-card rank-${entry.rank}`}>
                <div className="rank-banner">
                  <span>#{entry.rank} · {entry.rank === 1 ? "Best Lead Photo" : entry.rank === 2 ? "Runner-Up" : "3rd Place"}</span>
                  <span>{entry.likeability_display}</span>
                </div>
                {entry.analysis.preview_data_url && (
                  <img
                    className="rank-img"
                    src={entry.analysis.preview_data_url}
                    alt={entry.filename}
                  />
                )}
                <div className="rank-body">
                  <div>
                    <div style={{ fontWeight: 800, fontSize: "0.98rem" }}>{entry.filename}</div>
                    <div style={{ fontSize: "0.8rem", fontWeight: 700, color: "var(--dp-rose-dark)", marginTop: 2 }}>
                      {entry.recommended_role}
                    </div>
                  </div>
                  <p style={{ margin: 0, fontSize: "0.86rem", color: "var(--dp-text-muted)" }}>
                    {entry.why_ranked_here}
                  </p>
                  <div style={{ borderTop: "1px solid var(--dp-border)", paddingTop: 10 }}>
                    {entry.analysis.categories.slice(0, 4).map((c) => (
                      <div key={c.key} style={{ display: "flex", justifyContent: "space-between", fontSize: "0.8rem", marginBottom: 4 }}>
                        <span>{c.label}</span>
                        <strong>{c.score.toFixed(1)}/10</strong>
                      </div>
                    ))}
                  </div>
                  <div style={{ background: "#fff8f9", padding: "9px 11px", borderRadius: 10, fontSize: "0.8rem" }}>
                    <strong>Top fix:</strong> {entry.analysis.how_to_improve[0]?.title} — {entry.analysis.how_to_improve[0]?.action}
                  </div>
                </div>
              </article>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
