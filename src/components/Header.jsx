import React from "react";
import { Heart, Images, Scale, Settings2, Sparkles } from "lucide-react";

export default function Header({
  mode,
  setMode,
  onOpenFairness,
  onOpenSettings,
  hasAiConfigured,
}) {
  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-logo" aria-hidden="true">
          <Heart size={20} fill="currentColor" />
        </div>
        <div>
          <div className="brand-title">
            DatePe <span className="brand-pill">Photo Analyzer</span>
          </div>
          <div className="brand-sub">
            Ruvox Technologies · Honest, Fair First-Impression Feedback
          </div>
        </div>
      </div>

      <div className="topbar-actions">
        <nav className="mode-tabs" aria-label="Analyzer mode">
          <button
            type="button"
            className={`mode-tab ${mode === "single" ? "active" : ""}`}
            onClick={() => setMode("single")}
          >
            <Sparkles size={15} />
            Single Photo
          </button>
          <button
            type="button"
            className={`mode-tab ${mode === "lineup" ? "active" : ""}`}
            onClick={() => setMode("lineup")}
          >
            <Images size={15} />
            3-Photo Lineup
            <span className="bonus-badge">Bonus</span>
          </button>
        </nav>

        <button type="button" className="ghost-btn" onClick={onOpenFairness}>
          <Scale size={15} />
          Rubric & Fairness
        </button>

        <button type="button" className="ghost-btn" onClick={onOpenSettings}>
          <Settings2 size={15} />
          {hasAiConfigured ? "Vision AI: On" : "Vision AI (Optional)"}
        </button>
      </div>
    </header>
  );
}
