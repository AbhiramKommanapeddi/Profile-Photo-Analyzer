import React, { useState } from "react";
import { Scale, Settings2, X } from "lucide-react";

export function FairnessModal({ onClose }) {
  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true">
      <div className="modal-card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 14 }}>
          <h3 style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Scale size={20} color="#ff3b6b" />
            Scoring Rubric & Fairness Architecture
          </h3>
          <button type="button" className="ghost-btn" onClick={onClose} style={{ padding: 6 }}>
            <X size={16} />
          </button>
        </div>

        <p style={{ fontSize: "0.9rem", color: "var(--dp-text-muted)" }}>
          DatePe's scoring weights are anchored in large-scale dating photo studies (Photofeeler first-impression datasets and Hinge profile research):
        </p>

        <ul className="list-clean" style={{ marginBottom: 16 }}>
          <li><strong>22% Face Visibility & Clarity:</strong> Clear solo framing, visible eyes (penalizes opaque sunglasses, not clear glasses).</li>
          <li><strong>20% Expression & Eye Contact:</strong> Genuine smile & direct gaze build approachability and trust.</li>
          <li><strong>18% Lighting & Exposure:</strong> Balanced natural light without harsh backlighting or blown highlights.</li>
          <li><strong>15% Sharpness & Resolution:</strong> Focus measured specifically on the face ROI so portrait bokeh is rewarded, not penalized.</li>
          <li><strong>13% Pose, Framing & Dimensions:</strong> Mobile-friendly portrait aspect ratio, proper headroom, natural camera angle.</li>
          <li><strong>12% Background & Authenticity:</strong> Uncluttered setting, natural textures, no screenshot bars or heavy AI smoothing.</li>
        </ul>

        <div style={{ background: "#f4fbf8", border: "1px solid #ccecdf", borderRadius: 14, padding: 14 }}>
          <strong style={{ color: "#10946a" }}>How We Prevent Unfair Scoring</strong>
          <ul className="list-clean" style={{ fontSize: "0.85rem" }}>
            <li><strong>Zero attractiveness or demographic scoring:</strong> Only presentation, lighting, framing, and clarity are measured.</li>
            <li><strong>Skin-tone-fair lighting math:</strong> Evaluates LAB contrast, highlight clipping, shadow crushing, and backlight contrast ratio rather than raw pixel brightness—so darker skin tones are never flagged as "underexposed".</li>
            <li><strong>Cultural & accessibility respect:</strong> Clear prescription glasses and cultural/religious headwear that leave the face visible are never penalized.</li>
            <li><strong>No face recognition:</strong> No facial embeddings or identity tracking are ever computed.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}

export function SettingsModal({ aiConfig, setAiConfig, onClose }) {
  const [provider, setProvider] = useState(aiConfig.provider || "");
  const [apiKey, setApiKey] = useState(aiConfig.apiKey || "");

  const handleSave = (e) => {
    e.preventDefault();
    setAiConfig({ provider, apiKey: apiKey.trim() });
    onClose();
  };

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true">
      <div className="modal-card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
          <h3 style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Settings2 size={20} color="#ff3b6b" />
            Optional Vision AI Enhancement
          </h3>
          <button type="button" className="ghost-btn" onClick={onClose} style={{ padding: 6 }}>
            <X size={16} />
          </button>
        </div>

        <p style={{ fontSize: "0.88rem", color: "var(--dp-text-muted)" }}>
          DatePe runs a complete deterministic OpenCV + Pillow pipeline locally by default. Optionally supply a Gemini or OpenAI key to enable Stage-2 semantic scene & safety checks (always reconciled against CV rules).
        </p>

        <form onSubmit={handleSave} style={{ display: "flex", flexDirection: "column", gap: 14, marginTop: 14 }}>
          <label style={{ fontSize: "0.86rem", fontWeight: 600 }}>
            Vision Provider
            <select
              className="input-field"
              value={provider}
              onChange={(e) => setProvider(e.target.value)}
            >
              <option value="">Off (Deterministic CV Engine Only)</option>
              <option value="gemini">Google Gemini (gemini-2.0-flash)</option>
              <option value="openai">OpenAI (gpt-4o-mini)</option>
            </select>
          </label>

          {provider && (
            <label style={{ fontSize: "0.86rem", fontWeight: 600 }}>
              API Key (sent per-request, never stored on disk)
              <input
                type="password"
                className="input-field"
                placeholder={`Enter ${provider === "gemini" ? "Gemini" : "OpenAI"} API key...`}
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
              />
            </label>
          )}

          <div style={{ display: "flex", justifyContent: "flex-end", gap: 10 }}>
            <button type="button" className="ghost-btn" onClick={onClose}>
              Cancel
            </button>
            <button type="submit" className="primary-btn">
              Save Preferences
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
