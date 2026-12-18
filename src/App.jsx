import React, { useState } from "react";
import Header from "./components/Header";
import UploadDropzone from "./components/UploadDropzone";
import AnalysisProgress from "./components/AnalysisProgress";
import ScoreDashboard from "./components/ScoreDashboard";
import LineupCompare from "./components/LineupCompare";
import { FairnessModal, SettingsModal } from "./components/MethodologyModal";
import { prepareUploadFile } from "./utils/imagePrepare";

export default function App() {
  const [mode, setMode] = useState("single");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [singleResult, setSingleResult] = useState(null);
  const [showFairness, setShowFairness] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [aiConfig, setAiConfig] = useState({ provider: "", apiKey: "" });

  const handleAnalyzeSingle = async (file) => {
    setError("");
    setLoading(true);
    setSingleResult(null);

    try {
      const prepared = await prepareUploadFile(file, 2.8 * 1024 * 1024);
      const formData = new FormData();
      formData.append("file", prepared);
      if (aiConfig.provider) formData.append("ai_provider", aiConfig.provider);
      if (aiConfig.apiKey) formData.append("api_key", aiConfig.apiKey);

      const response = await fetch("/api/analyze", {
        method: "POST",
        body: formData,
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.detail || "Unable to analyze this photo.");
      }
      setSingleResult(data);
    } catch (err) {
      setError(err.message || "Something went wrong while analyzing the photo.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-shell">
      <Header
        mode={mode}
        setMode={setMode}
        onOpenFairness={() => setShowFairness(true)}
        onOpenSettings={() => setShowSettings(true)}
        hasAiConfigured={Boolean(aiConfig.provider && aiConfig.apiKey)}
      />

      <section className="hero-header">
        <h1>
          Make your first impression <span className="hero-gradient">unmistakably strong</span>
        </h1>
        <p>
          Upload a DatePe profile photo for an instant suitability verdict, research-backed rating out of 10, clear breakdown, and concrete steps to level it up.
        </p>
      </section>

      {mode === "single" ? (
        <>
          {error && <div className="error-banner">{error}</div>}
          {loading ? (
            <AnalysisProgress />
          ) : singleResult ? (
            <ScoreDashboard
              result={singleResult}
              onReset={() => {
                setSingleResult(null);
                setError("");
              }}
            />
          ) : (
            <UploadDropzone onSelectFile={handleAnalyzeSingle} disabled={loading} />
          )}
        </>
      ) : (
        <LineupCompare aiConfig={aiConfig} />
      )}

      {showFairness && <FairnessModal onClose={() => setShowFairness(false)} />}
      {showSettings && (
        <SettingsModal
          aiConfig={aiConfig}
          setAiConfig={setAiConfig}
          onClose={() => setShowSettings(false)}
        />
      )}
    </div>
  );
}
