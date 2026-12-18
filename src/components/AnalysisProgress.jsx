import React, { useEffect, useState } from "react";
import { CheckCircle2, Loader2 } from "lucide-react";

const STEPS = [
  "Reading image dimensions, orientation, and EXIF metadata",
  "Running OpenCV face, eye visibility, sharpness, and lighting checks",
  "Checking background separation, framing, and skin-tone-fair contrast",
  "Reconciling signals against DatePe suitability rules & building action plan",
];

export default function AnalysisProgress({ label = "Analyzing your photo..." }) {
  const [stepIdx, setStepIdx] = useState(0);

  useEffect(() => {
    const timer = setInterval(() => {
      setStepIdx((prev) => (prev < STEPS.length - 1 ? prev + 1 : prev));
    }, 450);
    return () => clearInterval(timer);
  }, []);

  return (
    <div className="card loading-card" aria-live="polite">
      <div className="spinner-ring" />
      <h3>{label}</h3>
      <p style={{ color: "var(--dp-text-muted)", fontSize: "0.9rem", marginTop: 6 }}>
        Combining deterministic computer-vision checks with DatePe's research rubric.
      </p>
      <div className="step-pills">
        {STEPS.map((text, idx) => {
          const isDone = idx < stepIdx;
          const isActive = idx === stepIdx;
          return (
            <div
              key={text}
              className={`step-pill ${isDone ? "done" : isActive ? "active" : ""}`}
            >
              {isDone ? (
                <CheckCircle2 size={16} />
              ) : (
                <Loader2 size={16} className={isActive ? "spin" : ""} />
              )}
              <span>{text}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
}
