import React, { useRef, useState } from "react";
import { ShieldCheck, Sparkles, UploadCloud } from "lucide-react";

export default function UploadDropzone({ onSelectFile, disabled }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (files) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    if (!file.type.startsWith("image/")) {
      alert("Please choose a valid image file (JPG, PNG, or WebP).");
      return;
    }
    onSelectFile(file);
  };

  return (
    <div className="card">
      <div
        className={`dropzone ${dragging ? "dragging" : ""}`}
        role="button"
        tabIndex={0}
        onClick={() => !disabled && inputRef.current?.click()}
        onKeyDown={(e) => {
          if ((e.key === "Enter" || e.key === " ") && !disabled) {
            inputRef.current?.click();
          }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (!disabled) handleFiles(e.dataTransfer.files);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/*"
          hidden
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <div className="dropzone-icon">
          <UploadCloud size={28} />
        </div>
        <h3>Drop your profile photo here or click to upload</h3>
        <p>
          Supports JPG, PNG, and WebP up to 15 MB. Analyzed locally in seconds—never stored or used for face recognition.
        </p>
        <button type="button" className="primary-btn" disabled={disabled}>
          <Sparkles size={16} />
          Choose Photo to Analyze
        </button>
      </div>

      <div className="fairness-strip">
        <span className="fairness-chip">
          <ShieldCheck size={14} color="#10946a" />
          Never judges looks, skin tone, age, or gender
        </span>
        <span className="fairness-chip">No face recognition</span>
        <span className="fairness-chip">Research-backed rubric (Photofeeler & Hinge)</span>
      </div>
    </div>
  );
}
