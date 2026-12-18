/**
 * Exports a clean Markdown or JSON Sample Report directly from an analysis result.
 */

export function buildSinglePhotoMarkdown(report) {
  const lines = [
    `# DatePe Profile Photo Analysis Report`,
    ``,
    `- **File:** ${report.filename}`,
    `- **Suitability Verdict:** ${report.suitability_verdict}`,
    `- **Likeability Rating:** ${report.likeability_display} (Potential with fixes: ${report.potential_score.toFixed(1)}/10)`,
    `- **Recommended Profile Slot:** ${report.recommended_slot}`,
    `- **Analysis Engine:** ${report.analysis_mode}`,
    `- **Safety Check:** ${report.safety.passed ? "Passed" : "Flagged"} — ${report.safety.notes}`,
    ``,
    `## 1. Why This Rating`,
    ...report.why_this_rating.map((r) => `- ${r}`),
    ``,
    `## 2. Strengths`,
    ...report.strengths.map((s) => `- ${s}`),
    ``,
    `## 3. Weaknesses`,
    ...report.weaknesses.map((w) => `- ${w}`),
    ``,
    `## 4. Category Breakdown`,
    `| Category | Score | Weight | Contribution |`,
    `| --- | --- | --- | --- |`,
    ...report.categories.map(
      (c) =>
        `| ${c.label} | ${c.score.toFixed(1)}/10 | ${Math.round(c.weight * 100)}% | +${c.weighted_contribution.toFixed(2)} |`
    ),
    ``,
    `## 5. How to Improve It`,
    ...report.how_to_improve.map(
      (a, idx) =>
        `${idx + 1}. **[${a.priority.toUpperCase()}] ${a.title}** (${a.expected_gain})\n   - ${a.action}`
    ),
    ``,
    `## 6. Fairness & Signal Audit`,
    `- **Skin-Tone Fairness Mode:** ${report.fairness.skin_tone_fairness_mode}`,
    `- **Face Recognition Used:** ${report.fairness.identity_or_recognition_used ? "Yes" : "No"}`,
    `- **Dimensions:** ${report.cv_metrics.width}x${report.cv_metrics.height}px (${report.cv_metrics.aspect_ratio})`,
    `- **Face Sharpness (Laplacian):** ${report.cv_metrics.face_sharpness_laplacian}`,
    `- **Backlight Ratio:** ${report.cv_metrics.backlight_ratio}x`,
  ];
  return lines.join("\n");
}

export function buildLineupMarkdown(lineup) {
  const lines = [
    `# DatePe 3-Photo Lineup Comparison Report`,
    ``,
    `- **Summary:** ${lineup.lineup_summary}`,
    `- **Fairness Note:** ${lineup.fairness_note}`,
    ``,
    `## Ranking Order (Most Likeable First)`,
    ...lineup.ranked_photos.flatMap((entry) => [
      `### #${entry.rank}: ${entry.filename} — ${entry.likeability_display}`,
      `- **Recommended Role:** ${entry.recommended_role}`,
      `- **Verdict:** ${entry.analysis.suitability_verdict}`,
      `- **Why Ranked #${entry.rank}:** ${entry.why_ranked_here}`,
      `- **Top Fix:** ${entry.analysis.how_to_improve[0]?.title || "None"} — ${entry.analysis.how_to_improve[0]?.action || ""}`,
      ``,
    ]),
    `## Comparative Notes`,
    ...lineup.ranking_explanation.map((n) => `- ${n}`),
  ];
  return lines.join("\n");
}

export function downloadTextFile(filename, content, mimeType = "text/markdown") {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}
