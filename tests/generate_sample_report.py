"""Generates sample_reports/SAMPLE_REPORT.md from actual tool output on sample_photos/."""

from pathlib import Path
from backend.cv_analyzer import CVAnalyzer
from backend.lineup_ranker import rank_lineup
from backend.scoring_engine import score_photo


def main() -> None:
    cv = CVAnalyzer()
    names = [
        "photo_1_lead_outdoor.jpg",
        "photo_2_serious_indoor.jpg",
        "photo_3_sunglasses_backlit.jpg",
    ]
    analyses = []
    for name in names:
        raw = cv.analyze_bytes(Path("sample_photos", name).read_bytes())
        res = score_photo(name, raw)
        analyses.append(res)
        print(f"{name}: {res.likeability_display} | {res.suitability_verdict}")

    lineup = rank_lineup(analyses)
    lead = analyses[0]
    indoor = analyses[1]

    suitable_str = "Yes" if lead.is_suitable else "No"
    safety_str = "Passed" if lead.safety.passed else "Flagged"

    lines = [
        "# DatePe Profile Photo Analyzer — Sample Report",
        "",
        "Generated directly by the DatePe Profile Photo Analyzer (`backend/cv_analyzer.py` + `backend/scoring_engine.py` + `backend/lineup_ranker.py`).",
        "",
        "---",
        "",
        "## Part A: Single Photo Analysis (`sample_photos/photo_1_lead_outdoor.jpg`)",
        "",
        f"- **Suitability Verdict:** {lead.suitability_verdict}",
        f"- **Is Suitable for DatePe:** {suitable_str} ({lead.recommended_slot})",
        f"- **Likeability Rating:** {lead.likeability_display} (Potential with minor polish: {lead.potential_score}/10)",
        f"- **Safety & Moderation:** {safety_str} — {lead.safety.notes}",
        "",
        "### Why This Rating",
        *[f"- {r}" for r in lead.why_this_rating],
        "",
        "### Strengths",
        *[f"- {s}" for s in lead.strengths],
        "",
        "### Weaknesses",
        *[f"- {w}" for w in lead.weaknesses],
        "",
        "### Category Breakdown",
        "| Factor | Score | Weight | Contribution |",
        "| --- | --- | --- | --- |",
        *[
            f"| {c.label} | {c.score}/10 | {int(c.weight * 100)}% | +{c.weighted_contribution:.2f} |"
            for c in lead.categories
        ],
        "",
        "### How to Improve It",
        *[
            f"{i + 1}. **[{a.priority.upper()}] {a.title}** ({a.expected_gain}) — {a.action}"
            for i, a in enumerate(lead.how_to_improve)
        ],
        "",
        "---",
        "",
        "## Part A2: Secondary Single Photo Example (`sample_photos/photo_2_serious_indoor.jpg`)",
        "",
        f"- **Suitability Verdict:** {indoor.suitability_verdict}",
        f"- **Likeability Rating:** {indoor.likeability_display} (Potential with fixes: {indoor.potential_score}/10)",
        "",
        "### Why This Rating",
        *[f"- {r}" for r in indoor.why_this_rating],
        "",
        "### How to Improve It",
        *[
            f"{i + 1}. **[{a.priority.upper()}] {a.title}** ({a.expected_gain}) — {a.action}"
            for i, a in enumerate(indoor.how_to_improve)
        ],
        "",
        "---",
        "",
        "## Part B: Bonus 3-Photo Lineup Comparison (Most Likeable First)",
        "",
        f"**Summary:** {lineup.lineup_summary}",
        "",
        f"**Fairness Note:** {lineup.fairness_note}",
        "",
        *[
            (
                f"### #{r.rank}: `{r.filename}` — **{r.likeability_display}** ({r.recommended_role})\n"
                f"- **Verdict:** {r.analysis.suitability_verdict}\n"
                f"- **Why Ranked #{r.rank}:** {r.why_ranked_here}\n"
                f"- **Top Improvement:** {r.analysis.how_to_improve[0].title} — {r.analysis.how_to_improve[0].action}\n"
            )
            for r in lineup.ranked_photos
        ],
        "### Comparative Explanation",
        *[f"- {n}" for n in lineup.ranking_explanation],
    ]

    Path("sample_reports").mkdir(exist_ok=True)
    Path("sample_reports/SAMPLE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("Successfully wrote sample_reports/SAMPLE_REPORT.md")


if __name__ == "__main__":
    main()
