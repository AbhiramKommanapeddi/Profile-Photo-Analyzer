"""Bonus Feature: Multi-Photo Lineup Ranker (3 Photos).

Rates each uploaded photo independently out of 10 using the same fair rubric,
orders them from most likeable to least likeable, and explains the comparative
differences in pose, framing, lighting, expression, and clarity.
Zero face recognition or cross-photo identity matching is performed.
"""

from typing import List

from .schemas import LineupComparisonResponse, PhotoAnalysisResponse, RankedPhotoEntry


def rank_lineup(analyses: List[PhotoAnalysisResponse]) -> LineupComparisonResponse:
    """Sort independent photo analyses by likeability descending and explain rank."""
    indexed = list(enumerate(analyses))
    # Sort by likeability_score desc, then face_visibility + expression tie-breaker
    indexed.sort(
        key=lambda item: (
            item[1].likeability_score,
            sum(
                c.score
                for c in item[1].categories
                if c.key in ("face_visibility", "expression_eye_contact")
            ),
        ),
        reverse=True,
    )

    ranked_entries: List[RankedPhotoEntry] = []
    top_analysis = indexed[0][1]

    for rank_pos, (orig_idx, item) in enumerate(indexed, start=1):
        role = _assign_lineup_role(rank_pos, item)
        why_here = _compare_to_neighbors(rank_pos, item, top_analysis)
        ranked_entries.append(
            RankedPhotoEntry(
                rank=rank_pos,
                original_index=orig_idx,
                filename=item.filename,
                likeability_score=item.likeability_score,
                likeability_display=item.likeability_display,
                suitability_tier=item.suitability_tier,
                recommended_role=role,
                why_ranked_here=why_here,
                analysis=item,
            )
        )

    ranking_explanation = _build_overall_comparison(ranked_entries)
    top = ranked_entries[0]
    bottom = ranked_entries[-1]
    spread = round(top.likeability_score - bottom.likeability_score, 1)

    lineup_summary = (
        f"Best Lead Photo: {top.filename} ({top.likeability_display}). "
        f"Across your {len(ranked_entries)} photos, scores span {bottom.likeability_display} to "
        f"{top.likeability_display} (a {spread:.1f}-point spread driven by presentation, lighting, and expression)."
    )

    return LineupComparisonResponse(
        total_photos=len(ranked_entries),
        ranked_photos=ranked_entries,
        lineup_summary=lineup_summary,
        ranking_explanation=ranking_explanation,
        fairness_note=(
            "All photos were treated as belonging to the same user as provided. "
            "Each photo was scored independently on presentation, lighting, framing, expression, and clarity "
            "with zero face recognition or identity verification."
        ),
    )


def _assign_lineup_role(rank_pos: int, item: PhotoAnalysisResponse) -> str:
    if not item.is_suitable or item.suitability_tier == "avoid":
        return "Do Not Use — Replace with Stronger Photo"
    if rank_pos == 1:
        return "Slot 1 — Primary Lead Photo"
    if rank_pos == 2:
        return "Slot 2 — Supporting Profile Photo"
    if item.suitability_tier == "secondary":
        return "Slot 4–5 — Optional Secondary Shot"
    return "Slot 3 — Supporting / Activity Slot"


def _compare_to_neighbors(
    rank_pos: int,
    item: PhotoAnalysisResponse,
    top_item: PhotoAnalysisResponse,
) -> str:
    cats = {c.key: c for c in item.categories}
    sorted_cats = sorted(item.categories, key=lambda c: c.score, reverse=True)
    best = sorted_cats[0]
    worst = sorted_cats[-1]

    if rank_pos == 1:
        return (
            f"Ranked #1 ({item.likeability_display}): strongest overall first impression, led by "
            f"{best.label.lower()} ({best.score}/10). {item.strengths[0] if item.strengths else ''}"
        ).strip()

    top_cats = {c.key: c for c in top_item.categories}
    biggest_gap_key = max(
        cats.keys(),
        key=lambda k: top_cats[k].score - cats[k].score,
    )
    gap_diff = round(top_cats[biggest_gap_key].score - cats[biggest_gap_key].score, 1)
    gap_label = cats[biggest_gap_key].label.lower()

    if gap_diff > 0.4:
        return (
            f"Ranked #{rank_pos} ({item.likeability_display}): trails #1 primarily in {gap_label} "
            f"({cats[biggest_gap_key].score}/10 vs {top_cats[biggest_gap_key].score}/10, -{gap_diff} pts). "
            f"Main area to improve: {worst.label.lower()} ({worst.score}/10)."
        )
    return (
        f"Ranked #{rank_pos} ({item.likeability_display}): close in quality to #1, slightly edged out by "
        f"marginal differences in {worst.label.lower()} ({worst.score}/10)."
    )


def _build_overall_comparison(entries: List[RankedPhotoEntry]) -> List[str]:
    notes: List[str] = []
    if len(entries) >= 2:
        first, second = entries[0], entries[1]
        diff = round(first.likeability_score - second.likeability_score, 1)
        notes.append(
            f"#1 ({first.filename}, {first.likeability_display}) leads #2 ({second.filename}, {second.likeability_display}) "
            f"by {diff:.1f} points due to stronger combined face clarity, lighting balance, and framing."
        )
    if len(entries) >= 3:
        third = entries[2]
        notes.append(
            f"#3 ({third.filename}, {third.likeability_display}) places third: "
            + (third.analysis.weaknesses[0] if third.analysis.weaknesses else "lower overall presentation score.")
        )
    notes.append(
        "Recommended DatePe order: lead with #1 for maximum trust and approachability, "
        "followed by #2 for variety, and consider replacing or improving #3 before publishing."
    )
    return notes
