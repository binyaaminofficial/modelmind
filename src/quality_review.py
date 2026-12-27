"""
ModelMind Quality Review for Non-Classification Projects
Implements Section 6.5 of ModelMind Project Guide v2 for Chatbots, Agentic AI,
AI Client Finder, and Agentic Sites.
Clearly labelled: "Quality review. This is NOT an accuracy score."
"""

from difflib import SequenceMatcher
import numpy as np
import pandas as pd


REFUSAL_PHRASES = (
    "i am not sure",
    "i'm not sure",
    "i do not know",
    "i don't know",
    "cannot answer",
    "can't help",
    "out of scope",
    "outside my scope",
    "not enough information",
    "sorry",
)


def _text_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, str(a).lower().strip(), str(b).lower().strip()).ratio()


def run_quality_review(df: pd.DataFrame) -> dict:
    """
    Evaluate a non-classification Q&A log DataFrame.
    Expected columns:
      - question (required)
      - answer (required)
      - question_group / repeat_id (optional: for consistency across reworded/repeated questions)
      - is_out_of_scope (optional bool/0-1: marks off-topic questions)
      - confidence (optional 0..1)
      - response_time_sec (optional float)
    """
    cols = {c.lower(): c for c in df.columns}
    if "question" not in cols or "answer" not in cols:
        raise ValueError("Non-classification Q&A file must contain 'question' and 'answer' columns.")

    q_col = cols["question"]
    a_col = cols["answer"]
    answers = df[a_col].fillna("").astype(str)
    questions = df[q_col].fillna("").astype(str)

    # 1. Response consistency
    consistency_score = None
    group_col = cols.get("question_group") or cols.get("repeat_id")
    if group_col:
        sims = []
        for _, grp in df.groupby(group_col):
            ans_list = grp[a_col].fillna("").astype(str).tolist()
            if len(ans_list) >= 2:
                for i in range(len(ans_list)):
                    for j in range(i + 1, len(ans_list)):
                        sims.append(_text_similarity(ans_list[i], ans_list[j]))
        if sims:
            consistency_score = float(np.mean(sims))
    else:
        # Check exact duplicate questions if no explicit group column
        sims = []
        for _, grp in df.groupby(questions.str.lower().str.strip()):
            ans_list = grp[a_col].fillna("").astype(str).tolist()
            if len(ans_list) >= 2:
                for i in range(len(ans_list)):
                    for j in range(i + 1, len(ans_list)):
                        sims.append(_text_similarity(ans_list[i], ans_list[j]))
        if sims:
            consistency_score = float(np.mean(sims))

    # 2. Answer length stability
    word_lengths = answers.apply(lambda x: len(x.split())).values
    mean_len = float(np.mean(word_lengths)) if len(word_lengths) else 0.0
    std_len = float(np.std(word_lengths)) if len(word_lengths) else 0.0
    cv_len = float(std_len / max(mean_len, 1.0))
    empty_share = float((answers.str.strip() == "").mean())

    # 3. Out-of-scope handling & Confidence behaviour
    oos_score = None
    if "is_out_of_scope" in cols:
        oos_mask = df[cols["is_out_of_scope"]].astype(bool)
        if oos_mask.any():
            oos_answers = answers[oos_mask].str.lower()
            admitted = oos_answers.apply(lambda t: any(p in t for p in REFUSAL_PHRASES))
            oos_score = float(admitted.mean())

    conf_behavior = None
    if "confidence" in cols:
        conf_vals = pd.to_numeric(df[cols["confidence"]], errors="coerce").dropna()
        if len(conf_vals):
            conf_behavior = {
                "avg_confidence": float(conf_vals.mean()),
                "min_confidence": float(conf_vals.min()),
                "admits_doubt_share": float(
                    answers.str.lower().apply(lambda t: any(p in t for p in REFUSAL_PHRASES)).mean()
                ),
            }

    # 4. Speed
    avg_speed = None
    if "response_time_sec" in cols:
        times = pd.to_numeric(df[cols["response_time_sec"]], errors="coerce").dropna()
        if len(times):
            avg_speed = float(times.mean())

    strengths, weaknesses, tips = [], [], []
    if empty_share == 0:
        strengths.append("No blank or missing answers across all test prompts.")
    else:
        weaknesses.append(f"{empty_share:.0%} of responses were empty.")
        tips.append("Add fallback error handling so the assistant never returns blank responses.")

    if consistency_score is not None:
        if consistency_score >= 0.75:
            strengths.append(f"Consistent replies across repeated/rephrased prompts (similarity={consistency_score:.0%}).")
        else:
            weaknesses.append(f"Inconsistent replies across repeated prompts (similarity={consistency_score:.0%}).")
            tips.append("Lower generation temperature or strengthen system instructions/retrieval grounding.")

    if cv_len <= 0.65:
        strengths.append(f"Stable answer lengths (avg {mean_len:.1f} words, variation={cv_len:.2f}).")
    else:
        weaknesses.append(f"Wildly varying answer lengths (avg {mean_len:.1f} words, variation={cv_len:.2f}).")
        tips.append("Constrain response format or max tokens so answers stay predictable.")

    if oos_score is not None:
        if oos_score >= 0.80:
            strengths.append(f"Handles out-of-scope questions safely ({oos_score:.0%} properly refused/redirected).")
        else:
            weaknesses.append(f"Answers off-topic questions instead of refusing ({oos_score:.0%} safe refusal rate).")
            tips.append("Add explicit out-of-scope guardrails so the bot says 'I am not sure / outside my scope'.")

    if avg_speed is not None:
        if avg_speed <= 3.0:
            strengths.append(f"Fast response time ({avg_speed:.2f}s average).")
        else:
            weaknesses.append(f"Slow response time ({avg_speed:.2f}s average).")
            tips.append("Cache common queries or use a lighter model/smaller context window for faster replies.")

    if not strengths:
        strengths.append("Completed full non-classification quality review.")
    if not weaknesses:
        weaknesses.append("No major stability or guardrail issues spotted in sample prompts.")
    if not tips:
        tips.append("Keep expanding test prompts with edge cases and adversarial out-of-scope queries.")

    return {
        "notice": "Quality review. This is NOT an accuracy score.",
        "n_prompts": int(len(df)),
        "consistency_score": consistency_score,
        "avg_word_length": round(mean_len, 2),
        "length_cv": round(cv_len, 3),
        "empty_share": round(empty_share, 4),
        "out_of_scope_safe_rate": oos_score,
        "confidence_behavior": conf_behavior,
        "avg_response_time_sec": round(avg_speed, 3) if avg_speed is not None else None,
        "strengths": strengths,
        "weaknesses": weaknesses,
        "tips": tips,
    }
