"""
run_eval.py - measure the agent's quality, not just whether it runs.

Unit tests check the code is correct. Evals check the *LLM* behaves well,
and catch regressions when you change a prompt or swap models.

Two evals:

1. Judge eval (needs an API key):
   python -m evals.run_eval judge
   Sends 12 hand-labelled articles (6 teachable, 6 business news) to the
   real judge and reports accuracy, precision and recall, where
   "predicted teachable" = educational score >= 3 (the same bar as ranking).

2. Draft eval (no API key needed):
   python -m evals.run_eval draft data/outbox/<file>.txt
   Rule-based checks on a generated email: LinkedIn length, a source link,
   a verification list, the self-check, and no hype words.

Results are saved to evals/results/ so you can compare runs over time
(put a before/after table in your README: that is portfolio gold).
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"


def judge_eval() -> dict:
    from app import prompts
    from app.config import get_settings
    from app.llm import get_llm
    from app.parsing import parse_judge_json

    cases = json.loads((HERE / "judge_cases.json").read_text())
    text = "\n\n".join(f"[{i + 1}] {c['title']}\nSource type: {c['source_type']}\n{c['snippet']}"
                       for i, c in enumerate(cases))
    llm = get_llm(get_settings())
    raw = llm.generate(prompts.JUDGE_SYSTEM,
                       prompts.JUDGE_PROMPT.format(previous_topics="[]", candidates=text), temperature=0.2)
    rows = {r.id: r for r in (parse_judge_json(raw) or [])}

    tp = fp = tn = fn = missing = 0
    details = []
    for i, c in enumerate(cases, start=1):
        row = rows.get(i)
        if row is None:
            missing += 1
            continue
        pred = row.educational >= 3
        tp += pred and c["teachable"]
        fp += pred and not c["teachable"]
        tn += (not pred) and (not c["teachable"])
        fn += (not pred) and c["teachable"]
        details.append({"title": c["title"], "label": c["teachable"], "educational": row.educational,
                        "correct": pred == c["teachable"]})
    scored = tp + fp + tn + fn
    report = {
        "eval": "judge", "model": f"{llm.name}", "cases": len(cases), "missing_rows": missing,
        "accuracy": round((tp + tn) / scored, 3) if scored else 0,
        "precision": round(tp / (tp + fp), 3) if tp + fp else 0,
        "recall": round(tp / (tp + fn), 3) if tp + fn else 0,
        "details": details,
    }
    return report


HYPE = re.compile(r"\b(game[- ]changer|revolutioni[sz]e|unleash|mind[- ]blowing|groundbreaking|in today's fast-paced)\b", re.I)


def draft_eval(path: str) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    linkedin = re.search(r"LINKEDIN(.*?)(INSTAGRAM|$)", text, re.S | re.I)
    words = len(linkedin.group(1).split()) if linkedin else 0
    checks = {
        "linkedin_150_250_words": 150 <= words <= 250 + 30,   # +30 slack for the heading/labels
        "has_source_link": bool(re.search(r"https?://", text)),
        "has_verification_list": bool(re.search(r"verif", text, re.I)),
        "has_self_check": bool(re.search(r"self[- ]check|simple\?", text, re.I)),
        "no_hype_words": not HYPE.search(text),
        "source_verified": "SOURCE NOT VERIFIED" not in text,
    }
    return {"eval": "draft", "file": path, "linkedin_words": words, "checks": checks,
            "score": f"{sum(checks.values())}/{len(checks)}"}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("judge", "draft"):
        sys.exit(__doc__)
    report = judge_eval() if sys.argv[1] == "judge" else draft_eval(sys.argv[2])
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{report['eval']}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
