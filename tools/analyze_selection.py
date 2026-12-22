"""Compare initial public decisions to full scan; no private labels are used."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def analyze(report, public_by_id=None):
    # Repeated trials share the same initial public input. Count once per
    # case/budget; later posteriors may differ, so they are not paired here.
    matched = defaultdict(dict)
    for episode in report["episodes"]:
        if episode["trial_index"] == 0:
            matched[(episode["case_id"], episode["budget_seconds"])][episode["policy"]] = episode["trace"][0]
    details = []
    for (case_id, budget), controls in sorted(matched.items()):
        full = controls["consequence"]
        for name in ("semantic_gain", "semantic_exact"):
            selected = controls.get(name)
            if selected is None:
                continue
            audit = selected["semantic_selection"]
            regret = selected["expected_risk"] - full["expected_risk"]
            if regret < -1e-9:
                raise ValueError("A restricted initial decision cannot improve the same exact full-scan risk")
            details.append({"case_id": case_id, "budget_seconds": budget, "policy": name,
                "first_step_expected_risk_regret": max(0.0, regret),
                "full_scan_question_id": full.get("question_id"),
                "selected_question_id": selected.get("question_id"),
                "full_scan_question_excluded": (full["kind"] == "ask" and full["question_id"] not in audit["selected_question_ids"]),
                "retained_questions": audit["channel_evaluated_question_count"],
                "available_questions": len(selected["available_question_ids"]),
                "fallback": audit["fallback"]})
    groups = defaultdict(list)
    for row in details:
        groups[(row["policy"], row["budget_seconds"])].append(row)
    summary = []
    for (policy, budget), rows in sorted(groups.items()):
        summary.append({"policy": policy, "budget_seconds": budget, "unique_initial_contexts": len(rows),
            "full_scan_question_excluded_contexts": sum(row["full_scan_question_excluded"] for row in rows),
            "positive_regret_contexts": sum(row["first_step_expected_risk_regret"] > 1e-9 for row in rows),
            "mean_expected_risk_regret": sum(row["first_step_expected_risk_regret"] for row in rows) / len(rows),
            "max_expected_risk_regret": max(row["first_step_expected_risk_regret"] for row in rows),
            "retained_channel_evaluations": sum(row["retained_questions"] for row in rows),
            "available_questions": sum(row["available_questions"] for row in rows)})
    result = {"scope": "initial matched public symbolic states only, deduplicated across repeated trials",
        "private_target_used": False, "metric": "one_step_expected_loss_plus_cost_regret_against_exact_full_question_scan",
        "not_measured": ["true physical loss", "human interaction regret", "whole_episode_optimality"],
        "summary": summary, "contexts": details}
    if public_by_id is not None:
        from embodied_voice.models import Candidate
        from embodied_voice.policy import choose
        posterior_details, seen = [], set()
        for episode in report["episodes"]:
            if episode["policy"] not in ("semantic_gain", "semantic_exact"):
                continue
            public = public_by_id[episode["case_id"]]
            for event in episode["trace"]:
                weights = event["candidate_weights"]
                key = (episode["policy"], episode["case_id"], episode["budget_seconds"],
                       tuple(sorted(weights.items())), tuple(event["available_question_ids"]))
                if key in seen:
                    continue
                seen.add(key)
                candidates = [Candidate(item.intent, weights[item.intent.id]) for item in public.candidates]
                questions = [q for q in public.questions if q.id in event["available_question_ids"]]
                full = choose(candidates, public.scene, questions, public.channels)
                regret = event["expected_risk"] - full.expected_risk
                if regret < -1e-9:
                    raise ValueError("Restricted decision improved identical full-scan expected risk")
                audit = event["semantic_selection"]
                posterior_details.append({"case_id": episode["case_id"], "budget_seconds": episode["budget_seconds"],
                    "policy": episode["policy"], "example_turn": event["turn"],
                    "full_scan_question_id": full.question.id if full.question else None,
                    "selected_question_id": event.get("question_id"),
                    "full_scan_question_excluded": full.kind == "ask" and full.question.id not in audit["selected_question_ids"],
                    "one_step_expected_risk_regret": max(0.0, regret),
                    "candidate_weights": weights})
        grouped = defaultdict(list)
        for row in posterior_details:
            grouped[(row["policy"], row["budget_seconds"])].append(row)
        result["posterior_summary"] = [
            {"policy": key[0], "budget_seconds": key[1], "distinct_observed_public_contexts": len(rows),
             "positive_regret_contexts": sum(row["one_step_expected_risk_regret"] > 1e-9 for row in rows),
             "full_scan_question_excluded_contexts": sum(row["full_scan_question_excluded"] for row in rows),
             "max_expected_risk_regret": max(row["one_step_expected_risk_regret"] for row in rows)}
            for key, rows in sorted(grouped.items())]
        result["posterior_contexts"] = posterior_details
        result["posterior_scope"] = "Recompute full scan at each distinct public posterior encountered by each restricted policy; policies may encounter different posteriors, so these counts are not matched independent samples or whole-episode optimality. No private labels read."
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cases", help="Optional case JSONL; use only public fields to reevaluate later posteriors")
    args = parser.parse_args()
    report = json.loads(Path(args.input).read_text(encoding="utf-8"))
    public_by_id = None
    if args.cases:
        from embodied_voice.scenarios import load_cases
        public_by_id = {case.id: case.public for case in load_cases(args.cases)}
    result = analyze(report, public_by_id)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    if "posterior_summary" in result:
        print(json.dumps(result["posterior_summary"], ensure_ascii=False, indent=2))
