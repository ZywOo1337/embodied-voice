"""Verify matched diagnostic trajectories and count all bound computations."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    report = json.loads((ROOT / "outputs/evaluation.bounded_diagnostic.synthetic.json").read_text(encoding="utf-8"))
    groups = {}
    for episode in report["episodes"]:
        key = (episode["case_id"], episode["seed"], episode["budget_seconds"])
        groups.setdefault(key, {})[episode["policy"]] = episode
    mismatches = []
    for key, pair in groups.items():
        full, bounded = pair["consequence"], pair["bounded"]
        fields = ("success", "wrong_execution", "correct_rejection", "outcome", "questions_asked",
                  "elapsed_interaction_seconds", "final_locations")
        different = [field for field in fields if full[field] != bounded[field]]
        def decisions(episode):
            return [(event["kind"], event.get("question_id"), event.get("plan"), event.get("observed_response"))
                    for event in episode["trace"]]
        if decisions(full) != decisions(bounded):
            different.append("decisions_or_observations")
        if different:
            mismatches.append({"case_id": key[0], "seed": key[1], "budget_seconds": key[2], "fields": different})
    summaries = []
    for budget in report["config"]["budgets_seconds"]:
        full = [episode for episode in report["episodes"] if episode["policy"] == "consequence" and episode["budget_seconds"] == budget]
        bounded = [episode for episode in report["episodes"] if episode["policy"] == "bounded" and episode["budget_seconds"] == budget]
        audits = [event["semantic_selection"] for episode in bounded for event in episode["trace"]]
        summaries.append({"budget_seconds": budget, "matched_episodes": len(full),
            "full_success_count": sum(episode["success"] for episode in full),
            "bounded_success_count": sum(episode["success"] for episode in bounded),
            "full_actual_channel_integrations": sum(len(event["available_question_ids"]) for episode in full for event in episode["trace"] if event["kind"] != "reobserve"),
            "bounded_actual_channel_integrations": sum(audit["channel_evaluated_question_count"] for audit in audits),
            "bounded_perfect_channel_integrations": sum(audit["perfect_channel_evaluated_partition_count"] for audit in audits),
            "bounded_total_risk_integrations": sum(audit["total_response_risk_evaluation_count"] for audit in audits),
            "pruned_actual_question_evaluations": sum(len(audit["pruned_question_ids"]) for audit in audits),
            "full_harness_compute_seconds": sum(episode["compute_seconds"] for episode in full),
            "bounded_harness_compute_seconds": sum(episode["compute_seconds"] for episode in bounded)})
    result = {"passed": not mismatches, "matched_pairs": len(groups), "mismatches": mismatches,
              "scope": "Diagnostic replay of previously inspected synthetic fixtures; not independent test of a new method or human/robot validation",
              "summary": summaries, "speedup_demonstrated": False}
    (ROOT / "outputs/bounded_comparison.synthetic.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
