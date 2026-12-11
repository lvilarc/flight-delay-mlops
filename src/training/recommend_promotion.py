"""Compare the staged challenger with the champion and recommend; never promote (D-024)."""

import argparse
import math
from collections.abc import Mapping
from typing import Any

from src.training import tracking

ACCURACY_TOLERANCE = 0.05
MAX_STAGING_P95_SECONDS = 30.0
REQUIRED_METRICS = ("macro_f1", "accuracy", "recall_severe_delay")


def compare_reports(
    champion: Mapping[str, Any] | None,
    challenger: Mapping[str, Any] | None,
    staging_p95_seconds: float,
) -> dict[str, Any]:
    """Apply the initial promotion-recommendation gates to two Holdout reports."""
    if champion is None or challenger is None:
        missing = [
            alias
            for alias, report in (("champion", champion), ("challenger", challenger))
            if report is None
        ]
        return {
            "status": "not_comparable",
            "reason": f"Missing Holdout report for {', '.join(missing)}.",
            "checks": [],
        }

    mismatches = _cohort_mismatches(champion, challenger)
    if mismatches:
        return {
            "status": "not_comparable",
            "reason": "The models were not evaluated on the same recorded test cohort: "
            + "; ".join(mismatches),
            "checks": [],
        }

    champion_metrics = champion.get("metrics")
    challenger_metrics = challenger.get("metrics")
    if not isinstance(champion_metrics, Mapping) or not isinstance(
        challenger_metrics, Mapping
    ):
        return {
            "status": "not_comparable",
            "reason": "A Holdout report is missing its metrics.",
            "checks": [],
        }
    missing_metrics = [
        f"{alias}.{metric}"
        for alias, metrics in (
            ("champion", champion_metrics),
            ("challenger", challenger_metrics),
        )
        for metric in REQUIRED_METRICS
        if metric not in metrics
    ]
    if missing_metrics:
        return {
            "status": "not_comparable",
            "reason": f"Missing required metrics: {', '.join(missing_metrics)}.",
            "checks": [],
        }

    champion_macro_f1 = _finite_metric(champion_metrics, "macro_f1", "champion")
    challenger_macro_f1 = _finite_metric(
        challenger_metrics, "macro_f1", "challenger"
    )
    champion_accuracy = _finite_metric(champion_metrics, "accuracy", "champion")
    challenger_accuracy = _finite_metric(
        challenger_metrics, "accuracy", "challenger"
    )
    champion_severe_recall = _finite_metric(
        champion_metrics, "recall_severe_delay", "champion"
    )
    challenger_severe_recall = _finite_metric(
        challenger_metrics, "recall_severe_delay", "challenger"
    )

    valid_latency = math.isfinite(staging_p95_seconds) and staging_p95_seconds >= 0
    checks = [
        {
            "name": "Macro-F1",
            "passed": challenger_macro_f1 > champion_macro_f1,
            "champion": champion_macro_f1,
            "challenger": challenger_macro_f1,
            "rule": "challenger must be strictly higher",
        },
        {
            "name": "Accuracy",
            "passed": challenger_accuracy >= champion_accuracy - ACCURACY_TOLERANCE,
            "champion": champion_accuracy,
            "challenger": challenger_accuracy,
            "rule": "no more than 5 percentage points lower",
        },
        {
            "name": "Recall: severe_delay",
            "passed": challenger_severe_recall >= champion_severe_recall,
            "champion": champion_severe_recall,
            "challenger": challenger_severe_recall,
            "rule": "challenger must be equal or higher",
        },
        {
            "name": "Staging API p95 latency",
            "passed": valid_latency
            and staging_p95_seconds < MAX_STAGING_P95_SECONDS,
            "challenger": staging_p95_seconds,
            "rule": f"below {MAX_STAGING_P95_SECONDS:g} seconds for a 1,000-flight batch",
        },
    ]
    return {
        "status": "recommend" if all(check["passed"] for check in checks) else "do_not_recommend",
        "reason": "",
        "period": champion["period"],
        "evaluation_data_version": champion["evaluation_data_version"],
        "flights": champion["flights"],
        "champion_version": str(champion["model_version"]),
        "challenger_version": str(challenger["model_version"]),
        "checks": checks,
    }


def _cohort_mismatches(
    champion: Mapping[str, Any], challenger: Mapping[str, Any]
) -> list[str]:
    """Require matching dates, data, row count and label mix before comparing scores."""
    mismatches: list[str] = []
    for key, description in (
        ("period", "test periods differ"),
        ("evaluation_data_version", "evaluation data versions differ or are missing"),
        ("flights", "evaluated flight counts differ"),
        ("true_shares", "true class distributions differ"),
    ):
        left, right = champion.get(key), challenger.get(key)
        if left is None or right is None or left != right:
            mismatches.append(description)
    return mismatches


def _finite_metric(metrics: Mapping[str, Any], name: str, alias: str) -> float:
    value = float(metrics[name])
    if not math.isfinite(value):
        raise ValueError(f"{alias}.{name} must be finite, got {value}")
    return value


def render_markdown(result: Mapping[str, Any]) -> str:
    """Render a human-readable recommendation for the GitHub Actions summary."""
    status = result["status"]
    title = {
        "recommend": "Recommendation: promote challenger for human review",
        "do_not_recommend": "Recommendation: do not promote challenger",
        "not_comparable": "No recommendation: models are not comparable",
    }[status]
    lines = [f"### {title}"]
    if result.get("reason"):
        lines.append(str(result["reason"]))
    if status == "do_not_recommend":
        failed_checks = [check for check in result["checks"] if not check["passed"]]
        if failed_checks:
            lines.extend(
                [
                    "",
                    "Not recommended because these criteria failed:",
                    *(f"- {check['name']}: {check['rule']}." for check in failed_checks),
                ]
            )
    if "champion_version" in result:
        lines.extend(
            [
                f"- Champion: v{result['champion_version']}",
                f"- Challenger: v{result['challenger_version']}",
                f"- Shared test period: {result['period']['start']} to {result['period']['end']}",
                (
                    f"- Evaluation data: `{result['evaluation_data_version']}` "
                    f"({result['flights']:,} flights)"
                ),
                "",
                "| Criterion | Champion | Challenger | Rule | Result |",
                "|---|---:|---:|---|---|",
            ]
        )
        for check in result["checks"]:
            champion_value = check.get("champion")
            challenger_value = check.get("challenger")
            champion_text = (
                f"{champion_value:.4f}" if champion_value is not None else "—"
            )
            if check["name"] == "Staging API p95 latency":
                challenger_text = f"{challenger_value:.3f}s"
            else:
                challenger_text = f"{challenger_value:.4f}"
            result_text = "PASS" if check["passed"] else "FAIL"
            lines.append(
                f"| {check['name']} | {champion_text} | {challenger_text} "
                f"| {check['rule']} | **{result_text}** |"
            )
    lines.extend(
        [
            "",
            (
                "**No alias was changed.** A person must review this report and run the separate "
                "Promote workflow to move the challenger to production."
            ),
        ]
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare champion and staged challenger; produce a recommendation only."
    )
    parser.add_argument(
        "--staging-p95-seconds",
        type=float,
        required=True,
        help="p95 API latency measured on VM2 with 1,000-flight sandbox batches",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    champion_version = tracking.alias_version(tracking.CHAMPION_ALIAS)
    challenger_version = tracking.alias_version(tracking.CHALLENGER_ALIAS)
    if champion_version is None or challenger_version is None:
        result = {
            "status": "not_comparable",
            "reason": "A champion or challenger alias is not set.",
            "checks": [],
        }
    elif champion_version == challenger_version:
        result = {
            "status": "not_comparable",
            "reason": "Champion and challenger point to the same model version.",
            "checks": [],
        }
    else:
        result = compare_reports(
            tracking.load_test_evaluation(champion_version),
            tracking.load_test_evaluation(challenger_version),
            args.staging_p95_seconds,
        )
        result["champion_version"] = champion_version
        result["challenger_version"] = challenger_version
    print(render_markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
