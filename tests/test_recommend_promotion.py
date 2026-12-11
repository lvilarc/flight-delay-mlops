"""The promotion recommendation is advisory and fails closed on incomparable reports."""

from src.training.recommend_promotion import compare_reports, render_markdown


def report(
    version,
    macro_f1=0.40,
    accuracy=0.55,
    severe_recall=0.20,
    period=None,
    data_version="dvc-test",
    flights=100,
    true_shares=None,
):
    return {
        "model_version": str(version),
        "period": period or {"start": "2023-07-01", "end": "2023-09-30"},
        "evaluation_data_version": data_version,
        "flights": flights,
        "true_shares": true_shares or {
            "on_time": 0.70,
            "moderate_delay": 0.20,
            "severe_delay": 0.10,
        },
        "metrics": {
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "recall_severe_delay": severe_recall,
        },
    }


def test_recommends_only_when_all_initial_gates_pass():
    result = compare_reports(
        report(1),
        report(2, macro_f1=0.41, accuracy=0.54, severe_recall=0.20),
        staging_p95_seconds=2.1,
    )

    assert result["status"] == "recommend"
    assert all(check["passed"] for check in result["checks"])
    assert "No alias was changed" in render_markdown(result)


def test_macro_f1_must_strictly_improve():
    result = compare_reports(
        report(1),
        report(2, macro_f1=0.40),
        staging_p95_seconds=2.1,
    )

    assert result["status"] == "do_not_recommend"
    assert result["checks"][0]["passed"] is False


def test_refusal_explains_failed_gates_and_does_not_change_aliases():
    result = compare_reports(
        report(1, macro_f1=0.40, accuracy=0.55, severe_recall=0.20),
        report(2, macro_f1=0.39, accuracy=0.49, severe_recall=0.19),
        staging_p95_seconds=2.1,
    )

    rendered = render_markdown(result)

    assert result["status"] == "do_not_recommend"
    assert "Not recommended because these criteria failed:" in rendered
    assert "Macro-F1: challenger must be strictly higher." in rendered
    assert "Accuracy: no more than 5 percentage points lower." in rendered
    assert "Recall: severe_delay: challenger must be equal or higher." in rendered
    assert "No alias was changed." in rendered


def test_accuracy_may_fall_by_at_most_five_percentage_points():
    champion = report(1, accuracy=0.55)
    within_tolerance = report(2, macro_f1=0.41, accuracy=0.50)
    outside_tolerance = report(3, macro_f1=0.41, accuracy=0.499)

    assert compare_reports(champion, within_tolerance, 2.1)["checks"][1]["passed"]
    assert not compare_reports(champion, outside_tolerance, 2.1)["checks"][1]["passed"]


def test_severe_recall_must_not_regress():
    result = compare_reports(
        report(1, severe_recall=0.20),
        report(2, macro_f1=0.41, severe_recall=0.19),
        staging_p95_seconds=2.1,
    )

    assert result["status"] == "do_not_recommend"
    assert result["checks"][2]["passed"] is False


def test_staging_latency_must_be_below_thirty_seconds():
    at_limit = compare_reports(
        report(1),
        report(2, macro_f1=0.41),
        staging_p95_seconds=30.0,
    )
    below_limit = compare_reports(
        report(1),
        report(2, macro_f1=0.41),
        staging_p95_seconds=29.999,
    )

    assert not at_limit["checks"][3]["passed"]
    assert below_limit["checks"][3]["passed"]


def test_reports_from_different_cohorts_are_not_compared():
    result = compare_reports(
        report(1),
        report(2, macro_f1=0.41, data_version="dvc-other"),
        staging_p95_seconds=2.1,
    )

    assert result["status"] == "not_comparable"
    assert "evaluation data versions differ" in result["reason"]
    assert result["checks"] == []


def test_missing_report_does_not_create_a_recommendation():
    result = compare_reports(report(1), None, staging_p95_seconds=2.1)

    assert result["status"] == "not_comparable"
    assert "challenger" in result["reason"]
