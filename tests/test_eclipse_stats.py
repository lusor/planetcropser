import pytest

from planetcropser.eclipse_stats import (
    EclipseFrameDiagnostic,
    format_eclipse_quality,
    summarize_eclipse_quality,
)


def _frame(
    index,
    radius,
    arc,
    *,
    status="accepted",
    contrast=0.1,
    residual=1.0,
    inliers=80,
    points=100,
):
    return EclipseFrameDiagnostic(
        index,
        status,
        radius,
        arc,
        contrast,
        residual,
        inliers,
        points,
    )


def test_radius_by_arc_uses_bins_with_enough_samples():
    frames = [
        _frame(0, 100, 10),
        _frame(1, 101, 10),
        _frame(2, 99, 10),
        _frame(3, 200, 200),
        _frame(4, 201, 200),
        _frame(5, 199, 200),
    ]

    report = summarize_eclipse_quality(frames)

    assert report is not None
    assert report.radius_bin_count == 2
    assert report.radius_by_arc == pytest.approx(0.0075)
    assert report.radius_by_arc_worst == pytest.approx(0.01)


def test_radius_step_uses_only_consecutive_accepted_frames():
    frames = [
        _frame(0, 100, 180),
        _frame(1, 102, 180),
        _frame(2, 100, 180),
        _frame(4, 140, 180),
    ]

    report = summarize_eclipse_quality(frames)

    assert report is not None
    assert report.radius_step_mad == pytest.approx(2.0)
    assert report.radius_step_max == pytest.approx(2.0)


def test_arc_quality_reports_ingress_and_egress_for_an_interior_minimum():
    arcs = [100, 95, 105, 80, 85, 97, 99]
    frames = [_frame(index, 20, arc) for index, arc in enumerate(arcs)]

    report = summarize_eclipse_quality(frames)

    assert report is not None
    assert report.arc_mode == "interior minimum"
    assert report.ingress is not None
    assert report.ingress.count == 1
    assert report.ingress.min_arc == pytest.approx(80.0)
    assert report.ingress.max_arc == pytest.approx(105.0)
    assert report.ingress.max_step == pytest.approx(10.0)
    assert report.ingress.max_step_fraction == pytest.approx(10.0 / 95.0)
    assert report.ingress.correct_count == 2
    assert report.ingress.correct_median_step == pytest.approx(-15.0)
    assert report.ingress.correct_median_fraction == pytest.approx(
        (5.0 / 100.0 + 25.0 / 105.0) / 2.0
    )
    assert report.ingress.correct_max_step == pytest.approx(-25.0)
    assert report.ingress.correct_max_fraction == pytest.approx(25.0 / 105.0)
    assert report.egress is not None
    assert report.egress.count == 0
    assert report.egress.min_arc == pytest.approx(80.0)
    assert report.egress.max_arc == pytest.approx(99.0)
    assert report.egress.max_step is None
    assert report.egress.correct_count == 3
    assert report.egress.correct_median_step == pytest.approx(5.0)
    assert report.egress.correct_median_fraction == pytest.approx(5.0 / 80.0)
    assert report.egress.correct_max_step == pytest.approx(12.0)
    assert report.egress.correct_max_fraction == pytest.approx(12.0 / 85.0)


def test_arc_quality_uses_the_largest_violating_step_not_the_sum():
    arcs = [100, 90, 95, 85, 92, 80, 82, 81]
    frames = [_frame(index, 20, arc) for index, arc in enumerate(arcs)]

    report = summarize_eclipse_quality(frames)

    assert report is not None
    assert report.ingress is not None
    assert report.ingress.count == 2
    assert report.ingress.max_step == pytest.approx(7.0)
    assert report.ingress.max_step_fraction == pytest.approx(7.0 / 85.0)


def test_correct_step_max_uses_the_largest_absolute_step():
    arcs = [100, 95, 70, 80, 90, 102]
    frames = [_frame(index, 20, arc) for index, arc in enumerate(arcs)]

    report = summarize_eclipse_quality(frames)

    assert report is not None
    assert report.egress is not None
    assert report.egress.correct_count == 3
    assert report.egress.correct_max_step == pytest.approx(12.0)
    assert report.egress.correct_max_fraction == pytest.approx(12.0 / 90.0)


def test_arc_quality_handles_an_ingress_only_recording():
    arcs = [100, 95, 90, 92, 85, 80]
    frames = [_frame(index, 20, arc) for index, arc in enumerate(arcs)]

    report = summarize_eclipse_quality(frames)

    assert report is not None
    assert report.arc_mode == "ingress-only"
    assert report.ingress is not None
    assert report.ingress.count == 1
    assert report.ingress.min_arc == pytest.approx(80.0)
    assert report.ingress.max_arc == pytest.approx(100.0)
    assert report.ingress.max_step == pytest.approx(2.0)
    assert report.ingress.max_step_fraction == pytest.approx(2.0 / 90.0)
    assert report.ingress.correct_count == 4
    assert report.ingress.correct_median_step == pytest.approx(-5.0)
    assert report.ingress.correct_median_fraction == pytest.approx(
        (5.0 / 95.0 + 5.0 / 85.0) / 2.0
    )
    assert report.ingress.correct_max_step == pytest.approx(-7.0)
    assert report.ingress.correct_max_fraction == pytest.approx(7.0 / 92.0)
    assert report.egress is None


def test_arc_quality_handles_an_egress_only_recording():
    arcs = [80, 85, 83, 90, 95]
    frames = [_frame(index, 20, arc) for index, arc in enumerate(arcs)]

    report = summarize_eclipse_quality(frames)

    assert report is not None
    assert report.arc_mode == "egress-only"
    assert report.egress is not None
    assert report.egress.count == 1
    assert report.egress.min_arc == pytest.approx(80.0)
    assert report.egress.max_arc == pytest.approx(95.0)
    assert report.egress.max_step == pytest.approx(-2.0)
    assert report.egress.max_step_fraction == pytest.approx(2.0 / 85.0)
    assert report.egress.correct_count == 3
    assert report.egress.correct_median_step == pytest.approx(5.0)
    assert report.egress.correct_median_fraction == pytest.approx(5.0 / 80.0)
    assert report.egress.correct_max_step == pytest.approx(7.0)
    assert report.egress.correct_max_fraction == pytest.approx(7.0 / 83.0)
    assert report.ingress is None


def test_arc_quality_reports_an_ambiguous_trend():
    arcs = [100, 103, 100, 103, 100]
    frames = [_frame(index, 20, arc) for index, arc in enumerate(arcs)]

    report = summarize_eclipse_quality(frames)

    assert report is not None
    assert report.arc_mode == "ambiguous"
    assert report.arc_min == pytest.approx(100.0)
    assert report.arc_max == pytest.approx(103.0)
    assert report.arc_mad == pytest.approx(3.0)
    assert report.positive_count == 2
    assert report.negative_count == 2


def test_accepted_frames_drive_contrast_residual_and_inlier_metrics():
    frames = [
        _frame(0, 20, 180, contrast=0.1, residual=1.0, inliers=80),
        _frame(1, 20, 180, contrast=0.2, residual=2.0, inliers=90),
        _frame(2, 20, 180, contrast=0.3, residual=3.0, inliers=100),
        _frame(3, 999, 1, status="estimated", contrast=9.9, residual=9.9),
        _frame(4, 999, 1, status="rejected", contrast=9.9, residual=9.9),
    ]

    report = summarize_eclipse_quality(frames)

    assert report is not None
    assert report.accepted_count == 3
    assert report.contrast_median == pytest.approx(0.2)
    assert report.contrast_p10 == pytest.approx(0.12)
    assert report.residual_median == pytest.approx(2.0)
    assert report.inlier_ratio_median == pytest.approx(0.9)


def test_quality_is_unavailable_without_accepted_frames():
    assert summarize_eclipse_quality(None) is None
    assert summarize_eclipse_quality([]) is None
    assert summarize_eclipse_quality([_frame(0, 20, 180, status="estimated")]) is None


def test_format_contains_the_metric_block():
    arcs = [100, 95, 105, 80, 85, 97, 99]
    report = summarize_eclipse_quality(
        [_frame(index, 20, arc) for index, arc in enumerate(arcs)]
    )

    assert report is not None
    lines = format_eclipse_quality(report)

    assert lines[0] == "Eclipse circle quality:"
    assert any("radius by arc" in line for line in lines)
    assert any("radius step" in line for line in lines)
    assert any("interior minimum" in line for line in lines)
    assert any(
        "ingress: max 105.0°, min 80.0°; 1 positive step "
        "(max step +10.0°, 10.5% of previous arc)" in line
        for line in lines
    )
    assert any(
        "correct: 2 negative steps; median -15.0° (14.4% of previous arc), "
        "max -25.0° (23.8% of previous arc)" in line
        for line in lines
    )
    assert any(
        "egress: min 80.0°, max 99.0°; 0 negative steps" in line
        for line in lines
    )
    assert any(
        "correct: 3 positive steps; median +5.0° (6.2% of previous arc), "
        "max +12.0° (14.1% of previous arc)" in line
        for line in lines
    )
    assert any("edge contrast" in line for line in lines)
    assert any("median residual" in line for line in lines)
