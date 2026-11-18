"""Post-processing quality metrics for eclipse circle detection."""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from typing import Iterable

logger = logging.getLogger(__name__)

_ARC_BIN_DEGREES = 30.0
_MIN_ARC_BIN_SAMPLES = 3
_ARC_TOLERANCE_DEGREES = 1.0
_INTERIOR_MIN_EDGE_FRACTION = 0.05


@dataclass(frozen=True)
class EclipseFrameDiagnostic:
    index: int
    status: str
    radius: float | None = None
    arc_degrees: float | None = None
    contrast: float | None = None
    residual: float | None = None
    inliers: int | None = None
    points: int | None = None


@dataclass(frozen=True)
class _StepStats:
    count: int
    median_step: float | None
    median_fraction: float | None
    max_step: float | None
    max_fraction: float | None


@dataclass(frozen=True)
class ArcPhase:
    min_arc: float | None
    max_arc: float | None
    count: int
    max_step: float | None
    max_step_fraction: float | None
    correct_count: int
    correct_median_step: float | None
    correct_median_fraction: float | None
    correct_max_step: float | None
    correct_max_fraction: float | None


@dataclass(frozen=True)
class _ArcQuality:
    mode: str
    ingress: ArcPhase | None = None
    egress: ArcPhase | None = None
    mad: float | None = None
    positive_count: int | None = None
    negative_count: int | None = None
    min_arc: float | None = None
    max_arc: float | None = None


@dataclass(frozen=True)
class EclipseQualityReport:
    accepted_count: int
    radius_by_arc: float | None
    radius_by_arc_worst: float | None
    radius_bin_count: int
    radius_overall: float | None
    radius_step_mad: float | None
    radius_step_max: float | None
    arc_mode: str
    ingress: ArcPhase | None
    egress: ArcPhase | None
    arc_min: float | None
    arc_max: float | None
    arc_mad: float | None
    positive_count: int | None
    negative_count: int | None
    contrast_median: float | None
    contrast_p10: float | None
    residual_median: float | None
    inlier_ratio_median: float | None


def _median(values: Iterable[float]) -> float | None:
    materialized = list(values)
    if not materialized:
        return None
    return float(statistics.median(materialized))


def _relative_mad(values: Iterable[float]) -> float | None:
    materialized = list(values)
    if not materialized:
        return None
    center = statistics.median(materialized)
    if center <= 0.0:
        return None
    deviation = statistics.median(abs(value - center) for value in materialized)
    return float(deviation / center)


def _accepted_frames(
    frames: Iterable[EclipseFrameDiagnostic],
) -> list[EclipseFrameDiagnostic]:
    return sorted(
        (frame for frame in frames if frame.status == "accepted"),
        key=lambda frame: frame.index,
    )


def _radius_by_arc(
    frames: Iterable[EclipseFrameDiagnostic],
) -> tuple[float | None, float | None, int, float | None]:
    bins: dict[int, list[float]] = {}
    all_radii: list[float] = []
    for frame in frames:
        if frame.radius is None:
            continue
        all_radii.append(frame.radius)
        if frame.arc_degrees is None:
            continue
        bucket = int(frame.arc_degrees // _ARC_BIN_DEGREES) % 12
        bins.setdefault(bucket, []).append(frame.radius)

    relative = [
        value
        for value in (
            _relative_mad(radii)
            for radii in bins.values()
            if len(radii) >= _MIN_ARC_BIN_SAMPLES
        )
        if value is not None
    ]
    if relative:
        return (
            _median(relative),
            max(relative),
            len(relative),
            _relative_mad(all_radii),
        )
    return None, None, 0, _relative_mad(all_radii)


def _radius_steps(
    frames: Iterable[EclipseFrameDiagnostic],
) -> tuple[float | None, float | None]:
    steps: list[float] = []
    previous: EclipseFrameDiagnostic | None = None
    for frame in frames:
        if frame.radius is None:
            continue
        if (
            previous is not None
            and previous.radius is not None
            and frame.index == previous.index + 1
        ):
            steps.append(frame.radius - previous.radius)
        previous = frame
    if not steps:
        return None, None
    center = statistics.median(steps)
    return (
        float(statistics.median(abs(step - center) for step in steps)),
        max(abs(step) for step in steps),
    )


def _arc_deltas(
    frames: Iterable[EclipseFrameDiagnostic],
) -> list[tuple[int, float]]:
    deltas: list[tuple[int, float]] = []
    previous: EclipseFrameDiagnostic | None = None
    previous_position = -1
    position = -1
    for frame in frames:
        if frame.arc_degrees is None:
            continue
        position += 1
        if (
            previous is not None
            and previous.arc_degrees is not None
            and frame.index == previous.index + 1
        ):
            deltas.append(
                (previous_position, frame.arc_degrees - previous.arc_degrees)
            )
        previous = frame
        previous_position = position
    return deltas


def _step_stats(steps: Iterable[tuple[float, float]]) -> _StepStats:
    materialized = list(steps)
    if not materialized:
        return _StepStats(0, None, None, None, None)
    deltas = [delta for delta, _ in materialized]
    fractions = [
        abs(delta) / previous_arc
        for delta, previous_arc in materialized
        if previous_arc > 0.0
    ]
    max_step, max_previous_arc = max(materialized, key=lambda item: abs(item[0]))
    max_fraction = (
        abs(max_step) / max_previous_arc if max_previous_arc > 0.0 else None
    )
    return _StepStats(
        len(materialized),
        float(statistics.median(deltas)),
        _median(fractions),
        float(max_step),
        max_fraction,
    )


def _phase_metrics(
    arcs: Iterable[float],
    steps: Iterable[tuple[float, float]],
    *,
    positive: bool,
) -> ArcPhase:
    arc_values = list(arcs)
    step_pairs = list(steps)
    if positive:
        counter = [
            (delta, previous_arc)
            for delta, previous_arc in step_pairs
            if delta > _ARC_TOLERANCE_DEGREES
        ]
        correct = [
            (delta, previous_arc)
            for delta, previous_arc in step_pairs
            if delta < -_ARC_TOLERANCE_DEGREES
        ]
    else:
        counter = [
            (delta, previous_arc)
            for delta, previous_arc in step_pairs
            if delta < -_ARC_TOLERANCE_DEGREES
        ]
        correct = [
            (delta, previous_arc)
            for delta, previous_arc in step_pairs
            if delta > _ARC_TOLERANCE_DEGREES
        ]

    counter_stats = _step_stats(counter)
    correct_stats = _step_stats(correct)
    return ArcPhase(
        min(arc_values) if arc_values else None,
        max(arc_values) if arc_values else None,
        counter_stats.count,
        counter_stats.max_step,
        counter_stats.max_fraction,
        correct_stats.count,
        correct_stats.median_step,
        correct_stats.median_fraction,
        correct_stats.max_step,
        correct_stats.max_fraction,
    )


def _arc_quality(
    frames: list[EclipseFrameDiagnostic],
) -> _ArcQuality:
    arc_frames = [frame for frame in frames if frame.arc_degrees is not None]
    if not arc_frames:
        return _ArcQuality("unavailable")

    arcs = [float(frame.arc_degrees) for frame in arc_frames]
    overall_min = min(arcs)
    overall_max = max(arcs)
    deltas = _arc_deltas(arc_frames)
    if not deltas:
        return _ArcQuality(
            "unavailable", min_arc=overall_min, max_arc=overall_max
        )

    minimum = min(range(len(arcs)), key=arcs.__getitem__)
    edge = max(1, round(_INTERIOR_MIN_EDGE_FRACTION * len(arcs)))
    interior = (
        edge <= minimum <= len(arcs) - 1 - edge
        and arcs[minimum] <= arcs[0] - _ARC_TOLERANCE_DEGREES
        and arcs[minimum] <= arcs[-1] - _ARC_TOLERANCE_DEGREES
    )
    if interior:
        ingress = _phase_metrics(
            arcs[: minimum + 1],
            (
                (delta, arcs[position])
                for position, delta in deltas
                if position < minimum
            ),
            positive=True,
        )
        egress = _phase_metrics(
            arcs[minimum:],
            (
                (delta, arcs[position])
                for position, delta in deltas
                if position >= minimum
            ),
            positive=False,
        )
        return _ArcQuality(
            "interior minimum",
            ingress=ingress,
            egress=egress,
            min_arc=overall_min,
            max_arc=overall_max,
        )

    net = arcs[-1] - arcs[0]
    if net < -_ARC_TOLERANCE_DEGREES:
        ingress = _phase_metrics(
            arcs,
            ((delta, arcs[position]) for position, delta in deltas),
            positive=True,
        )
        return _ArcQuality(
            "ingress-only",
            ingress=ingress,
            min_arc=overall_min,
            max_arc=overall_max,
        )
    if net > _ARC_TOLERANCE_DEGREES:
        egress = _phase_metrics(
            arcs,
            ((delta, arcs[position]) for position, delta in deltas),
            positive=False,
        )
        return _ArcQuality(
            "egress-only",
            egress=egress,
            min_arc=overall_min,
            max_arc=overall_max,
        )

    step_values = [delta for _, delta in deltas]
    center = statistics.median(step_values)
    mad = float(statistics.median(abs(value - center) for value in step_values))
    positive_count = sum(
        delta > _ARC_TOLERANCE_DEGREES for _, delta in deltas
    )
    negative_count = sum(
        delta < -_ARC_TOLERANCE_DEGREES for _, delta in deltas
    )
    return _ArcQuality(
        "ambiguous",
        mad=mad,
        positive_count=positive_count,
        negative_count=negative_count,
        min_arc=overall_min,
        max_arc=overall_max,
    )


def _percentile(values: Iterable[float], percentile: float) -> float | None:
    materialized = sorted(values)
    if not materialized:
        return None
    if len(materialized) == 1:
        return float(materialized[0])
    position = (len(materialized) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(materialized) - 1)
    fraction = position - lower
    return float(
        materialized[lower] * (1.0 - fraction)
        + materialized[upper] * fraction
    )


def summarize_eclipse_quality(
    frames: Iterable[EclipseFrameDiagnostic] | None,
) -> EclipseQualityReport | None:
    if frames is None:
        return None
    accepted = _accepted_frames(frames)
    if not accepted:
        return None

    radius_by_arc, radius_worst, radius_bins, radius_overall = _radius_by_arc(
        accepted
    )
    radius_step_mad, radius_step_max = _radius_steps(accepted)
    arc_quality = _arc_quality(accepted)
    contrasts = [
        frame.contrast for frame in accepted if frame.contrast is not None
    ]
    residuals = [
        frame.residual for frame in accepted if frame.residual is not None
    ]
    inlier_ratios = [
        frame.inliers / frame.points
        for frame in accepted
        if frame.inliers is not None
        and frame.points is not None
        and frame.points > 0
    ]
    return EclipseQualityReport(
        accepted_count=len(accepted),
        radius_by_arc=radius_by_arc,
        radius_by_arc_worst=radius_worst,
        radius_bin_count=radius_bins,
        radius_overall=radius_overall,
        radius_step_mad=radius_step_mad,
        radius_step_max=radius_step_max,
        arc_mode=arc_quality.mode,
        ingress=arc_quality.ingress,
        egress=arc_quality.egress,
        arc_min=arc_quality.min_arc,
        arc_max=arc_quality.max_arc,
        arc_mad=arc_quality.mad,
        positive_count=arc_quality.positive_count,
        negative_count=arc_quality.negative_count,
        contrast_median=_median(contrasts),
        contrast_p10=_percentile(contrasts, 0.1),
        residual_median=_median(residuals),
        inlier_ratio_median=_median(inlier_ratios),
    )


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:.1f}%"


def _degrees(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.1f}°"


def _phase_text(label: str, phase: ArcPhase, *, ingress: bool) -> str:
    if phase.min_arc is not None and phase.max_arc is not None:
        if ingress:
            range_text = f"max {phase.max_arc:.1f}°, min {phase.min_arc:.1f}°"
        else:
            range_text = f"min {phase.min_arc:.1f}°, max {phase.max_arc:.1f}°"
    else:
        range_text = "min n/a, max n/a"

    noun = "positive step" if ingress else "negative step"
    suffix = "" if phase.count == 1 else "s"
    steps = f"{phase.count} {noun}{suffix}"
    details = []
    if phase.max_step is not None:
        details.append(f"max step {_degrees(phase.max_step)}")
    if phase.max_step_fraction is not None:
        details.append(f"{_percent(phase.max_step_fraction)} of previous arc")
    if details:
        steps += f" ({', '.join(details)})"
    return f"{label}: {range_text}; {steps}"


def _correct_text(phase: ArcPhase, *, ingress: bool) -> str:
    noun = "negative step" if ingress else "positive step"
    suffix = "" if phase.correct_count == 1 else "s"
    details = []
    if phase.correct_median_step is not None:
        median = f"median {_degrees(phase.correct_median_step)}"
        if phase.correct_median_fraction is not None:
            median += f" ({_percent(phase.correct_median_fraction)} of previous arc)"
        details.append(median)
    else:
        details.append("median n/a")
    if phase.correct_max_step is not None:
        maximum = f"max {_degrees(phase.correct_max_step)}"
        if phase.correct_max_fraction is not None:
            maximum += f" ({_percent(phase.correct_max_fraction)} of previous arc)"
        details.append(maximum)
    else:
        details.append("max n/a")
    return (
        f"correct: {phase.correct_count} {noun}{suffix}; "
        + ", ".join(details)
    )


def format_eclipse_quality(report: EclipseQualityReport) -> list[str]:
    lines = ["Eclipse circle quality:"]
    if report.radius_by_arc is not None:
        lines.append(
            "  radius by arc: median "
            f"{_percent(report.radius_by_arc)}, worst "
            f"{_percent(report.radius_by_arc_worst)} "
            f"({report.radius_bin_count} bin(s))"
        )
    elif report.radius_overall is not None:
        lines.append(f"  radius (overall): MAD/median {_percent(report.radius_overall)}")
    else:
        lines.append("  radius by arc: n/a")

    if report.radius_step_mad is not None:
        lines.append(
            "  radius step: MAD "
            f"{report.radius_step_mad:.2f} px, max "
            f"{report.radius_step_max:.2f} px"
        )
    else:
        lines.append("  radius step: n/a")

    if report.arc_mode == "interior minimum":
        lines.append("  arc: interior minimum")
        lines.append(
            "    " + _phase_text("ingress", report.ingress, ingress=True)
        )
        lines.append("      " + _correct_text(report.ingress, ingress=True))
        lines.append(
            "    " + _phase_text("egress", report.egress, ingress=False)
        )
        lines.append("      " + _correct_text(report.egress, ingress=False))
    elif report.arc_mode == "ingress-only":
        lines.append("  arc: ingress-only")
        lines.append(
            "    " + _phase_text("ingress", report.ingress, ingress=True)
        )
        lines.append("      " + _correct_text(report.ingress, ingress=True))
    elif report.arc_mode == "egress-only":
        lines.append("  arc: egress-only")
        lines.append(
            "    " + _phase_text("egress", report.egress, ingress=False)
        )
        lines.append("      " + _correct_text(report.egress, ingress=False))
    elif report.arc_mode == "ambiguous":
        lines.append("  arc: ambiguous")
        lines.append(
            "    range: "
            f"min {report.arc_min:.1f}°, max {report.arc_max:.1f}°; "
            f"MAD Δarc {report.arc_mad:.1f}°, "
            f"+{report.positive_count}/-{report.negative_count} step(s)"
        )
    else:
        lines.append("  arc: n/a")

    if report.contrast_median is not None:
        contrast_p10 = (
            "n/a"
            if report.contrast_p10 is None
            else f"{report.contrast_p10:.3f}"
        )
        lines.append(
            "  edge contrast: median "
            f"{report.contrast_median:.3f}, p10 {contrast_p10}"
        )
    else:
        lines.append("  edge contrast: n/a")

    if report.residual_median is not None or report.inlier_ratio_median is not None:
        residual = (
            "n/a"
            if report.residual_median is None
            else f"{report.residual_median:.2f} px"
        )
        inlier_ratio = (
            "n/a"
            if report.inlier_ratio_median is None
            else f"{report.inlier_ratio_median:.3f}"
        )
        lines.append(
            f"  fit: median residual {residual}, median inlier ratio {inlier_ratio}"
        )
    else:
        lines.append("  fit: n/a")
    return lines


def report_eclipse_quality(
    frames: Iterable[EclipseFrameDiagnostic] | None,
) -> None:
    report = summarize_eclipse_quality(frames)
    if report is None:
        return
    for line in format_eclipse_quality(report):
        logger.info(line)
