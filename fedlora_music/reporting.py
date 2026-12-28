"""Reporting utilities: variant comparisons, privacy-utility trade-offs, JSON summaries, and SVGs.

Zero external plotting dependencies: SVG charts are rendered directly so CI, sandboxes,
and headless environments always produce crisp, reproducible visual reports alongside
machine-readable JSON/CSV summaries.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any
from xml.sax.saxutils import escape

VARIANT_ORDER: tuple[str, ...] = ("base", "global", "personal", "fused")
VARIANT_LABELS: dict[str, str] = {
    "base": "Base (no adaptation)",
    "global": "Global (federated shared)",
    "personal": "Personal (local-only)",
    "fused": "Fused (global + personal)",
}
VARIANT_COLORS: dict[str, str] = {
    "base": "#64748b",
    "global": "#2563eb",
    "personal": "#d97706",
    "fused": "#059669",
}


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _variant_key(row: Mapping[str, Any]) -> str:
    return str(row.get("variant") or row.get("model") or "")


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _fmt_delta(v: float | None) -> str:
    if v is None:
        return "-"
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.4g}"


def variant_comparison(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare ``base``, ``global``, ``personal``, and ``fused`` variants across all runs."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        name = _variant_key(row)
        if name:
            grouped.setdefault(name, []).append(row)

    metrics = (
        "heldout_loss",
        "kad_to_reference",
        "personalization_gap",
        "personalization_top1",
        "prompt_adherence",
        "diversity",
        "copy_rate",
    )

    means: dict[str, dict[str, float | None]] = {}
    for name in [*VARIANT_ORDER, *(k for k in sorted(grouped) if k not in VARIANT_ORDER)]:
        if name not in grouped:
            continue
        bucket = grouped[name]
        entry: dict[str, float | None] = {}
        for m in metrics:
            vals = [v for r in bucket if (v := _to_float(r.get(m))) is not None]
            entry[m] = fmean(vals) if vals else None
        means[name] = entry

    base = means.get("base", {})
    variants_out: list[dict[str, Any]] = []
    for name, entry in means.items():
        base_loss = base.get("heldout_loss")
        loss = entry.get("heldout_loss")
        base_kad = base.get("kad_to_reference")
        kad = entry.get("kad_to_reference")
        base_gap = base.get("personalization_gap")
        gap = entry.get("personalization_gap")
        variants_out.append(
            {
                "variant": name,
                "label": VARIANT_LABELS.get(name, name),
                **entry,
                "delta_heldout_loss_vs_base": (
                    loss - base_loss if loss is not None and base_loss is not None else None
                ),
                "delta_kad_vs_base": (
                    kad - base_kad if kad is not None and base_kad is not None else None
                ),
                "delta_personalization_gap_vs_base": (
                    gap - base_gap if gap is not None and base_gap is not None else None
                ),
            }
        )

    def _best(metric: str, *, lower_is_better: bool) -> str | None:
        scored = [
            (r["variant"], r[metric])
            for r in variants_out
            if r[metric] is not None and r["variant"] != "base"
        ]
        if not scored:
            return None
        key_fn = (lambda item: item[1]) if lower_is_better else (lambda item: -item[1])
        return min(scored, key=key_fn)[0]

    return {
        "variants": variants_out,
        "best_by_metric": {
            "heldout_loss": _best("heldout_loss", lower_is_better=True),
            "kad_to_reference": _best("kad_to_reference", lower_is_better=True),
            "personalization_gap": _best("personalization_gap", lower_is_better=False),
            "personalization_top1": _best("personalization_top1", lower_is_better=False),
        },
    }


def privacy_utility_tradeoff(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build privacy-budget (sigma, epsilon) vs utility records ordered strictest to loosest."""
    base_losses = [
        v
        for r in rows
        if _variant_key(r) == "base" and (v := _to_float(r.get("heldout_loss"))) is not None
    ]
    base_kads = [
        v
        for r in rows
        if _variant_key(r) == "base" and (v := _to_float(r.get("kad_to_reference"))) is not None
    ]
    base_loss = fmean(base_losses) if base_losses else None
    base_kad = fmean(base_kads) if base_kads else None

    grouped: dict[tuple[float, float, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        name = _variant_key(row)
        if name == "base" or not name:
            continue
        sigma = _to_float(row.get("sigma"))
        eps = _to_float(row.get("epsilon"))
        if sigma is None or eps is None:
            continue
        grouped.setdefault((sigma, eps, name), []).append(row)

    out: list[dict[str, Any]] = []
    for (sigma, eps, name), bucket in sorted(
        grouped.items(),
        key=lambda item: (
            item[0][1],
            VARIANT_ORDER.index(item[0][2]) if item[0][2] in VARIANT_ORDER else 99,
        ),
    ):
        losses = [v for r in bucket if (v := _to_float(r.get("heldout_loss"))) is not None]
        kads = [v for r in bucket if (v := _to_float(r.get("kad_to_reference"))) is not None]
        gaps = [v for r in bucket if (v := _to_float(r.get("personalization_gap"))) is not None]
        copies = [v for r in bucket if (v := _to_float(r.get("copy_rate"))) is not None]

        loss = fmean(losses) if losses else None
        kad = fmean(kads) if kads else None
        gap = fmean(gaps) if gaps else None
        copy_rate = fmean(copies) if copies else None

        loss_reduction = base_loss - loss if base_loss is not None and loss is not None else None
        kad_reduction = base_kad - kad if base_kad is not None and kad is not None else None
        loss_red_per_eps = loss_reduction / eps if loss_reduction is not None and eps > 0 else None
        out.append(
            {
                "sigma": sigma,
                "epsilon": eps,
                "variant": name,
                "heldout_loss": loss,
                "loss_reduction_vs_base": loss_reduction,
                "loss_reduction_per_epsilon": loss_red_per_eps,
                "kad_to_reference": kad,
                "kad_reduction_vs_base": kad_reduction,
                "personalization_gap": gap,
                "copy_rate": copy_rate,
            }
        )
    return out


def render_variant_comparison_md(comparison: Mapping[str, Any]) -> str:
    variants = comparison.get("variants", [])
    if not variants:
        return ""
    lines = [
        "## Model variant comparison (base vs global vs personal vs fused)\n",
        (
            "| variant | role | heldout_loss | Δ loss vs base | "
            "kad_to_reference | personalization_gap | copy_rate |"
        ),
        "|---|---|---|---|---|---|---|",
    ]
    for v in variants:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(v["variant"]),
                    str(v["label"]),
                    _fmt(v.get("heldout_loss")),
                    _fmt_delta(v.get("delta_heldout_loss_vs_base")),
                    _fmt(v.get("kad_to_reference")),
                    _fmt(v.get("personalization_gap")),
                    _fmt(v.get("copy_rate")),
                ]
            )
            + " |"
        )
    best = comparison.get("best_by_metric", {})
    notes = [f"`{k}` → **{v}**" for k, v in best.items() if v is not None]
    if notes:
        lines.append("\nBest adapted variant: " + ", ".join(notes) + ".")
    return "\n".join(lines) + "\n"


def render_privacy_utility_md(tradeoff: Sequence[Mapping[str, Any]]) -> str:
    if not tradeoff:
        return ""
    lines = [
        "## Privacy-budget vs utility trade-off\n",
        "Ordered from strictest (lowest ε / highest sigma) to loosest privacy budget. "
        "Positive `loss_reduction_vs_base` means lower held-out loss than `base`.\n",
        (
            "| sigma | epsilon | variant | heldout_loss | loss_reduction_vs_base | "
            "reduction / ε | personalization_gap | copy_rate |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in tradeoff:
        lines.append(
            "| "
            + " | ".join(
                [
                    _fmt(r.get("sigma")),
                    _fmt(r.get("epsilon")),
                    str(r["variant"]),
                    _fmt(r.get("heldout_loss")),
                    _fmt_delta(r.get("loss_reduction_vs_base")),
                    _fmt_delta(r.get("loss_reduction_per_epsilon")),
                    _fmt(r.get("personalization_gap")),
                    _fmt(r.get("copy_rate")),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


# -- Zero-dependency SVG plots -------------------------------------------------------


def render_privacy_utility_svg(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str = "heldout_loss",
    title: str = "Privacy Budget (ε) vs Utility",
) -> str | None:
    """Render a standalone SVG line/scatter plot of ε (x-axis) vs ``metric`` (y-axis)."""
    tradeoff = privacy_utility_tradeoff(rows)
    series: dict[str, list[tuple[float, float]]] = {}
    for r in tradeoff:
        x = _to_float(r.get("epsilon"))
        y = _to_float(r.get(metric))
        if x is not None and y is not None:
            series.setdefault(str(r["variant"]), []).append((x, y))

    base_vals = [
        v for r in rows if _variant_key(r) == "base" and (v := _to_float(r.get(metric))) is not None
    ]
    base_y = fmean(base_vals) if base_vals else None

    all_points = [pt for pts in series.values() for pt in pts]
    if not all_points:
        return None

    w, h = 680, 380
    pad_l, pad_r, pad_t, pad_b = 72, 28, 48, 64
    plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b

    xs = [p[0] for p in all_points]
    ys = [p[1] for p in all_points] + ([base_y] if base_y is not None else [])
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if math.isclose(x_min, x_max):
        x_min, x_max = max(0.0, x_min - 1.0), x_max + 1.0
    if math.isclose(y_min, y_max):
        pad = max(abs(y_min) * 0.1, 0.1)
        y_min, y_max = y_min - pad, y_max + pad
    else:
        y_pad = (y_max - y_min) * 0.12
        y_min, y_max = y_min - y_pad, y_max + y_pad

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return pad_t + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        f'<text x="{w / 2:.1f}" y="26" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="#0f172a">{escape(title)}</text>',
    ]

    # Gridlines & Y ticks
    for i in range(5):
        frac = i / 4.0
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="#475569">{yv:.3g}</text>'
        )

    # X ticks
    unique_xs = sorted({round(x, 6) for x in xs})
    ticks = (
        unique_xs if len(unique_xs) <= 6 else [x_min + i * (x_max - x_min) / 4 for i in range(5)]
    )
    for xv in ticks:
        xp = sx(xv)
        parts.append(
            f'<line x1="{xp:.1f}" y1="{pad_t}" x2="{xp:.1f}" y2="{pad_t + plot_h}" '
            'stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xp:.1f}" y="{pad_t + plot_h + 18}" text-anchor="middle" font-size="11" '
            f'fill="#475569">{xv:.3g}</text>'
        )

    # Axes & labels
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        'stroke="#334155" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" '
        'stroke="#334155" stroke-width="1.2"/>'
    )
    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 24}" text-anchor="middle" font-size="12" '
        'fill="#334155">Privacy budget ε (lower = stricter privacy)</text>'
    )
    ymid = pad_t + plot_h / 2
    parts.append(
        f'<text x="18" y="{ymid:.1f}" text-anchor="middle" font-size="12" '
        f'fill="#334155" transform="rotate(-90 18 {ymid:.1f})">{escape(metric)}</text>'
    )

    # Base reference dashed line
    if base_y is not None:
        by = sy(base_y)
        parts.append(
            f'<line x1="{pad_l}" y1="{by:.1f}" x2="{w - pad_r}" y2="{by:.1f}" '
            f'stroke="{VARIANT_COLORS["base"]}" stroke-width="1.5" stroke-dasharray="6,4"/>'
        )
        parts.append(
            f'<text x="{w - pad_r - 4}" y="{by - 6:.1f}" text-anchor="end" font-size="10" '
            f'fill="{VARIANT_COLORS["base"]}">base ({base_y:.3g})</text>'
        )

    # Series lines and markers
    ordered_names = [n for n in VARIANT_ORDER if n in series] + [
        n for n in sorted(series) if n not in VARIANT_ORDER
    ]
    for name in ordered_names:
        pts = sorted(series[name], key=lambda item: item[0])
        color = VARIANT_COLORS.get(name, "#475569")
        if len(pts) >= 2:
            poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}"/>'
            )
        for x, y in pts:
            parts.append(
                f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4.2" fill="{color}" '
                'stroke="#ffffff" stroke-width="1.2"/>'
            )

    # Legend
    lx = pad_l
    ly = h - 8
    for name in ordered_names:
        color = VARIANT_COLORS.get(name, "#475569")
        parts.append(f'<circle cx="{lx + 6}" cy="{ly - 4}" r="4.5" fill="{color}"/>')
        parts.append(
            f'<text x="{lx + 15}" y="{ly}" font-size="11" fill="#1e293b">{escape(name)}</text>'
        )
        lx += 95

    parts.append("</svg>\n")
    return "\n".join(parts)


def render_variant_comparison_svg(
    comparison: Mapping[str, Any],
    *,
    metric: str = "heldout_loss",
    title: str = "Model Variant Comparison",
) -> str | None:
    """Render a standalone SVG bar chart comparing ``base``, ``global``, ``personal``, ``fused``."""
    entries = [
        (str(v["variant"]), val)
        for v in comparison.get("variants", [])
        if (val := _to_float(v.get(metric))) is not None
    ]
    if not entries:
        return None

    w, h = 640, 340
    pad_l, pad_r, pad_t, pad_b = 72, 28, 48, 56
    plot_w, plot_h = w - pad_l - pad_r, h - pad_t - pad_b

    vals = [v for _, v in entries]
    y_min = min(0.0, min(vals))
    y_max = max(vals) * 1.15 if max(vals) > 0 else 1.0
    if math.isclose(y_min, y_max):
        y_max = y_min + 1.0

    def sy(y: float) -> float:
        return pad_t + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    zero_y = sy(0.0)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'font-family="system-ui, -apple-system, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="8"/>',
        f'<text x="{w / 2:.1f}" y="26" text-anchor="middle" font-size="15" font-weight="600" '
        f'fill="#0f172a">{escape(title)} ({escape(metric)})</text>',
    ]

    for i in range(5):
        yv = y_min + i * (y_max - y_min) / 4.0
        yp = sy(yv)
        parts.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" font-size="11" '
            f'fill="#475569">{yv:.3g}</text>'
        )

    parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
        'stroke="#334155" stroke-width="1.2"/>'
    )
    parts.append(
        f'<line x1="{pad_l}" y1="{zero_y:.1f}" x2="{w - pad_r}" y2="{zero_y:.1f}" '
        'stroke="#334155" stroke-width="1.2"/>'
    )

    slot_w = plot_w / len(entries)
    bar_w = min(slot_w * 0.56, 84.0)
    for idx, (name, val) in enumerate(entries):
        cx = pad_l + (idx + 0.5) * slot_w
        bx = cx - bar_w / 2.0
        y_top = min(sy(val), zero_y)
        bar_h = max(abs(sy(val) - zero_y), 1.5)
        color = VARIANT_COLORS.get(name, "#475569")
        parts.append(
            f'<rect x="{bx:.1f}" y="{y_top:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" '
            f'fill="{color}" rx="4"/>'
        )
        label_y = y_top - 6 if val >= 0 else y_top + bar_h + 14
        parts.append(
            f'<text x="{cx:.1f}" y="{label_y:.1f}" text-anchor="middle" font-size="11" '
            f'font-weight="600" fill="#0f172a">{val:.4g}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{pad_t + plot_h + 22}" text-anchor="middle" font-size="12" '
            f'fill="#1e293b">{escape(name)}</text>'
        )

    parts.append("</svg>\n")
    return "\n".join(parts)


def write_plots(
    rows: Sequence[Mapping[str, Any]],
    comparison: Mapping[str, Any],
    plots_dir: Path,
    *,
    title_prefix: str = "",
) -> dict[str, str]:
    """Write SVG plots under ``plots_dir`` and return ``{plot_name: relative_path}``."""
    written: dict[str, str] = {}
    prefix = f"{title_prefix}: " if title_prefix else ""

    # Pick primary utility metric available in the rows (prefer heldout_loss, fallback to KAD).
    primary = "heldout_loss"
    if not any(_to_float(r.get(primary)) is not None for r in rows):
        primary = "kad_to_reference"

    pu_svg = render_privacy_utility_svg(
        rows, metric=primary, title=f"{prefix}Privacy Budget (ε) vs {primary}"
    )
    if pu_svg is not None:
        plots_dir.mkdir(parents=True, exist_ok=True)
        out = plots_dir / "privacy_utility.svg"
        out.write_text(pu_svg, encoding="utf-8")
        written["privacy_utility"] = f"{plots_dir.name}/{out.name}"

    vc_svg = render_variant_comparison_svg(
        comparison, metric=primary, title=f"{prefix}Variant Comparison"
    )
    if vc_svg is not None:
        plots_dir.mkdir(parents=True, exist_ok=True)
        out = plots_dir / "variant_comparison.svg"
        out.write_text(vc_svg, encoding="utf-8")
        written["variant_comparison"] = f"{plots_dir.name}/{out.name}"

    return written
