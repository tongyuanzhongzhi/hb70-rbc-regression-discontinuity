#!/usr/bin/env python3
"""Redraw the CHEST figures from locked outputs. Does not refit any bootstrap."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
DEST = ROOT / "chest" / "figures"
DEST.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
VERM = "#D55E00"
INK = "#222222"
MUTED = "#4D4D4D"


def style() -> None:
    rcParams.update({
        "font.family": "Arial",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    })


def panel_letter(ax, letter: str) -> None:
    ax.text(
        -0.08, 1.08, letter, transform=ax.transAxes,
        fontsize=13, fontweight="bold", color=INK, va="bottom", ha="left",
    )


def save(fig, name: str) -> None:
    fig.savefig(DEST / f"{name}.png", dpi=300)
    fig.savefig(DEST / f"{name}.pdf")
    fig.savefig(DEST / f"{name}.tif", dpi=300)
    plt.close(fig)


def local_line(r, y, side) -> tuple[np.ndarray, np.ndarray]:
    h = 0.5
    m = (np.abs(r) <= h + 1e-9) & side
    rr = r[m]
    yy = y[m]
    w = np.clip(1 - np.abs(rr) / h, 0, None)
    keep = w > 0
    rr, yy, w = rr[keep], yy[keep], w[keep]
    x = np.column_stack([np.ones(len(rr)), rr])
    beta = np.linalg.solve(x.T @ (x * w[:, None]), x.T @ (w * yy))
    grid = np.linspace(rr.min(), rr.max(), 80)
    return grid + 7.0, beta[0] + beta[1] * grid


def figure_rd() -> None:
    wide = pd.read_csv(OUT / "cohort_wide.csv")
    s = wide.loc[~wide["admission_type"].isin(["ELECTIVE", "SURGICAL SAME DAY ADMISSION"])]
    s = s.loc[(s["rbc_prior_6h"] == 0) & (s["or_pacu_12h"] == 0) & (s["high_dose_pressor"] == 0)]
    if len(s) != 9471:
        raise SystemExit(f"eligible cohort is {len(s)}, expected 9471")
    hb = s["hb_gdl"].to_numpy(float)
    r = hb - 7.0
    y = s["dead_30"].to_numpy(float)
    d = s["tx_6h"].to_numpy(float)
    values = np.round(np.arange(6.0, 8.0, 0.1), 2)
    mids, ns, tx, dead = [], [], [], []
    for value in values:
        m = np.isclose(hb, value, atol=0.001, rtol=0)
        nn = int(m.sum())
        if nn == 0:
            continue
        mids.append(float(value))
        ns.append(nn)
        tx.append(float(d[m].mean()))
        dead.append(float(y[m].mean()))
    mids = np.array(mids)
    ns = np.array(ns)
    tx = np.array(tx)
    dead = np.array(dead)
    locked = json.loads((OUT / "results.json").read_text())
    if abs(locked["primary_6h"]["itt"] + 0.017722070335625117) > 1e-12:
        raise SystemExit("locked mortality jump changed")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), constrained_layout=True)
    series = (
        (axes[0], tx, d, "A", "Transfused within 6 hours", 0.72),
        (axes[1], dead, y, "B", "Dead by 30 days", 0.50),
    )
    for ax, est, outcome, letter, title, ymax in series:
        se = np.sqrt(np.clip(est * (1 - est) / ns, 0, None))
        ax.errorbar(
            mids, est, yerr=1.96 * se, fmt="o", ms=3.2, color=INK,
            ecolor="#8A8A8A", elinewidth=0.55, capsize=0, lw=0, zorder=2,
        )
        for side, color in ((r < 0, BLUE), (r >= 0, VERM)):
            gx, gy = local_line(r, outcome, side)
            ax.plot(gx, gy, color=color, lw=1.7, zorder=3, solid_capstyle="round")
        ax.axvline(7.0, color=MUTED, lw=0.6, ls=(0, (2.2, 1.8)))
        ax.set_xlim(5.95, 8.05)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("Laboratory hemoglobin, g/dL", fontsize=9, color=INK)
        ax.set_ylabel("Proportion", fontsize=9, color=INK)
        ax.set_title(title, fontsize=11, loc="left", color=INK, pad=8)
        ax.tick_params(labelsize=8, colors=INK)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        panel_letter(ax, letter)
    save(fig, "figure1_threshold")

    fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
    ax.bar(mids, ns, width=0.072, color=BLUE, edgecolor="none")
    ax.axvline(6.95, color=MUTED, lw=0.8, ls=(0, (2.2, 1.8)))
    ax.set_xlim(5.95, 7.98)
    ax.set_xlabel("Laboratory hemoglobin, g/dL", fontsize=9)
    ax.set_ylabel("Intensive care stays", fontsize=9)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _pos: f"{int(value):,}"))
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save(fig, "efigure1_counts")
    print("figure 1 and eFigure 1 written", int(ns.sum()))


def figure_forest() -> None:
    locked = json.loads((OUT / "results.json").read_text())
    sens = locked["sensitivity"]
    rows = [
        ("Adjacent bins, 6.9 vs 7.0 g/dL", sens["h_0.2"], False),
        ("Bandwidth 1.0 g/dL", sens["h_1.0"], False),
        ("Donut, excluding 7.0 g/dL", sens["donut"], False),
        ("Local quadratic", sens["quadratic"], False),
        ("Date of death only", sens["dod_only"], False),
        ("In-hospital death only", sens["hosp_only"], False),
        ("Same-day surgical admissions restored", sens["include_same_day_surgical"], False),
        ("Operating-room exclusion omitted", sens["no_or_pacu_exclusion"], False),
        ("Pre-index transfusion ban, 12 hours", sens["prior_transfusion_ban_12h"], False),
        ("Age and sex in the model", sens["age_sex_adjusted_hc1"], True),
        ("Acute coronary syndrome", sens["acs"], False),
        ("No acute coronary syndrome", sens["non_acs"], False),
    ]
    labels, est, lo, hi = [], [], [], []
    z = 1.959963984540054
    for label, row, model in rows:
        e = 100 * row["itt"]
        if model:
            a = 100 * (row["itt"] - z * row["itt_se_hc1"])
            b = 100 * (row["itt"] + z * row["itt_se_hc1"])
        else:
            a = 100 * row["itt_ci"][0]
            b = 100 * row["itt_ci"][1]
        labels.append(label)
        est.append(e)
        lo.append(a)
        hi.append(b)
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(7.15, 4.55), constrained_layout=True)
    for yi, e, a, b in zip(y, est, lo, hi):
        ax.plot([a, b], [yi, yi], color=BLUE, lw=1.35, solid_capstyle="round", zorder=2)
        ax.plot(e, yi, "o", color=BLUE, ms=4.2, zorder=3)
    ax.axvline(0, color=MUTED, lw=0.6)
    primary = 100 * locked["primary_6h"]["itt"]
    ax.axvline(primary, color=VERM, lw=0.7, ls=(0, (2.4, 1.6)))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("30-day mortality jump, percentage points", fontsize=9)
    ax.set_xlim(-20, 36)
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    save(fig, "figure2_mortality")
    print("figure 2 written", round(primary, 2))


def _km(hours_icu, hours_tx, horizon=24.0):
    icu = np.asarray(hours_icu, dtype=float)
    tx = np.asarray(hours_tx, dtype=float)
    event = np.isfinite(tx) & (tx <= icu + 1e-9)
    time = np.where(event, tx, icu)
    order = np.argsort(time, kind="mergesort")
    time = time[order]
    event = event[order].astype(int)
    n = len(time)
    grid = [0.0]
    risk = [0.0]
    survival = 1.0
    i = 0
    while i < n and time[i] <= horizon + 1e-9:
        t = time[i]
        j = i + 1
        while j < n and time[j] == t:
            j += 1
        d = int(event[i:j].sum())
        n_risk = n - i
        if d > 0 and n_risk > 0:
            survival *= 1.0 - d / n_risk
        grid.append(float(min(t, horizon)))
        risk.append(float(1.0 - survival))
        i = j
    if grid[-1] < horizon:
        grid.append(horizon)
        risk.append(risk[-1])
    at_risk = []
    for hour in (0, 6, 12, 18, 24):
        at_risk.append(int(np.sum(time >= hour - 1e-9)))
    return np.array(grid), np.array(risk), at_risk


def figure_km() -> None:
    primary = pd.read_csv(OUT / "cohort_primary.csv")
    stay = pd.read_csv(OUT / "posthoc_stay.csv")
    df = primary.merge(stay, on="stay_id", how="inner", validate="one_to_one")
    below = df[np.isclose(df["hb_gdl"], 6.9)]
    above = df[np.isclose(df["hb_gdl"], 7.0)]
    if len(below) != 272 or len(above) != 334:
        raise SystemExit(f"adjacent bins {len(below)} {len(above)}")
    tb, rb, risk_b = _km(below["hours_icu"], below["hours_to_first_tx"])
    ta, ra, risk_a = _km(above["hours_icu"], above["hours_to_first_tx"])
    icu_b = [int(np.sum(below["hours_icu"].to_numpy(float) >= h - 1e-9)) for h in (0, 6, 12, 18, 24)]
    icu_a = [int(np.sum(above["hours_icu"].to_numpy(float) >= h - 1e-9)) for h in (0, 6, 12, 18, 24)]
    if icu_b[4] != 210 or icu_a[4] != 252:
        raise SystemExit(f"24-hour ICU counts {icu_b[4]} {icu_a[4]}")
    if risk_b != [272, 147, 103, 85, 77] or risk_a != [334, 219, 171, 141, 123]:
        raise SystemExit(f"risk table changed {risk_b} {risk_a}")
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.step(tb, rb, where="post", color=BLUE, lw=1.7, label="6.9 g/dL")
    ax.step(ta, ra, where="post", color=VERM, lw=1.7, label="7.0 g/dL")
    ax.set_xlim(0, 24)
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_ylim(0, 0.82)
    ax.set_xlabel("Hours after the index hemoglobin", fontsize=9, labelpad=6)
    ax.set_ylabel("Cumulative incidence", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    blend = matplotlib.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(0.0, -0.18, "Number at risk", transform=ax.transAxes, ha="left", va="top", fontsize=8, color=INK, clip_on=False)
    ax.text(-0.03, -0.30, "6.9 g/dL", transform=ax.transAxes, ha="right", va="center", fontsize=8, color=BLUE, clip_on=False)
    ax.text(-0.03, -0.40, "7.0 g/dL", transform=ax.transAxes, ha="right", va="center", fontsize=8, color=VERM, clip_on=False)
    for x, n in zip((0, 6, 12, 18, 24), risk_b):
        ax.text(x, -0.30, str(n), transform=blend, ha="center", va="center", fontsize=8, color=INK, clip_on=False)
    for x, n in zip((0, 6, 12, 18, 24), risk_a):
        ax.text(x, -0.40, str(n), transform=blend, ha="center", va="center", fontsize=8, color=INK, clip_on=False)
    fig.subplots_adjust(left=0.20, right=0.98, bottom=0.36, top=0.97)
    save(fig, "efigure2_cumulative")
    print("eFigure 2 at risk", risk_b, risk_a, "still in ICU", icu_b, icu_a)


def main() -> None:
    style()
    figure_rd()
    figure_forest()
    figure_km()


if __name__ == "__main__":
    main()
