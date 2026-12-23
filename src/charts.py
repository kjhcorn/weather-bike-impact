"""results/results.json으로 차트를 만듭니다. 실행: python -m src.charts"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BLUE, GRAY, INK, SOFT = "#2F6FDB", "#C9C7C2", "#37352F", "#787774"
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "AppleSDGothicNeo" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK KR", "Apple SD Gothic Neo", "sans-serif"],
                     "axes.unicode_minus": False, "font.size": 13})
OUT = Path("charts")
R = json.loads(Path("results/results.json").read_text(encoding="utf-8"))


def title(ax, t, sub):
    ax.text(0, 1.16, t, transform=ax.transAxes, fontsize=19, fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.08, sub, transform=ax.transAxes, fontsize=13, color=SOFT, va="bottom")


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(SOFT)
    ax.tick_params(left=False, colors=INK)
    ax.set_yticks([])


def event_study(ax):
    keys = ["lead3", "lead2", "lead1", "rained", "lag1", "lag2", "lag3"]
    labels = ["비 오기\n3시간 전", "2시간 전", "1시간 전", "비 오는\n시간", "비 온 뒤\n1시간", "2시간 뒤", "3시간 뒤"]
    ev = R["event_study_within_day"]
    vals = [ev[k]["pct"] for k in keys]
    lo = [ev[k]["pct"] - ev[k]["ci_low"] for k in keys]
    hi = [ev[k]["ci_high"] - ev[k]["pct"] for k in keys]
    colors = [BLUE if k in ("lead1", "rained") else GRAY for k in keys]
    x = range(len(keys))
    ax.bar(x, vals, color=colors, width=0.62)
    ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, v in enumerate(vals):
        ax.text(i, v - (hi[i] if v < 0 else 0) - 3.5, f"{v:.0f}%", ha="center", va="top", fontsize=13,
                fontweight="bold", color=BLUE if colors[i] == BLUE else INK)
    ax.axhline(0, color=SOFT, lw=1)
    ax.set_xticks(list(x), labels, fontsize=12)
    ax.set_ylim(-62, 4)
    clean(ax)
    ax.spines["bottom"].set_visible(False)
    title(ax, "비 오기 1시간 전부터 절반 가까이 줄어듭니다",
          "같은 날 안에서 비교한 대여 변화율 · 세로선은 95% 구간")


def by_level(ax):
    lv = R["by_level_within_day"]
    names = ["약(1mm 이하)", "보통(1~4mm)", "강(4mm 초과)"]
    labels = ["약한 비\n1mm 이하", "보통 비\n1~4mm", "강한 비\n4mm 초과"]
    vals = [lv[n]["pct"] for n in names]
    lo = [lv[n]["pct"] - lv[n]["ci_low"] for n in names]
    hi = [lv[n]["ci_high"] - lv[n]["pct"] for n in names]
    colors = [GRAY, GRAY, BLUE]
    ax.bar(range(3), vals, color=colors, width=0.55)
    ax.errorbar(range(3), vals, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for i, v in enumerate(vals):
        ax.text(i, v - hi[i] - 3.5, f"{v:.0f}%", ha="center", va="top", fontsize=14, fontweight="bold",
                color=BLUE if colors[i] == BLUE else INK)
    ax.axhline(0, color=SOFT, lw=1)
    ax.set_xticks(range(3), labels, fontsize=12)
    ax.set_ylim(-100, 4)
    clean(ax)
    ax.spines["bottom"].set_visible(False)
    title(ax, "비가 셀수록 더 줄어듭니다", "시간당 강수량별 대여 변화율 · 같은 날 안 비교")


def temp_curve(ax):
    tc = R["temp_curve_vs_coldest_bin"]
    ref = R["temp_reference_bin"]
    items = {**{ref: 0.0}, **tc}

    def lo(k):
        return float(k.strip("(]").split(",")[0])

    keys = sorted(items, key=lo)
    mids = [(-9.5 if lo(k) < -50 else 36 if lo(k) >= 34 else lo(k) + 1.5) for k in keys]
    vals = [items[k] for k in keys]
    peak = max(range(len(vals)), key=lambda i: vals[i])
    ax.plot(mids, vals, color=GRAY, lw=2)
    ax.plot(mids[peak], vals[peak], "o", color=BLUE, ms=9)
    ax.text(mids[peak], vals[peak] + 12, f"25~28도 +{vals[peak]:.0f}%", ha="center", color=BLUE,
            fontsize=13, fontweight="bold")
    ax.axhline(0, color=SOFT, lw=1, ls="--")
    ax.text(mids[0], 6, "기준: -2~1도", color=SOFT, fontsize=11)
    ax.set_xlabel("기온 (도)", color=SOFT)
    ax.set_ylim(min(vals) - 15, max(vals) + 35)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(SOFT)
    ax.spines["bottom"].set_color(SOFT)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%")
    title(ax, "28도를 넘으면 오히려 줄어듭니다", "기온 구간별 대여 변화율 · 시간대·요일·월·비를 통제")


def main():
    OUT.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(18, 6.9), gridspec_kw={"width_ratios": [1.45, 1]})
    event_study(axes[0])
    by_level(axes[1])
    fig.subplots_adjust(left=0.03, right=0.98, top=0.8, bottom=0.14, wspace=0.18)
    fig.savefig(OUT / "weather_pair.png", dpi=100, facecolor="white")
    plt.close(fig)
    for name, fn, size in [("event_study.png", event_study, (11, 6.5)), ("rain_level.png", by_level, (8, 6.5)),
                           ("temp_curve.png", temp_curve, (11, 6.5))]:
        fig, ax = plt.subplots(figsize=size)
        fn(ax)
        fig.subplots_adjust(left=0.08 if name == "temp_curve.png" else 0.04, right=0.97, top=0.8, bottom=0.15)
        fig.savefig(OUT / name, dpi=100, facecolor="white")
        plt.close(fig)
    print("저장:", ", ".join(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
