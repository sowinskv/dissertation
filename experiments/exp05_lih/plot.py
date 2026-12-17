"""
figures for experiment 05 (LiH: UCCSD vs spin-penalised HEA), drawn from the saved CSV.

run (from repo root):  python experiments/exp05_lih/plot.py [--pl]
input:   results/exp05_lih_results.csv (experiments/exp05_lih/ansatze.py),
         ../exp02_h4/results/exp02_h4_results.csv and exp02_h4_penalty_results.csv (H4 side of the cost figure)
output:  results/fig_exp05_lih.pdf/.png          error vs bond length, with sample difficulty (HF weight)
         results/fig_exp05_cost_h4_lih.pdf/.png  RQ1: worst error vs training cost, H4 (exp02) next to LiH
--pl:    polish labels, decimal comma and no footer for the thesis text (saved with a _pl suffix)
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
OUT = Path(__file__).resolve().parent / "results"   # this experiment's outputs
from src import plotstyle as ps  # noqa: E402
from src.runlog import load  # noqa: E402

BASE_NOTE = "LiH, STO-3G, 10 qubits, noiseless statevector."
PL = "--pl" in sys.argv   # polish version for the thesis text
SUFFIX = "_pl" if PL else ""


def tr(en, pl):
    return pl if PL else en


def footer(fig, text):
    """the thesis versions carry no footer: the caption in the text says it."""
    if not PL:
        ps.footer(fig, text)


def layers_label(L):
    return tr(f"{L} layers", f"{L} warstw{'y' if L < 5 else ''}")


CHEM = tr("chemical accuracy", "dokładność chemiczna")
ERR = (tr("Error vs FCI", "Błąd względem FCI"), tr("mHa, log scale", "mHa, skala logarytmiczna"))
XLAB = tr("Bond length R (Å)", "Długość wiązania R (Å)")


def curve(rows, method, key="dE_mHa"):
    """bond lengths and one value per bond length (deterministic methods)."""
    pts = sorted((r["d_A"], r[key]) for r in rows if r["method"] == method)
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def hea_starts(rows, layers, key="dE_mHa"):
    """per bond length, the values of the 5 random starts of HEA with the given depth."""
    out = defaultdict(list)
    for r in rows:
        if r["method"] == "HEA" and r["layers"] == layers:
            out[r["d_A"]].append(r[key])
    return {d: np.array(v) for d, v in sorted(out.items())}


def fig_error_vs_bond(rows, layers):
    t = ps.theme()
    d, w = curve(rows, "HF", key="hf_weight")
    _, hf = curve(rows, "HF")
    _, cc = curve(rows, "CCSD")
    _, uc = curve(rows, "UCCSD")
    ramp = dict(zip(layers, ps.shades("HEA", len(layers), lightest=0.6)))
    offsets = dict(zip(layers, np.linspace(-0.07, 0.07, len(layers))))

    fig, (ax1, ax2) = ps.figure(nrows=2, height_ratios=[0.5, 1.45], sharex=True, panel_height=2.7)

    # ---- panel 1: correlation strength (same scale as the H4 figure) ----
    ax1.plot(d, 100 * w, color=t["ink"], lw=1.6, marker="o", markersize=3.5,
             markerfacecolor=t["ink"], markeredgecolor=t["surface"])
    ps.panel_title(ax1, tr("HF weight in the exact state", "Udział HF w stanie dokładnym"), "%")
    ax1.set_ylim(0, 110)
    ax1.set_yticks([0, 50, 100])
    ps.number_axis(ax1, "y", decimals=0)

    # ---- panel 2: error vs FCI ----
    ps.log_axis(ax2, "y", every=1)
    ax2.set_ylim(1e-3, 1e3)
    ps.threshold(ax2, ps.CHEM_ACC_MHA, CHEM, above=True)
    ps.plot(ax2, d, hf, "HF")
    ps.plot(ax2, d, np.abs(cc), "CCSD")
    ps.plot(ax2, d, uc, "UCCSD")
    for L in layers:   # best of 5 starts as a marker, the bar spans all 5
        starts = hea_starts(rows, L)
        x = np.array(list(starts)) + offsets[L]
        ax2.vlines(x, [v.min() for v in starts.values()], [v.max() for v in starts.values()],
                   color=ramp[L], lw=1.4, zorder=3)
        ax2.plot(x, [v.min() for v in starts.values()], ls="none", marker="o", markersize=5,
                 markerfacecolor=ramp[L], markeredgecolor=ps.color("HEA"), markeredgewidth=0.6, zorder=4)

    ps.panel_title(ax2, *ERR)
    ax2.set_xlabel(XLAB)
    ax2.set_xticks(d[::2])
    ps.number_axis(ax2, "x", decimals=1)
    ax2.set_xlim(d[0] - 0.1, d[-1] + 0.12)

    key = ["HF", "CCSD", "UCCSD"] + [
        Line2D([], [], ls="none", marker="o", markersize=5, markerfacecolor=ramp[L],
               markeredgecolor=ps.color("HEA"), markeredgewidth=0.6, label=f"HEA, {layers_label(L)}")
        for L in layers]
    ps.header(fig, tr("Error of approximate methods for LiH vs bond length",
                      "Błąd metod przybliżonych dla LiH w funkcji długości wiązania"), key=key, key_cols=3)
    footer(fig, f"{BASE_NOTE} HEA: spin penalty $\\mu$ = 0.1 Ha, 3 bond lengths; marker = best of "
                "5 random starts, bar = all 5. CCSD and UCCSD nearly coincide.")
    ps.end_labels(ax2, d[-1] + 0.1, [(hf[-1], "HF"), (abs(cc[-1]), "CCSD"), (uc[-1], "UCCSD")])
    ps.save(fig, OUT / f"fig_exp05_lih{SUFFIX}")


def _cost_points(uccsd, hea):
    """uccsd: (worst error, median evaluations, CNOT); hea: {bond length: [(error, evaluations), ...]}.
    returns the three points of one molecule: UCCSD, HEA single start (median), HEA best of the starts."""
    per_start = float(np.median([e for v in hea.values() for _, e in v]))
    n = len(next(iter(hea.values())))
    single = max(float(np.median([x for x, _ in v])) for v in hea.values())
    best = max(min(x for x, _ in v) for v in hea.values())
    return uccsd, (single, per_start), (best, n * per_start), n


def fig_cost(rows, h4_rows, h4_pen_rows, layers=6, mu=0.1):
    """RQ1 in one picture: worst error against training cost for H4 (hard) and LiH (easy).
    UCCSD, spin-penalised HEA with one start (median of the starts) and best of the starts."""
    t = ps.theme()
    lih_hea = defaultdict(list)
    for r in rows:
        if r["method"] == "HEA" and r["layers"] == layers:
            lih_hea[r["d_A"]].append((r["dE_mHa"], r["evaluations"]))
    lih_uc = [r for r in rows if r["method"] == "UCCSD"]
    h4_hea = defaultdict(list)
    for r in h4_pen_rows:
        if r["layers"] == layers and r["mu_Ha"] == mu:
            h4_hea[r["d_A"]].append((r["dE_mHa"], r["evaluations"]))
    h4_uc = [r for r in h4_rows if r["method"] == "UCCSD"]
    hea_cnot = {"H4": next(r["cnot"] for r in h4_pen_rows if r["layers"] == layers),
                "LiH": next(r["cnot"] for r in rows if r["method"] == "HEA" and r["layers"] == layers)}
    panels = [
        ("H₄", tr("H₄ chain, 9 spacings (hard samples)", "Łańcuch H₄, 9 odległości (trudne próbki)"), "H4",
         _cost_points((max(r["dE_mHa"] for r in h4_uc), float(np.median([r["evaluations"] for r in h4_uc])),
                       h4_uc[0]["cnot"]), h4_hea)),
        ("LiH", tr("LiH, 3 bond lengths (easy samples)", "LiH, 3 długości wiązania (łatwe próbki)"), "LiH",
         _cost_points((max(r["dE_mHa"] for r in lih_uc if r["d_A"] in lih_hea),
                       float(np.median([r["evaluations"] for r in lih_uc])), lih_uc[0]["cnot"]), lih_hea)),
    ]
    fig, axes = ps.figure(nrows=1, ncols=2, panel_height=3.0, sharey=True)
    fig.subplots_adjust(wspace=0.12, right=0.93)
    hc = ps.color("HEA")
    for ax, (_, title, key, (uc, single, best, n)) in zip(axes, panels):
        ps.log_axis(ax, "x", every=1)
        ps.log_axis(ax, "y", every=1)
        ax.set_xlim(300, 3e7)
        ax.set_ylim(0.03, 30)
        ps.threshold(ax, ps.CHEM_ACC_MHA, CHEM, x=0.02)
        ax.annotate("", xy=(best[1], best[0]), xytext=(single[1], single[0]),
                    arrowprops={"arrowstyle": "->", "color": t["muted"], "lw": 0.8, "shrinkA": 5, "shrinkB": 5})
        ax.plot([single[1]], [single[0]], ls="none", marker="o", markersize=7, markerfacecolor=t["surface"],
                markeredgecolor=hc, markeredgewidth=1.5, zorder=4)
        ax.plot([best[1]], [best[0]], ls="none", marker="o", markersize=7, markerfacecolor=hc,
                markeredgecolor=t["surface"], zorder=4)
        ps.plot(ax, [uc[1]], [uc[0]], "UCCSD", markersize=7)
        cn = int(hea_cnot[key])
        ps.end_label(ax, uc[1], uc[0], f"UCCSD, {int(uc[2])} CNOT", dx_pt=8)
        for (y, x), text in ((single, f"HEA, 1 start, {cn} CNOT"),
                             (best, tr(f"HEA, best of {n}", f"HEA, najlepszy z {n}"))):
            ax.annotate(ps.tex(text), (x, y), xytext=(-9, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=7.5, color=t["ink_2"], annotation_clip=False)
        ax.set_xlabel(tr("Circuit evaluations in training (log scale)", "Uruchomienia obwodu w treningu (skala log.)"))
        ps.panel_title(ax, title)
    axes[0].set_ylabel(tr("Worst error over the bond lengths (mHa)", "Największy błąd spośród odległości (mHa)"))
    key = [Line2D([], [], ls="none", marker=ps.style("UCCSD")["marker"], color=ps.color("UCCSD"), markersize=6,
                  label="VQE-UCCSD"),
           Line2D([], [], ls="none", marker="o", markerfacecolor=t["surface"], markeredgecolor=hc,
                  markeredgewidth=1.5, markersize=6, label=tr("VQE-HEA + penalty, one start (median)",
                                                              "VQE-HEA + kara, jeden start (mediana)")),
           Line2D([], [], ls="none", marker="o", markerfacecolor=hc, markeredgecolor=t["surface"], markersize=6,
                  label=tr("VQE-HEA + penalty, best of 5 starts", "VQE-HEA + kara, najlepszy z 5 startów"))]
    ps.header(fig, tr("Accuracy vs training cost, H₄ and LiH",
                      "Dokładność a koszt treningu, H₄ i LiH"), key=key, key_cols=3)
    footer(fig, f"STO-3G, noiseless statevector. HEA: {layers} layers, penalty $\\mu$ = {mu:g} Ha; cost of the "
                "best of 5 = 5 x the median cost of one start. LiH HEA only at R = 1.5, 2.25, 3.0 Å, UCCSD error "
                "taken at the same R.")
    ps.save(fig, OUT / f"fig_exp05_cost_h4_lih{SUFFIX}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=OUT / "exp05_lih_results.csv")
    parser.add_argument("--pl", action="store_true", help="polish labels, no footer, for the thesis text")
    args = parser.parse_args()
    ps.use(decimal_comma=PL)
    rows = load(args.csv)
    layers = sorted({int(r["layers"]) for r in rows if r["method"] == "HEA"})
    fig_error_vs_bond(rows, layers)
    h4 = OUT.parents[1] / "exp02_h4" / "results"
    fig_cost(rows, load(h4 / "exp02_h4_results.csv"), load(h4 / "exp02_h4_penalty_results.csv"))


if __name__ == "__main__":
    main()
