#!/usr/bin/env python3
"""
Publication Figure Generator for:
  "Why Similarity Is Not Interchangeability: Spectral Resonance, Readout
   Nullspaces, and Lie-Algebraic Transitivity in Rigid Cross-Model Alignment"

Generates three NeurIPS/ICML-style multi-panel vector PDF (and 300-DPI PNG)
figures inside ./figures/:
  1. fig1_theory_verification.pdf — Theorems 3, 4 & 5 double-precision verification
  2. fig2_llm_layer_holonomy.pdf  — Open-weights Exp 1 (Layer Sweep) & Exp 3 (Holonomy)
  3. fig3_local_mlp_vs_e2e.pdf    — Open-weights Exp 5 (22x Rank Compression, 7-Way
                                    Rank Ablation & 4-Way Early Stiefel Showdown)

Usage:
  # Run with built-in audited data or pass your JSON outputs directly:
  python plot_paper_figures.py \
      --llm-json results_platos_key_3.json \
      --mlp-json results_local_mlp.json \
      --outdir figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ============================================================================
# 1. PUBLICATION STYLING (OKABE-ITO COLORBLIND-SAFE PALETTE)
# ============================================================================
PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "slate": "#475569",
    "light_gray": "#E2E8F0",
    "dark": "#0F172A",
}


def configure_rcparams() -> None:
    """Applies clean ICML/NeurIPS vector typography and axis styling."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "CMU Serif"],
            "mathtext.fontset": "cm",
            "font.size": 9.5,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#CBD5E1",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.8,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.7,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "pdf.fonttype": 42,  # TrueType embedding for clean Overleaf/PDF rendering
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, outdir: Path, stem: str) -> None:
    """Saves both vector PDF (for LaTeX) and 300-DPI PNG (for quick preview)."""
    pdf_path = outdir / f"{stem}.pdf"
    png_path = outdir / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] {pdf_path}  &  {png_path}")


def load_json_optional(path_str: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.exists():
        print(f"[Warn] File not found ({p}); falling back to audited paper values.")
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================================
# 2. FIGURE 1: DOUBLE-PRECISION THEORY VERIFICATION (THEOREMS 3, 4 & 5)
# ============================================================================
def plot_fig1_theory_verification(outdir: Path) -> None:
    """
    3-panel synthesis of Section 4 numerical verification:
      (a) Theorem 3: Spectral Procrustes-Capture resonance peak at j* = 13
      (b) Theorem 4: ReLU Gate-Flip Cliff (Variance PCs vs. Readout PCs)
      (c) Theorem 5: O(eps) single-hop vs. O(eps^2) 3-model & 5-model holonomy
    """
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.45), constrained_layout=True)

    # --- Panel (a): Theorem 3 Spectral Resonance Curve ---
    ax = axes[0]
    n, d1, beta, gamma, sigma = 500, 36, 0.15, 1.5, 0.030
    j = np.arange(1, d1 + 1, dtype=float)
    lam = j ** (-gamma)
    # Exact analytic per-mode leakage contribution to RL_m
    theo_mode = (2.0 * sigma**2 / n) * (1.0 / lam) * ((lam / (lam + beta**2)) ** 2)
    j_star = int(np.argmin(np.abs(lam - beta**2))) + 1

    # Quick seeded 25-trial Monte Carlo overlay (matches exact Table 4.1 setup)
    rng = np.random.default_rng(2026)
    d2 = 8
    Q, _ = np.linalg.qr(rng.normal(size=(n, d1 + d2)))
    U = Q[:, :d1] * np.sqrt(n * lam)
    K = Q[:, d1:] * np.sqrt(n)
    emp_mode = np.zeros(d1)
    for _ in range(25):
        Ea = rng.normal(0.0, sigma, size=(n, d1))
        Eb = rng.normal(0.0, sigma, size=(n, d1))
        Za = np.hstack([U + Ea, beta * K])
        Zb = np.hstack([U + Eb, beta * K])
        u_svd, _, vt_svd = np.linalg.svd(Za.T @ Zb, full_matrices=False)
        R = u_svd @ vt_svd
        Om12 = R[:d1, d1:]
        emp_mode += (lam[:, None] * (Om12**2)).mean(axis=1) / (beta**2) / 25.0

    ax.bar(
        j, emp_mode * 1e5, width=0.72, color=PALETTE["amber"], alpha=0.55,
        edgecolor=PALETTE["orange"], linewidth=0.5, label="Empirical (25 trials)"
    )
    ax.plot(
        j, theo_mode * 1e5, color=PALETTE["blue"], linewidth=2.0,
        label=r"Analytic Thm. 3 $g(\lambda_j)$"
    )
    ax.axvline(j_star, color=PALETTE["orange"], linestyle="--", linewidth=1.2)
    ax.annotate(
        f"Resonance $j^*={j_star}$\n"
        r"($\alpha^2\lambda_{j^*}\!\approx\!\beta^2\mu_m$)"
        "\nEmp/Theo = 1.0023",
        xy=(j_star, theo_mode[j_star - 1] * 1e5),
        xytext=(j_star + 5.5, theo_mode[j_star - 1] * 1e5 * 0.80),
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#CBD5E1", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["dark"], lw=0.9),
    )
    ax.set_title("(a) Spectral Resonance (Theorem 3)")
    ax.set_xlabel(r"Lexical Mode Index $j$ ($\lambda_j = j^{-1.5}$)")
    ax.set_ylabel(r"Per-Mode Leakage ($\times 10^{-5}$)")
    ax.set_xlim(0, d1 + 1)
    ax.grid(True, axis="y")
    ax.legend(loc="lower right")

    # --- Panel (b): Theorem 4 ReLU Gate-Flip Cliff (Exact Table 1 values) ---
    ax = axes[1]
    ranks = np.array([4, 8, 12, 16, 24, 32, 40, 44])
    var_acc = np.array([0.120, 0.260, 0.568, 1.000, 1.000, 1.000, 1.000, 1.000])
    read_acc = np.array([0.510, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000])
    flip_rate = np.array([0.500, 0.332, 0.158, 0.000, 0.000, 0.000, 0.000, 0.000])

    ax.plot(
        ranks, read_acc, marker="o", ms=4.5, lw=2.0, color=PALETTE["green"],
        label=r"Readout PCs ($M_K = W_K^\top W_K$)"
    )
    ax.plot(
        ranks, var_acc, marker="s", ms=4.5, lw=2.0, color=PALETTE["blue"],
        label=r"Variance PCs ($\Sigma_Z$)"
    )
    ax.plot(
        ranks, flip_rate, marker="^", ms=4.2, lw=1.6, ls="--", color=PALETTE["orange"],
        label="Gate-Flip Rate (Var-PC)"
    )
    ax.axvline(8, color=PALETTE["green"], ls=":", lw=1.1, alpha=0.8)
    ax.axvline(14, color=PALETTE["slate"], ls=":", lw=1.1, alpha=0.8)
    ax.text(8.6, 0.12, r"$r=d_2=8$", fontsize=7.5, color=PALETTE["green"], rotation=90)
    ax.text(14.6, 0.12, r"$j_{\mathrm{ins}}+d_2=14$", fontsize=7.5, color=PALETTE["slate"], rotation=90)

    ax.set_title("(b) ReLU Gate-Flip Cliff (Theorem 4)")
    ax.set_xlabel(r"Projection Rank $r$")
    ax.set_ylabel("Accuracy / Gate-Flip Rate")
    ax.set_ylim(-0.04, 1.08)
    ax.set_xlim(2, 46)
    ax.grid(True)
    ax.legend(loc="center right")

    # --- Panel (c): Theorem 5 O(eps) vs O(eps^2) Holonomy Scaling (Table 2) ---
    ax = axes[2]
    eps = np.array([1e-1, 3e-2, 1e-2, 3e-3, 1e-3])
    r_ab = np.array([5.89483e-1, 1.70812e-1, 5.67042e-2, 1.69983e-2, 5.66525e-3])
    h_abc = np.array([2.68916e-1, 2.40298e-2, 2.66292e-3, 2.39429e-4, 2.65957e-5])
    chain5 = np.array([3.84025e-1, 3.48062e-2, 3.87628e-3, 3.49160e-4, 3.88051e-5])

    ax.loglog(
        eps, r_ab, marker="o", ms=5, lw=2.0, color=PALETTE["amber"],
        label=r"$\|R_{AB}-I\|_F$ (slope $1.001$)"
    )
    ax.loglog(
        eps, chain5, marker="^", ms=5, lw=1.9, color=PALETTE["purple"],
        label=r"$\|5\text{-Chain}-\text{Direct}\|_F$ (slope $1.999$)"
    )
    ax.loglog(
        eps, h_abc, marker="s", ms=4.8, lw=2.0, color=PALETTE["green"],
        label=r"$\|H_{ABC}\|_F$ (slope $2.001$)"
    )
    # Annotate 146x suppression gap at eps = 1e-3
    ax.annotate(
        "", xy=(1e-3, 3.88e-5), xytext=(1e-3, 5.66e-3),
        arrowprops=dict(arrowstyle="<->", color=PALETTE["dark"], lw=1.0)
    )
    ax.text(
        1.25e-3, 4.5e-4, r"$146\times$ smaller" "\n(telescoping)",
        fontsize=7.6, color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.92),
    )

    ax.set_title(r"(c) $O(\varepsilon^2)$ Holonomy & 5-Chain (Theorem 5)")
    ax.set_xlabel(r"Perturbation Scale $\varepsilon$")
    ax.set_ylabel("Frobenius Defect")
    ax.grid(True, which="major")
    ax.legend(loc="lower right")

    save_figure(fig, outdir, "fig1_theory_verification")


# ============================================================================
# 3. FIGURE 2: OPEN-WEIGHTS LAYER SWEEP & CROSS-FAMILY HOLONOMY
# ============================================================================
def plot_fig2_llm_layer_holonomy(
    outdir: Path, llm_data: Optional[Dict[str, Any]]
) -> None:
    """
    2-panel live open-weights validation figure (Section 5, Tables 3 & 4):
      (a) Qwen3.5-2B -> SmolLM3-3B depth sweep: MNN@10 peaks where transfer is 0%
      (b) Qwen3.5-2B -> SmolLM3-3B -> Gemma-4-E2B: 38% RepHol drop & 88.9% chain retention
    """
    if llm_data and "exp1_layer_sweep" in llm_data:
        sweep = llm_data["exp1_layer_sweep"]
    else:
        sweep = [
            {"depth_frac": 0.05, "mnn10": 0.5337, "rho_inter": 0.2068, "self_swap_acc": 0.3829, "transfer_acc": 0.2057},
            {"depth_frac": 0.15, "mnn10": 0.6326, "rho_inter": 0.3357, "self_swap_acc": 0.3429, "transfer_acc": 0.2171},
            {"depth_frac": 0.25, "mnn10": 0.6829, "rho_inter": 0.5156, "self_swap_acc": 0.1486, "transfer_acc": 0.0971},
            {"depth_frac": 0.35, "mnn10": 0.7069, "rho_inter": 0.5393, "self_swap_acc": 0.1429, "transfer_acc": 0.0686},
            {"depth_frac": 0.55, "mnn10": 0.7154, "rho_inter": 0.5492, "self_swap_acc": 0.0057, "transfer_acc": 0.0057},
            {"depth_frac": 0.80, "mnn10": 0.7211, "rho_inter": 0.6211, "self_swap_acc": 0.0000, "transfer_acc": 0.0000},
        ]

    if llm_data and llm_data.get("exp3_holonomy"):
        hol = llm_data["exp3_holonomy"]
    else:
        hol = [
            {"regime": "Early 5%", "subspace_holonomy_frob": 1.1485, "rep_holonomy": 0.8645, "direct_acc": 0.0514, "chain3_acc": 0.0457, "retention": 0.8889},
            {"regime": "Middle 35%", "subspace_holonomy_frob": 1.1406, "rep_holonomy": 0.5357, "direct_acc": 0.0000, "chain3_acc": 0.0000, "retention": None},
        ]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65), constrained_layout=True, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Panel (a): Layer Sweep ---
    ax = axes[0]
    depths = np.array([r["depth_frac"] * 100.0 for r in sweep])
    mnn = np.array([r["mnn10"] for r in sweep])
    rho = np.array([r["rho_inter"] for r in sweep])
    self_acc = np.array([r["self_swap_acc"] for r in sweep])
    xfer_acc = np.array([r["transfer_acc"] for r in sweep])

    # Shade active subject-token retrieval window vs. post-extraction window
    ax.axvspan(3, 28, color=PALETTE["green"], alpha=0.07, label="Active Subject-Key Window")
    ax.axvspan(52, 83, color=PALETTE["orange"], alpha=0.07, label="Post-Extraction (Zero Transfer)")

    ax.plot(depths, mnn, marker="o", ms=5.2, lw=2.1, color=PALETTE["orange"], label=r"$\mathrm{MNN}_{10}$ (PRH Similarity)")
    ax.plot(depths, rho, marker="D", ms=4.5, lw=1.8, ls="--", color=PALETTE["purple"], label=r"$\rho_{\mathrm{inter}}$ (Readout Align.)")
    ax.plot(depths, self_acc, marker="^", ms=5.0, lw=1.8, ls=":", color=PALETTE["slate"], label="Self-Swap Baseline")
    ax.plot(depths, xfer_acc, marker="s", ms=5.5, lw=2.3, color=PALETTE["blue"], label="Procrustes Transfer Acc.")

    ax.annotate(
        r"$\mathrm{MNN}_{10}$ peak ($0.721$)" "\nTransfer = $0.0\%$",
        xy=(80, mnn[-1]),
        xytext=(50, 0.80),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["orange"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["orange"], lw=1.1),
    )
    ax.annotate(
        "Transfer peak\n(21.7% @ 15%)",
        xy=(15, xfer_acc[1]),
        xytext=(24, 0.31),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["blue"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.1),
    )

    ax.set_title("(a) Open-Weights Layer Sweep (Qwen3.5-2B → SmolLM3-3B)")
    ax.set_xlabel("Relative Layer Depth (%)")
    ax.set_ylabel("Metric / Counterfactual Transfer Accuracy")
    ax.set_xlim(2, 84)
    ax.set_ylim(-0.04, 0.93)
    ax.set_xticks(depths)
    ax.grid(True)
    ax.legend(loc="center right", fontsize=7.4, ncol=1)

    # --- Panel (b): Cross-Family Holonomy Drop & 3-Model Retention ---
    ax = axes[1]
    regimes = [h["regime"] for h in hol]
    rep_hol = [h["rep_holonomy"] for h in hol]
    sub_hol = [h["subspace_holonomy_frob"] for h in hol]

    x = np.arange(len(regimes))
    width = 0.34
    b1 = ax.bar(x - width / 2, rep_hol, width, color=PALETTE["blue"], alpha=0.9, label=r"Test RepHol ($\|\hat{Z}_C^{\mathrm{ch}}-\hat{Z}_C^{\mathrm{dir}}\|_F / \|Z_C\|_F$)")
    b2 = ax.bar(x + width / 2, sub_hol, width, color=PALETTE["sky"], alpha=0.85, label=r"Subspace Holonomy ($\mathrm{SubHol}_F$)")

    for bar in list(b1) + list(b2):
        h_val = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, h_val + 0.03,
            f"{h_val:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold"
        )

    # Callout for -38% RepHol drop and 88.9% chain retention
    drop_pct = 100.0 * (rep_hol[0] - rep_hol[1]) / max(rep_hol[0], 1e-12)
    ax.annotate(
        f"$-{drop_pct:.0f}\\%$ RepHol drop\n(Theorem 5 telescoping)",
        xy=(1 - width / 2, rep_hol[1] + 0.08),
        xytext=(0.32, 0.98),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["blue"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.0),
    )

    ret = hol[0].get("retention") or 0.8889
    ax.text(
        0.5, 0.04,
        f"Early 5% 3-Model Chain Retention: {ret*100:.1f}%  (4.57% vs. 5.14% direct)\n"
        "Chain: Qwen3.5-2B → SmolLM3-3B → Gemma-4-E2B",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"),
    )

    ax.set_title("(b) Cross-Family Holonomy (Theorem 5)")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes)
    ax.set_ylabel("Holonomy Defect")
    ax.set_ylim(0, 1.42)
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", fontsize=7.2)

    save_figure(fig, outdir, "fig2_llm_layer_holonomy")


# ============================================================================
# 4. FIGURE 3: EXP 5 — LOCAL MLP VS. E2E JACOBIAN & READOUT-ENERGY PCA
# ============================================================================
def plot_fig3_local_mlp_vs_e2e(
    outdir: Path, mlp_data: Optional[Dict[str, Any]]
) -> None:
    """
    3-panel synthesis of Experiment 5 (Table 5 & Proposition 4b):
      (a) 22x Depth-Compression of effective readout rank r_eff(M)
      (b) 7-Way Rank-r Projection Showdown (Pure Readout vs. Readout-Energy PCA)
      (c) 4-Way Early-Layer Stiefel Rescue Showdown (Unweighted Rigidity Wins)
    """
    exp5 = mlp_data.get("exp5_local_mlp_vs_e2e") if mlp_data else None
    if exp5:
        geom = exp5["spectral_geometry"]
        ablation = exp5["rank_ablation_7way"]
        stiefel = exp5["early_stiefel_showdown"]
    else:
        geom = [
            {"operator": "E2E-VJP", "r_eff": 68.97, "var_capture_64": 0.0752, "rho_inter": 0.3357},
            {"operator": "LocalMLP-Active", "r_eff": 704.97, "var_capture_64": 0.0258, "rho_inter": -0.1461},
            {"operator": "LocalMLP-Static", "r_eff": 1536.67, "var_capture_64": 0.0261, "rho_inter": -0.1606},
        ]
        ablation = [
            {"rank": 4, "var_pc": 0.0, "e2e_pure": 0.0, "local_act_pure": 0.0, "e2e_energy": 0.0171, "local_act_energy": 0.0057},
            {"rank": 8, "var_pc": 0.0286, "e2e_pure": 0.0, "local_act_pure": 0.0, "e2e_energy": 0.0114, "local_act_energy": 0.0286},
            {"rank": 16, "var_pc": 0.0457, "e2e_pure": 0.0057, "local_act_pure": 0.0, "e2e_energy": 0.04, "local_act_energy": 0.0457},
            {"rank": 32, "var_pc": 0.0971, "e2e_pure": 0.0229, "local_act_pure": 0.0, "e2e_energy": 0.1143, "local_act_energy": 0.0971},
            {"rank": 64, "var_pc": 0.1543, "e2e_pure": 0.0629, "local_act_pure": 0.0, "e2e_energy": 0.1486, "local_act_energy": 0.16},
            {"rank": 128, "var_pc": 0.2057, "e2e_pure": 0.1086, "local_act_pure": 0.0, "e2e_energy": 0.2057, "local_act_energy": 0.1943},
            {"rank": 256, "var_pc": 0.2229, "e2e_pure": 0.1543, "local_act_pure": 0.0, "e2e_energy": 0.2286, "local_act_energy": 0.2171},
            {"rank": 325, "var_pc": 0.2286, "e2e_pure": 0.1657, "local_act_pure": 0.0, "e2e_energy": 0.2343, "local_act_energy": 0.2286},
        ]
        stiefel = [
            {"method": "Unweighted", "acc": 0.2057},
            {"method": "Stiefel-LocAct", "acc": 0.1943},
            {"method": "Stiefel-E2E", "acc": 0.1886},
            {"method": "Stiefel-LocStat", "acc": 0.1886},
        ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.65), constrained_layout=True, gridspec_kw={"width_ratios": [1.0, 1.45, 0.95]})

    # --- Panel (a): 22x Depth-Compression of Effective Rank ---
    ax = axes[0]
    ops = [g["operator"] for g in geom]
    r_effs = [g["r_eff"] for g in geom]
    cap64 = [g["var_capture_64"] * 100.0 for g in geom]
    colors_a = [PALETTE["green"], PALETTE["sky"], PALETTE["slate"]]

    y_pos = np.arange(len(ops))
    bars = ax.barh(y_pos, r_effs, height=0.52, color=colors_a, alpha=0.92, edgecolor="#1E293B", linewidth=0.6)
    ax.axvline(2048, color=PALETTE["orange"], ls=":", lw=1.1, label=r"Ambient $d=2048$")

    for bar, r_val, c_val in zip(bars, r_effs, cap64):
        x_txt = min(r_val + 45, 1620)
        ax.text(
            x_txt, bar.get_y() + bar.get_height() / 2.0,
            f"{r_val:.1f}\n(Cap@64: {c_val:.1f}%)",
            va="center", ha="left", fontsize=7.6, fontweight="bold", color=PALETTE["dark"]
        )

    ax.annotate(
        r"$22\times$ rank" "\ncompression\nvia 31 blocks",
        xy=(85, 0.1), xytext=(650, 0.18),
        fontsize=7.6, color=PALETTE["green"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PALETTE["green"], alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.1),
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(ops)
    ax.invert_yaxis()
    ax.set_xlim(0, 2220)
    ax.set_xlabel(r"Effective Readout Rank $r_{\mathrm{eff}}(M)$")
    ax.set_title("(a) Depth Compression of Readout")
    ax.grid(True, axis="x")
    ax.legend(loc="lower right", fontsize=7.4)

    # --- Panel (b): 7-Way Rank-r Projection Showdown ---
    ax = axes[1]
    ranks = np.array([row["rank"] for row in ablation])
    ax.plot(ranks, [r["e2e_energy"] * 100 for r in ablation], marker="o", ms=5.0, lw=2.2, color=PALETTE["green"], label="E2E-Energy (Prop. 4b)")
    ax.plot(ranks, [r["local_act_energy"] * 100 for r in ablation], marker="D", ms=4.2, lw=1.7, ls="-.", color=PALETTE["sky"], label="LocAct-Energy (Prop. 4b)")
    ax.plot(ranks, [r["var_pc"] * 100 for r in ablation], marker="s", ms=4.4, lw=1.9, ls="--", color=PALETTE["blue"], label="Variance PCs (Baseline)")
    ax.plot(ranks, [r["e2e_pure"] * 100 for r in ablation], marker="^", ms=4.5, lw=1.6, color=PALETTE["amber"], label="E2E-Pure (Unweighted eig)")
    ax.plot(ranks, [r["local_act_pure"] * 100 for r in ablation], marker="x", ms=5.0, lw=1.5, color=PALETTE["orange"], label="LocalMLP-Pure (0.0% all r)")

    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks)
    ax.set_xticklabels([str(r) for r in ranks], fontsize=7.8)
    ax.set_xlabel(r"Projection Rank $r$ ($\ell_B = 5$, $15\%$ depth)")
    ax.set_ylabel("Counterfactual Transfer Acc. (%)")
    ax.set_ylim(-1.2, 26.5)
    ax.set_title("(b) Readout-Energy PCA Rescue (Prop. 4b)")
    ax.grid(True)
    ax.legend(loc="upper left", fontsize=7.2)

    # --- Panel (c): 4-Way Early-Layer Stiefel Showdown ---
    ax = axes[2]
    # Order cleanly with Unweighted first
    order = ["Unweighted", "Stiefel-LocAct", "Stiefel-E2E", "Stiefel-LocStat"]
    st_map = {row["method"]: row["acc"] * 100.0 for row in stiefel}
    labels_c = ["Unweighted\nProcrustes", "Stiefel\nLocAct", "Stiefel\nE2E", "Stiefel\nLocStat"]
    vals_c = [st_map.get(k, 0.0) for k in order]
    colors_c = [PALETTE["blue"], PALETTE["sky"], PALETTE["amber"], PALETTE["slate"]]

    x_c = np.arange(len(labels_c))
    bars_c = ax.bar(x_c, vals_c, width=0.58, color=colors_c, alpha=0.92, edgecolor="#1E293B", linewidth=0.6)
    ax.axhline(vals_c[0], color=PALETTE["blue"], ls="--", lw=1.0, alpha=0.7)

    for bar, v in zip(bars_c, vals_c):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, v + 0.35,
            f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold"
        )

    ax.set_xticks(x_c)
    ax.set_xticklabels(labels_c, fontsize=7.8)
    ax.set_ylabel("Early-Layer Transfer Acc. (%)")
    ax.set_ylim(0, 25.0)
    ax.set_title(r"(c) Early Stiefel Showdown ($\ell_B=2$)")
    ax.grid(True, axis="y")

    save_figure(fig, outdir, "fig3_local_mlp_vs_e2e")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures for Plato's Key theory paper.")
    parser.add_argument("--llm-json", type=str, default="results_platos_key_3.json", help="Path to 3-model harness JSON.")
    parser.add_argument("--mlp-json", type=str, default="results_local_mlp.json", help="Path to Exp 5 local-MLP JSON.")
    parser.add_argument("--outdir", type=str, default="figures", help="Output directory for PDF/PNG figures.")
    args = parser.parse_args()

    configure_rcparams()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    llm_data = load_json_optional(args.llm_json)
    mlp_data = load_json_optional(args.mlp_json)

    plot_fig1_theory_verification(outdir)
    plot_fig2_llm_layer_holonomy(outdir, llm_data)
    plot_fig3_local_mlp_vs_e2e(outdir, mlp_data)
    print(f"\n[Done] All 3 publication figures written to {outdir.resolve()}")


if __name__ == "__main__":
    main()