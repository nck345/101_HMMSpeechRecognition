"""Visualization helpers for BT4 HMM baseline, tuning ablation, and error analysis."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_confusion_matrix_52(
    y_true: list[str],
    y_pred: list[str],
    class_codes: list[str],
    output_path: str | Path,
) -> np.ndarray:
    """Plot 52x52 confusion matrix heatmap with counts and overall Top-1 accuracy."""
    cm = confusion_matrix(y_true, y_pred, labels=class_codes)
    acc_pct = 100.0 * float(np.trace(cm)) / max(1, int(cm.sum()))

    annot_labels = np.where(cm > 0, cm.astype(str), "")

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(18, 16), dpi=300)
    sns.heatmap(
        cm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        xticklabels=class_codes,
        yticklabels=class_codes,
        linewidths=0.35,
        linecolor="#e5e7eb",
        cbar_kws={"label": "Số mẫu dự đoán", "shrink": 0.8},
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title(
        f"Ma trận nhầm lẫn 52 lớp (Baseline Left-Right HMM, nStates=5, nMix=1) — "
        f"Top-1 Accuracy = {acc_pct:.2f}% ({int(np.trace(cm))}/{int(cm.sum())})",
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("Nhãn dự đoán", fontsize=12, fontweight="bold")
    ax.set_ylabel("Nhãn thực tế", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", labelsize=8, rotation=90)
    ax.tick_params(axis="y", labelsize=8, rotation=0)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return cm


def plot_top_confusions(
    y_true: list[str],
    y_pred: list[str],
    class_codes: list[str],
    vc_labels: dict[str, str],
    output_path: str | Path,
    top_n: int = 15,
) -> list[tuple[str, str, int, float]]:
    """Plot horizontal bar chart of the top_n most frequent confusion pairs."""
    true_counts = Counter(y_true)
    err_counts = Counter((yt, yp) for yt, yp in zip(y_true, y_pred) if yt != yp)
    ranked = sorted(err_counts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:top_n]

    records: list[tuple[str, str, int, float]] = []
    for (t_code, p_code), cnt in ranked:
        pct = 100.0 * cnt / max(1, true_counts[t_code])
        records.append((t_code, p_code, cnt, pct))

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=300)

    if records:
        y_labels = [
            f"{t} ({vc_labels.get(t, t)})  →  {p} ({vc_labels.get(p, p)})"
            for t, p, _, _ in records
        ]
        values = [cnt for _, _, cnt, _ in records]
        pcts = [pct for _, _, _, pct in records]

        y_pos = np.arange(len(records))
        bars = ax.barh(y_pos, values, color="#d9534f", alpha=0.88, edgecolor="#a94442")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(y_labels, fontsize=9.5)
        ax.invert_yaxis()
        max_val = max(values)
        ax.set_xlim(0, max_val * 1.24)
        for bar, cnt, pct in zip(bars, values, pcts):
            ax.text(
                bar.get_width() + max_val * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{cnt} ({pct:.1f}%)",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
                color="#333333",
            )
    else:
        ax.text(0.5, 0.5, "Không có cặp nhầm lẫn nào", ha="center", va="center", transform=ax.transAxes)

    ax.set_title(
        f"Top {len(records)} cặp từ lệnh bị nhầm lẫn nhiều nhất (Baseline HMM)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Số lần nhầm lẫn trên tập Test", fontsize=10.5)
    ax.grid(axis="x", linestyle=":", alpha=0.5)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return records


def plot_viterbi_segmentation(
    signal: np.ndarray,
    sr: int,
    trim_bounds: tuple[int, int],
    state_seq: np.ndarray,
    frame_shift_ms: float,
    word_code: str,
    word_label: str,
    output_path: str | Path,
) -> None:
    """Plot trimmed waveform shaded by Viterbi states (top) and state path (bottom)."""
    start_s, end_s = trim_bounds
    trimmed = signal[start_s:end_s]
    dur_s = len(trimmed) / sr
    t_wave = np.arange(len(trimmed), dtype=np.float64) / sr
    shift_s = frame_shift_ms / 1000.0
    t_frames = np.arange(len(state_seq), dtype=np.float64) * shift_s

    n_states = int(np.max(state_seq)) + 1 if len(state_seq) > 0 else 5
    palette = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#b07aa1", "#76b7b2", "#edc948"]

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), dpi=300, sharex=True)

    ax1.plot(t_wave, trimmed, color="#1f2937", linewidth=0.75, zorder=3)

    seen_states: set[int] = set()
    if len(state_seq) > 0:
        run_start = 0
        for idx in range(1, len(state_seq) + 1):
            if idx == len(state_seq) or state_seq[idx] != state_seq[run_start]:
                st = int(state_seq[run_start])
                t0 = run_start * shift_s
                t1 = dur_s if idx == len(state_seq) else idx * shift_s
                label = f"State {st}" if st not in seen_states else None
                seen_states.add(st)
                ax1.axvspan(t0, t1, color=palette[st % len(palette)], alpha=0.28, label=label, zorder=1)
                run_start = idx

    ax1.set_title(
        f"Phân đoạn trạng thái Viterbi — {word_code} ('{word_label}') | "
        f"Thời lượng sau cắt STE: {dur_s:.3f}s ({len(state_seq)} khung)",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_ylabel("Biên độ chuẩn hóa", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", ncol=min(5, max(1, n_states)), fontsize=8.5)

    t_step = np.append(t_frames, dur_s)
    s_step = np.append(state_seq, state_seq[-1]) if len(state_seq) > 0 else state_seq
    ax2.step(t_step, s_step, where="post", color="#1d4ed8", linewidth=2.2)
    ax2.set_yticks(range(max(5, n_states)))
    ax2.set_ylim(-0.4, max(4, n_states - 1) + 0.4)
    ax2.set_xlim(0.0, dur_s)
    ax2.set_xlabel("Thời gian sau cắt khoảng lặng (giây)", fontsize=10.5)
    ax2.set_ylabel("Trạng thái HMM", fontsize=10)
    ax2.set_title("Đường đi trạng thái Viterbi tối ưu (Left-Right Bakis)", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_chart(
    milestones: list[dict[str, float | str | None]],
    output_path: str | Path,
) -> None:
    """Plot grouped bar chart of 4-Fold CV Top-1 Acc and Baseline/Tuned Test Acc."""
    labels = [str(m["label"]) for m in milestones]
    cv_vals = [float(m["cv_acc"]) for m in milestones]
    test_vals = [m.get("test_acc") for m in milestones]

    x = np.arange(len(labels), dtype=np.float64)
    width = 0.36

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(12.5, 6.5), dpi=300)

    bars_cv = ax.bar(
        x - width / 2,
        cv_vals,
        width=width,
        color="#2563eb",
        alpha=0.9,
        edgecolor="#1e40af",
        label="Mean 4-Fold CV Accuracy (%)",
    )

    test_x: list[float] = []
    test_y: list[float] = []
    for xi, tv in zip(x, test_vals):
        if tv is not None:
            test_x.append(float(xi + width / 2))
            test_y.append(float(tv))

    bars_test = ax.bar(
        test_x,
        test_y,
        width=width,
        color="#16a34a",
        alpha=0.9,
        edgecolor="#166534",
        label="Test Top-1 Accuracy (%)",
    )

    for bar in bars_cv:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.8,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1e3a8a",
        )
    for bar in bars_test:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.8,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#14532d",
        )

    all_vals = cv_vals + test_y
    ymin = max(0.0, min(all_vals) - 12.0)
    ymax = min(105.0, max(all_vals) + 8.0)
    ax.set_ylim(ymin, ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Độ chính xác Top-1 (%)", fontsize=11, fontweight="bold")
    ax.set_title(
        "Lộ trình cải tiến mô hình HMM qua 4-Fold GroupKFold CV & Đánh giá Test",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(loc="upper left", fontsize=10)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_baseline_vs_tuned_errors(
    y_true: list[str],
    y_pred_base: list[str],
    y_pred_tuned: list[str],
    vc_labels: dict[str, str],
    output_path: str | Path,
    top_n: int = 12,
) -> None:
    """Plot side-by-side Top-N confusion pairs for Baseline (left) vs Tuned (right)."""
    def _top_errs(preds: list[str]) -> list[tuple[str, str, int]]:
        cnts = Counter((yt, yp) for yt, yp in zip(y_true, preds) if yt != yp)
        ranked = sorted(cnts.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))[:top_n]
        return [(t, p, c) for (t, p), c in ranked]

    base_errs = _top_errs(y_pred_base)
    tuned_errs = _top_errs(y_pred_tuned)
    max_x = max([c for _, _, c in base_errs] + [c for _, _, c in tuned_errs] + [1])

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=300)

    for ax, recs, title, color, edge in [
        (
            ax1,
            base_errs,
            f"Baseline HMM — Top {top_n} cặp nhầm lẫn (Tổng lỗi: {sum(t != p for t, p in zip(y_true, y_pred_base))})",
            "#dc2626",
            "#991b1b",
        ),
        (
            ax2,
            tuned_errs,
            f"Tuned HMM — Top {top_n} cặp nhầm lẫn (Tổng lỗi: {sum(t != p for t, p in zip(y_true, y_pred_tuned))})",
            "#2563eb",
            "#1e40af",
        ),
    ]:
        if recs:
            lbls = [
                f"{t} ({vc_labels.get(t, t)}) → {p} ({vc_labels.get(p, p)})"
                for t, p, _ in recs
            ]
            vals = [c for _, _, c in recs]
            y_pos = np.arange(len(recs))
            bars = ax.barh(y_pos, vals, color=color, alpha=0.86, edgecolor=edge)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(lbls, fontsize=9)
            ax.invert_yaxis()
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_width() + max_x * 0.03,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{val}",
                    va="center",
                    ha="left",
                    fontsize=9,
                    fontweight="bold",
                )
        else:
            ax.text(0.5, 0.5, "Không có lỗi!", ha="center", va="center", transform=ax.transAxes, fontsize=12)
        ax.set_xlim(0, max_x * 1.25)
        ax.set_xlabel("Số lần nhầm trên tập Test", fontsize=10)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    fig.suptitle(
        "So sánh lỗi nhầm lẫn trên tập Test: Baseline vs. Tuned HMM",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
