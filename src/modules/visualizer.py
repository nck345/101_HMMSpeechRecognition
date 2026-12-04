import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
import seaborn as sns


def _save_and_show(save_path=None):
    """Lưu hình nếu có save_path và hiển thị đồ thị."""
    if save_path is not None:
        parent = os.path.dirname(save_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_vowel_templates(templates, sr=16000, n_fft=512, save_path=None):
    """Vẽ chung 5 vector phổ FFT đặc trưng trung bình của 5 nguyên âm."""
    colors = {
        "a": "#e74c3c",
        "e": "#3498db",
        "i": "#2ecc71",
        "o": "#f39c12",
        "u": "#9b59b6",
    }
    first_vec = next(iter(templates.values()))
    freqs = np.linspace(0, sr / 2, len(first_vec))

    plt.figure(figsize=(12, 6))
    for vowel in ["a", "e", "i", "o", "u"]:
        if vowel in templates:
            plt.plot(
                freqs,
                templates[vowel],
                color=colors.get(vowel),
                linewidth=2.0,
                label=f"/{vowel}/",
            )

    plt.xlim(0, 4000)
    plt.xlabel("Tần số (Hz)")
    plt.ylabel("Biên độ phổ chuẩn hóa L2")
    plt.title(
        f"Phổ FFT đặc trưng trung bình của 5 nguyên âm (N_FFT = {n_fft}, Hann + L2 Norm)"
    )
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right", fontsize=11)
    plt.tight_layout()
    _save_and_show(save_path)


def plot_accuracy_comparison(
    baseline_acc, tuned_acc, n_fft_list=None, save_path=None
):
    """Vẽ biểu đồ cột đôi so sánh độ chính xác Baseline (Step 3) và Tuned (Step 3.5)."""
    if n_fft_list is None:
        n_fft_list = [512, 1024, 2048]

    x = np.arange(len(n_fft_list))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars_base = ax.bar(
        x - width / 2,
        baseline_acc,
        width,
        label="Baseline (Step 3)",
        color="#95a5a6",
    )
    bars_tuned = ax.bar(
        x + width / 2,
        tuned_acc,
        width,
        label="Tuned (Step 3.5: Hann + L2)",
        color="#2980b9",
    )

    for bars in (bars_base, bars_tuned):
        for bar in bars:
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.0,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=10,
            )

    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels([f"N_FFT = {n}" for n in n_fft_list])
    ax.set_ylabel("Độ chính xác (%)")
    ax.set_title("So sánh độ chính xác nhận dạng: Baseline vs. Tuned theo N_FFT")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    _save_and_show(save_path)


def plot_confusion_matrix(
    cm,
    labels=None,
    title="Ma trận nhầm lẫn (N_FFT = 512)",
    save_path=None,
):
    """Vẽ ma trận nhầm lẫn và tự động highlight nguyên âm đúng nhiều nhất / sai nhiều nhất."""
    if labels is None:
        labels = ["a", "e", "i", "o", "u"]

    cm = np.asarray(cm)
    tick_labels = [f"/{l}/" for l in labels]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        cbar=True,
        linewidths=0.5,
        linecolor="lightgray",
        ax=ax,
    )

    diag = np.diag(cm)
    row_sums = cm.sum(axis=1)
    max_val = int(diag.max())
    min_val = int(diag.min())
    best_indices = np.where(diag == max_val)[0]
    worst_indices = np.where(diag == min_val)[0]

    for idx in best_indices:
        ax.add_patch(
            Rectangle(
                (idx + 0.02, idx + 0.02),
                0.96,
                0.96,
                fill=False,
                edgecolor="#27ae60",
                linewidth=3.0,
                clip_on=False,
            )
        )

    for idx in worst_indices:
        ax.add_patch(
            Rectangle(
                (0.02, idx + 0.02),
                len(labels) - 0.04,
                0.96,
                fill=False,
                edgecolor="#e74c3c",
                linewidth=3.0,
                clip_on=False,
            )
        )

    best_labels_str = ", ".join(f"/{labels[i]}/" for i in best_indices)
    worst_labels_str = ", ".join(f"/{labels[i]}/" for i in worst_indices)
    best_total = int(row_sums[best_indices[0]])
    worst_total = int(row_sums[worst_indices[0]])

    legend_handles = [
        Patch(
            facecolor="none",
            edgecolor="#27ae60",
            linewidth=2.5,
            label=f"Viền xanh lá — Đúng nhiều nhất: {best_labels_str} ({max_val}/{best_total})",
        ),
        Patch(
            facecolor="none",
            edgecolor="#e74c3c",
            linewidth=2.5,
            label=f"Viền đỏ — Sai nhiều nhất: {worst_labels_str} ({min_val}/{worst_total})",
        ),
    ]

    ax.set_xlabel("Nhãn dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thực tế (Actual)")
    ax.set_title(title)
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        frameon=True,
        fontsize=9.5,
    )
    plt.tight_layout()
    _save_and_show(save_path)


def plot_baseline_vs_tuned_cm(
    cm_base,
    cm_tuned,
    base_acc,
    tuned_acc,
    labels=None,
    n_fft=512,
    save_path=None,
):
    """Vẽ 2 ma trận nhầm lẫn cạnh nhau để đối chiếu Baseline (Step 3) và Tuned (Step 3.5)."""
    if labels is None:
        labels = ["a", "e", "i", "o", "u"]

    cm_base = np.asarray(cm_base)
    cm_tuned = np.asarray(cm_tuned)
    vmax = int(max(np.max(cm_base), np.max(cm_tuned)))
    vmin = 0
    tick_labels = [f"/{l}/" for l in labels]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.heatmap(
        cm_base,
        annot=True,
        fmt="d",
        cmap="Blues",
        vmin=vmin,
        vmax=vmax,
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        linewidths=0.5,
        linecolor="lightgray",
        ax=axes[0],
    )
    axes[0].set_title(
        f"Baseline (Step 3) - N_FFT = {n_fft}\nAccuracy = {base_acc:.2f}%"
    )
    axes[0].set_xlabel("Nhãn dự đoán (Predicted)")
    axes[0].set_ylabel("Nhãn thực tế (Actual)")

    sns.heatmap(
        cm_tuned,
        annot=True,
        fmt="d",
        cmap="Blues",
        vmin=vmin,
        vmax=vmax,
        xticklabels=tick_labels,
        yticklabels=tick_labels,
        linewidths=0.5,
        linecolor="lightgray",
        ax=axes[1],
    )
    axes[1].set_title(
        f"Tuned (Step 3.5) - N_FFT = {n_fft}\nAccuracy = {tuned_acc:.2f}%"
    )
    axes[1].set_xlabel("Nhãn dự đoán (Predicted)")
    axes[1].set_ylabel("")

    plt.suptitle(
        f"So sánh Ma trận nhầm lẫn: Baseline vs. Tuned (N_FFT = {n_fft})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    _save_and_show(save_path)


def plot_error_analysis(
    test_vec,
    true_template,
    pred_template,
    true_label,
    pred_label,
    sample_name,
    dist_true,
    dist_pred,
    sr=16000,
    n_fft=512,
    save_path=None,
):
    """Vẽ phổ FFT của một ca nhận dạng nhầm cùng 2 mẫu chuẩn để phân tích lỗi."""
    freqs = np.linspace(0, sr / 2, len(test_vec))

    plt.figure(figsize=(12, 5.5))
    plt.plot(
        freqs,
        test_vec,
        color="#e74c3c",
        linestyle="-",
        linewidth=2.2,
        label=f"File test: {sample_name} (Nhãn thật /{true_label}/)",
    )
    plt.plot(
        freqs,
        true_template,
        color="#2980b9",
        linestyle="--",
        linewidth=2.0,
        label=f"Mẫu chuẩn /{true_label}/ (Nhãn đúng)",
    )
    plt.plot(
        freqs,
        pred_template,
        color="#27ae60",
        linestyle="-.",
        linewidth=2.0,
        label=f"Mẫu chuẩn /{pred_label}/ (Nhãn đoán nhầm)",
    )

    plt.xlim(0, 4000)
    plt.xlabel("Tần số (Hz)")
    plt.ylabel("Biên độ phổ chuẩn hóa L2")
    plt.title(
        f"Phân tích lỗi nhận dạng: {sample_name} (/{true_label}/ bị nhầm sang /{pred_label}/, N_FFT = {n_fft})"
    )
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right", fontsize=10)

    info_text = (
        f"Khoảng cách Euclidean:\n"
        f"• d(test, /{true_label}/) = {dist_true:.4f}\n"
        f"• d(test, /{pred_label}/) = {dist_pred:.4f}\n"
        f"→ Chọn /{pred_label}/ do d(/{pred_label}/) < d(/{true_label}/)"
    )
    plt.gca().text(
        0.985,
        0.74,
        info_text,
        transform=plt.gca().transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#fff9e6", edgecolor="#f39c12", alpha=0.95),
    )

    plt.tight_layout()
    _save_and_show(save_path)

