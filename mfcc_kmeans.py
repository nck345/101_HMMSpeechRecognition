# -*- coding: utf-8 -*-
"""
mfcc_kmeans.py
--------------
Bài tập 2 v2: MFCC + K-Means dùng cách phân đoạn STE fixed-threshold của BT1 GitHub.

Cài đặt bám sát yêu cầu đề thi CK K23KTMT:
- Tập huấn luyện: 28 người x 5 nguyên âm = 140 files (NguyenAmHuanLuyen-16k).
- Tập kiểm thử   : 14 người x 5 nguyên âm = 70 files (NguyenAmKiemThu-16k).
- Bước 1: Phân đoạn Speech/Silence bằng STE và cắt vùng 1/3 nằm giữa (ổn định).
- Bước 2: Trích xuất N_MFCC = 13 bằng librosa.feature.mfcc.
- Bước 3: Với mỗi nguyên âm, fit K-means K=1..5 trên cùng pool frame MFCC ổn định
          của tập train -> lần lượt 5*K centroid.
- Bước 4: Trung bình MFCC các khung của mỗi file test, so vector với 5*K prototype
          bằng khoảng cách Euclidean; lưu dự đoán và confusion matrix riêng cho từng K.
"""

import argparse
import csv
import os
import warnings
from typing import Dict, List, Tuple

import librosa
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from segmentation import load_wav_mono, segment_vowel_region

warnings.filterwarnings("ignore")

# Cấu hình font hiển thị tiếng Việt
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

VOWELS = ["a", "e", "i", "o", "u"]
VOWEL_COLORS = {
    "a": "#e41a1c",
    "e": "#377eb8",
    "i": "#4daf4a",
    "o": "#984ea3",
    "u": "#ff7f00",
}

N_MFCC = 13
FRAME_MS = 25.0
HOP_MS = 10.0
N_FFT_MFCC = 512
K_VALUES = [1, 2, 3, 4, 5]


def find_dataset_dir(custom_dir: str = "") -> str:
    """Tìm thư mục Dataset_vowels chứa NguyenAmHuanLuyen-16k và NguyenAmKiemThu-16k."""
    if custom_dir and os.path.isdir(custom_dir):
        return os.path.abspath(custom_dir)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(script_dir, "Dataset_vowels"),
        os.path.join(os.path.dirname(script_dir), "Dataset_vowels"),
        os.path.join(os.getcwd(), "Dataset_vowels"),
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    raise FileNotFoundError("Không tìm thấy thư mục Dataset_vowels.")


def extract_mfcc_frames_and_mean(
    wav_path: str,
    n_mfcc: int = N_MFCC,
    frame_ms: float = FRAME_MS,
    hop_ms: float = HOP_MS,
    rms_normalize: bool = True,
) -> dict:
    """
    Phân đoạn theo BT1 fixed-threshold, lấy frame 1/3 giữa và trích xuất chuỗi MFCC.
    Trả về dict gồm ma trận MFCC các khung (M x 13), vector trung bình (13,) và thông tin phân đoạn.
    """
    sr, signal = load_wav_mono(wav_path)
    seg_info = segment_vowel_region(signal, sr, frame_ms=frame_ms, hop_ms=hop_ms)

    mid_s = seg_info["mid_start_sample"]
    mid_e = seg_info["mid_end_sample"]
    stable_seg = signal[mid_s:mid_e]

    # Chuẩn hóa năng lượng RMS trên đoạn ổn định để loại ảnh hưởng âm lượng lớn/nhỏ
    # giữa các người nói khi tính hệ số năng lượng c0 trong MFCC.
    if rms_normalize:
        rms = float(np.sqrt(np.mean(stable_seg ** 2)))
        if rms > 1e-12:
            stable_seg = stable_seg / rms

    win_len = int(round(sr * frame_ms / 1000.0))
    hop_len = int(round(sr * hop_ms / 1000.0))

    if len(stable_seg) >= win_len:
        mfcc = librosa.feature.mfcc(
            y=stable_seg,
            sr=sr,
            n_mfcc=n_mfcc,
            n_fft=N_FFT_MFCC,
            win_length=win_len,
            hop_length=hop_len,
            center=False,
        )
    else:
        mfcc = librosa.feature.mfcc(
            y=stable_seg,
            sr=sr,
            n_mfcc=n_mfcc,
            n_fft=N_FFT_MFCC,
            win_length=max(64, len(stable_seg)),
            hop_length=hop_len,
            center=True,
        )

    mfcc_frames = mfcc.T  # shape: (M_frames, 13)
    mfcc_mean = np.mean(mfcc_frames, axis=0)  # shape: (13,)

    return {
        "sr": sr,
        "signal": signal,
        "seg_info": seg_info,
        "mfcc_frames": mfcc_frames,
        "mfcc_mean": mfcc_mean,
    }


def load_split_dataset(split_dir: str) -> List[dict]:
    """Đọc toàn bộ file WAV trong thư mục Train hoặc Test kèm nhãn người nói và nguyên âm."""
    records = []
    speakers = sorted([
        d for d in os.listdir(split_dir)
        if os.path.isdir(os.path.join(split_dir, d))
    ])
    for spk in speakers:
        spk_dir = os.path.join(split_dir, spk)
        for vowel in VOWELS:
            wav_path = os.path.join(spk_dir, f"{vowel}.wav")
            if not os.path.isfile(wav_path):
                continue
            feat = extract_mfcc_frames_and_mean(wav_path)
            records.append({
                "speaker": spk,
                "vowel": vowel,
                "wav_path": wav_path,
                "filename": f"{spk}/{vowel}.wav",
                **feat,
            })
    return records


def build_prototypes_for_K(
    train_records: List[dict], k: int
) -> Tuple[np.ndarray, List[str], Dict[str, np.ndarray], List[dict]]:
    """
    Fit K-Means cho từng nguyên âm trên cùng pool frame MFCC train với mọi K.
    K=1 vì vậy cũng là centroid của toàn bộ frame vùng ổn định, không phải
    trung bình không trọng số của các vector trung bình theo file.
    """
    all_protos = []
    proto_labels = []
    by_vowel: Dict[str, np.ndarray] = {}
    training_stats = []

    for vowel in VOWELS:
        v_recs = [r for r in train_records if r["vowel"] == vowel]
        all_frames = np.vstack([r["mfcc_frames"] for r in v_recs])
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
        kmeans.fit(all_frames)
        centers = kmeans.cluster_centers_

        by_vowel[vowel] = centers
        training_stats.append({
            "vowel": vowel,
            "n_frames": int(len(all_frames)),
            "inertia": float(kmeans.inertia_),
            "n_iter": int(kmeans.n_iter_),
        })
        for center in centers:
            all_protos.append(center)
            proto_labels.append(vowel)

    return (
        np.asarray(all_protos, dtype=np.float64),
        proto_labels,
        by_vowel,
        training_stats,
    )


def evaluate_on_test(
    test_records: List[dict],
    prototypes: np.ndarray,
    proto_labels: List[str],
) -> Tuple[float, np.ndarray, List[dict]]:
    """Compare each test file's mean MFCC vector with the 5*K training prototypes."""
    n_classes = len(VOWELS)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    details = []
    correct = 0

    for rec in test_records:
        per_vowel_min = {}
        test_vector = rec["mfcc_mean"]
        for v in VOWELS:
            vowel_centers = prototypes[
                np.asarray([label == v for label in proto_labels], dtype=bool)
            ]
            if vowel_centers.size == 0:
                raise ValueError(f"Codebook khong co tam cum cho nguyen am /{v}/.")

            distances = np.linalg.norm(vowel_centers - test_vector, axis=1)
            per_vowel_min[v] = float(np.min(distances))

        ranked = sorted(per_vowel_min.items(), key=lambda x: x[1])
        pred_vowel, min_dist = ranked[0]
        second_vowel, second_dist = ranked[1]

        true_vowel = rec["vowel"]
        is_correct = (pred_vowel == true_vowel)
        if is_correct:
            correct += 1

        true_idx = VOWELS.index(true_vowel)
        pred_idx = VOWELS.index(pred_vowel)
        cm[true_idx, pred_idx] += 1

        details.append({
            "speaker": rec["speaker"],
            "file": rec["filename"],
            "true_vowel": f"/{true_vowel}/",
            "pred_vowel": f"/{pred_vowel}/",
            "result": "Đúng" if is_correct else "Sai",
            "min_distance": round(min_dist, 4),
            "second_best": f"/{second_vowel}/",
            "second_distance": round(second_dist, 4),
            "margin": round(second_dist - min_dist, 4),
        })

    accuracy = 100.0 * correct / len(test_records) if test_records else 0.0
    return accuracy, cm, details


def get_github_fft_baseline() -> List[dict]:
    """Return the published, untuned BT1 FFT baseline from the GitHub branch."""
    source = (
        "https://github.com/nck345/101_HMMSpeechRecognition/blob/"
        "bt1-fft/results/step3_accuracy_summary.csv"
    )
    return [
        {
            "n_fft": 512,
            "method": "BT1 - GitHub baseline",
            "accuracy": 82.86,
            "correct": 58,
            "total": 70,
            "source": source,
        },
        {
            "n_fft": 1024,
            "method": "BT1 - GitHub baseline",
            "accuracy": 84.29,
            "correct": 59,
            "total": 70,
            "source": source,
        },
        {
            "n_fft": 2048,
            "method": "BT1 - GitHub baseline",
            "accuracy": 84.29,
            "correct": 59,
            "total": 70,
            "source": source,
        },
    ]


def save_csv(rows: List[dict], path: str) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0].keys()), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix_csv(cm: np.ndarray, path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Nhãn đúng \\ Dự đoán"] + [f"/{v}/" for v in VOWELS] + ["Tổng đúng (%)"])
        for i, v in enumerate(VOWELS):
            row_sum = int(np.sum(cm[i, :]))
            acc_v = 100.0 * cm[i, i] / row_sum if row_sum > 0 else 0.0
            writer.writerow([f"/{v}/"] + [int(x) for x in cm[i, :]] + [f"{acc_v:.1f}%"])


def plot_segmentation_demo(train_records: List[dict], out_path: str) -> None:
    """
    Hình 1: Minh họa trực quan từng bước phân đoạn nguyên âm bằng STE và
    lấy 1/3 đoạn giữa ổn định + phổ MFCC tương ứng trên 2 mẫu đại diện (/a/ và /i/).
    """
    samples = []
    for target_v in ["a", "i"]:
        for r in train_records:
            if r["vowel"] == target_v:
                samples.append(r)
                break

    fig, axes = plt.subplots(3, 2, figsize=(13.5, 8.2), gridspec_kw={"height_ratios": [1.0, 0.9, 1.1]})
    for col, rec in enumerate(samples):
        sr = rec["sr"]
        sig = rec["signal"]
        info = rec["seg_info"]
        t_sig = np.arange(len(sig)) / sr

        s_sec, e_sec = info["speech_start_sec"], info["speech_end_sec"]
        ms_sec, me_sec = info["mid_start_sec"], info["mid_end_sec"]

        # Hàng 1: Waveform + đánh dấu vùng nguyên âm & 1/3 giữa
        ax1 = axes[0, col]
        ax1.plot(t_sig, sig, color="#555555", lw=0.7)
        ax1.axvspan(s_sec, ms_sec, color="#ffd92f", alpha=0.28, label="1/3 đầu (chuyển tiếp)")
        ax1.axvspan(ms_sec, me_sec, color="#4daf4a", alpha=0.35, label="1/3 giữa (vùng ổn định lấy MFCC)")
        ax1.axvspan(me_sec, e_sec, color="#ffd92f", alpha=0.28, label="1/3 cuối (suy giảm)")
        ax1.axvline(s_sec, color="red", ls="--", lw=1.4, label="Biên Speech/Silence")
        ax1.axvline(e_sec, color="red", ls="--", lw=1.4)
        ax1.set_title(f"Mẫu [{rec['filename']}] — Phân đoạn & Chọn 1/3 giữa ({ms_sec:.2f}s–{me_sec:.2f}s)",
                      fontsize=10.5, fontweight="bold")
        ax1.set_ylabel("Biên độ")
        ax1.grid(True, alpha=0.25)
        if col == 0:
            ax1.legend(loc="upper right", fontsize=7.5)

        # Hàng 2: Short-Time Energy & Ngưỡng kép thích nghi
        ax2 = axes[1, col]
        ax2.plot(info["frame_times"], info["ste"], color="#e66101", lw=1.4, label="STE (25ms/10ms)")
        ax2.axhline(
            info["threshold_ratio"],
            color="red",
            ls="--",
            lw=1.1,
            label=f"Ngưỡng cố định STE = {info['threshold_ratio']:.2f}",
        )
        ax2.axvspan(ms_sec, me_sec, color="#4daf4a", alpha=0.2)
        ax2.set_ylabel("Năng lượng (STE)")
        ax2.grid(True, alpha=0.25)
        if col == 0:
            ax2.legend(loc="upper right", fontsize=7.5)

        # Hàng 3: MFCC (13 hệ số) trên vùng ổn định 1/3 giữa
        ax3 = axes[2, col]
        mfcc_mat = rec["mfcc_frames"].T  # (13, M)
        im = ax3.imshow(
            mfcc_mat, aspect="auto", origin="lower", cmap="coolwarm",
            extent=[ms_sec, me_sec, 0.5, N_MFCC + 0.5]
        )
        ax3.set_title(f"Chuỗi vector MFCC vùng ổn định ({mfcc_mat.shape[1]} khung x 13 chiều)", fontsize=9.5)
        ax3.set_xlabel("Thời gian (giây)")
        ax3.set_ylabel("Hệ số MFCC (c0..c12)")
        ax3.set_yticks([1, 4, 7, 10, 13])
        fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.03)

    fig.suptitle("MINH HỌA QUY TRÌNH PHÂN ĐOẠN NGUYÊN ÂM VÀ TRÍCH XUẤT MFCC VÙNG ỔN ĐỊNH",
                 fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fft_vs_mfcc_same_frame(train_records: List[dict], out_path: str) -> None:
    """Compare BT1 FFT and BT2 MFCC features extracted from the same stable frame."""
    selected = None
    for rec in train_records:
        if rec["vowel"] != "a":
            continue
        stable_frames = rec["seg_info"]["stable_frames"]
        if 0 < len(rec["mfcc_frames"]) <= len(stable_frames):
            selected = rec, stable_frames
            break
    if selected is None:
        raise ValueError("Không tìm được mẫu /a/ có frame FFT và MFCC căn chỉnh được.")

    rec, stable_frames = selected
    frame_idx = len(rec["mfcc_frames"]) // 2
    sr = rec["sr"]
    frame_len = stable_frames.shape[1]
    win_len = int(round(sr * FRAME_MS / 1000.0))
    if frame_len != win_len:
        raise ValueError(
            f"Frame phân đoạn dài {frame_len} mẫu, nhưng FRAME_MS yêu cầu {win_len} mẫu."
        )

    seg_info = rec["seg_info"]
    stable_seg = rec["signal"][
        seg_info["mid_start_sample"]:seg_info["mid_end_sample"]
    ]
    rms = float(np.sqrt(np.mean(stable_seg * stable_seg)))
    if rms <= 1e-12:
        raise ValueError(f"RMS quá nhỏ trong mẫu minh họa: {rec['filename']}")
    frame = stable_frames[frame_idx] / rms

    windowed = frame * np.hamming(frame_len)
    fft_complex = np.fft.fft(windowed, n=N_FFT_MFCC)
    fft_magnitude = np.abs(fft_complex[:N_FFT_MFCC // 2])
    fft_frequencies = np.fft.fftfreq(
        N_FFT_MFCC, d=1.0 / sr
    )[:N_FFT_MFCC // 2]
    mfcc = rec["mfcc_frames"][frame_idx]

    fig = plt.figure(figsize=(12.5, 7.5))
    grid = fig.add_gridspec(2, 2, height_ratios=(0.8, 1.4), hspace=0.38, wspace=0.25)
    ax_wave = fig.add_subplot(grid[0, :])
    ax_fft = fig.add_subplot(grid[1, 0])
    ax_mfcc = fig.add_subplot(grid[1, 1])

    time_ms = np.arange(frame_len) * 1000.0 / sr
    ax_wave.plot(time_ms, frame, color="#555555", lw=0.8)
    ax_wave.set_title(
        f"Cùng một frame ổn định 25 ms — {rec['filename']} "
        f"(frame {frame_idx + 1}/{len(stable_frames)})"
    )
    ax_wave.set_xlabel("Thời gian trong frame (ms)")
    ax_wave.set_ylabel("Biên độ (đã RMS-normalize)")
    ax_wave.grid(alpha=0.25)

    ax_fft.plot(fft_frequencies, fft_magnitude, color="#2878B5", lw=1.2)
    ax_fft.set_title(
        f"FFT biên độ — Hamming, NFFT={N_FFT_MFCC} "
        f"({len(fft_magnitude)} bin)"
    )
    ax_fft.set_xlabel("Tần số (Hz)")
    ax_fft.set_ylabel("Biên độ phổ")
    ax_fft.set_xlim(0, sr / 2)
    ax_fft.grid(alpha=0.25)

    coeff_indices = np.arange(N_MFCC)
    ax_mfcc.bar(coeff_indices, mfcc, color="#E1812C", width=0.72)
    ax_mfcc.axhline(0, color="black", lw=0.8)
    ax_mfcc.set_title(
        f"MFCC — librosa, Hann, N_MFCC={N_MFCC}"
    )
    ax_mfcc.set_xlabel("Chỉ số hệ số MFCC")
    ax_mfcc.set_ylabel("Giá trị hệ số")
    ax_mfcc.set_xticks(coeff_indices, [f"c{i}" for i in coeff_indices])
    ax_mfcc.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "SO SÁNH FFT VÀ MFCC TRÊN CÙNG MỘT FRAME",
        fontsize=14,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "Hai biểu diễn có số chiều và thang giá trị khác nhau; mỗi biểu đồ dùng trục tung riêng.",
        ha="center",
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_five_vowel_vectors(by_vowel_k1: Dict[str, np.ndarray], train_records: List[dict], out_path: str) -> None:
    """
    Hình 2 (Bắt buộc): Xuất 05 vector đặc trưng MFCC biểu diễn 05 nguyên âm trên cùng 01 đồ thị.
    Vẽ 2 subplot: (Trái) 13 hệ số MFCC đầy đủ (c0..c12); (Phải) Phóng to c1..c12 kèm dải sai lệch ±0.5*std
    để người thuyết trình giải thích trực tiếp cơ sở phân tách từng nguyên âm.
    """
    coeffs_all = np.arange(0, N_MFCC)
    coeffs_shape = np.arange(1, N_MFCC)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.1, 1.25]})

    for v in VOWELS:
        vec = by_vowel_k1[v][0]  # (13,)
        v_recs = np.vstack([r["mfcc_mean"] for r in train_records if r["vowel"] == v])
        std_vec = np.std(v_recs, axis=0)
        color = VOWEL_COLORS[v]

        ax1.plot(coeffs_all, vec, marker="o", lw=2.1, ms=5, color=color, label=f"/{v}/")

        ax2.plot(coeffs_shape, vec[1:], marker="o", lw=2.2, ms=5.5, color=color, label=f"/{v}/")
        ax2.fill_between(
            coeffs_shape,
            vec[1:] - 0.5 * std_vec[1:],
            vec[1:] + 0.5 * std_vec[1:],
            color=color, alpha=0.10
        )

    ax1.set_title("05 Vector đặc trưng MFCC (Đủ 13 hệ số c0..c12)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Chỉ số hệ số MFCC (N_MFCC = 13)")
    ax1.set_ylabel("Giá trị trung bình hệ số MFCC")
    ax1.set_xticks(coeffs_all)
    ax1.axhline(0, color="gray", lw=0.8, ls="--")
    ax1.grid(True, alpha=0.3)
    ax1.legend(title="Nguyên âm", fontsize=9, loc="lower right")

    ax2.set_title("Phóng to đường bao phổ (c1..c12) & vùng dao động ±0.5 std", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Hệ số hình dạng phổ (c1..c12)")
    ax2.set_ylabel("Giá trị hệ số MFCC")
    ax2.set_xticks(coeffs_shape)
    ax2.axhline(0, color="gray", lw=0.8, ls="--")
    ax2.grid(True, alpha=0.3)
    ax2.legend(title="Nguyên âm", fontsize=9, loc="upper right")

    fig.suptitle("BIỂU DIỄN 05 VECTOR ĐẶC TRƯNG MFCC CỦA 05 NGUYÊN ÂM (TẬP HUẤN LUYỆN - 28 NGƯỜI)",
                 fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_accuracy_comparison(k_results: List[dict], fft_results: List[dict], out_path: str) -> None:
    """
    Compare MFCC accuracy for K=1..5 with the published GitHub FFT baseline.
    """
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    labels = [f"FFT\nN={r['n_fft']}" for r in fft_results] + [
        f"MFCC\n(K={r['K']})" for r in k_results
    ]
    accs = [r["accuracy"] for r in fft_results] + [r["accuracy"] for r in k_results]
    corrects = [f"{r['correct']}/{r['total']}" for r in fft_results] + [
        f"{r['correct']}/{r['total']}" for r in k_results
    ]

    best_mfcc_acc = max(r["accuracy"] for r in k_results)
    best_kmeans_acc = max(r["accuracy"] for r in k_results if r["K"] >= 2)
    best_kmeans = [
        r["K"] for r in k_results
        if r["K"] >= 2 and r["accuracy"] == best_kmeans_acc
    ]
    colors = ["#9e9e9e"] * len(fft_results) + [
        "#2ca02c" if r["K"] == 1 and r["accuracy"] == best_mfcc_acc
        else "#ffbf00" if r["K"] >= 2 and r["accuracy"] == best_kmeans_acc
        else "#1f77b4"
        for r in k_results
    ]

    bars = ax.bar(range(len(labels)), accs, color=colors, edgecolor="black", linewidth=0.8, width=0.62)
    ax.axvline(len(fft_results) - 0.5, color="black", ls="--", lw=1.2, alpha=0.7)

    for idx, (bar, acc, cor) in enumerate(zip(bars, accs, corrects)):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.2,
            f"{acc:.2f}%\n({cor})",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Độ chính xác nhận dạng (%)", fontsize=10.5)
    ax.set_title("SO SÁNH BT1 FFT BASELINE (GITHUB) VÀ BT2 (MFCC + K-MEANS)",
                 fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y", alpha=0.3)

    # Nhãn phân vùng
    ax.text(1.0, 102, "Bài 1: FFT baseline GitHub", ha="center", fontsize=10, color="#555555", fontweight="bold")
    ax.text(len(fft_results) + 2.0, 102, "Bài tập 2: MFCC (N_MFCC=13) + K-Means",
            ha="center", fontsize=10, color="#1f77b4", fontweight="bold")
    ax.text(
        0.99,
        0.02,
        f"Xanh lá: MFCC K=1 tốt nhất | Vàng: K-Means cao nhất ({', '.join(f'K={k}' for k in best_kmeans)})",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_training_inertia(training_results: List[dict], out_path: str) -> None:
    """Plot K-Means training inertia across K, overall and normalized per vowel."""
    ks = sorted({row["K"] for row in training_results})
    totals = {
        k: sum(row["inertia"] for row in training_results if row["K"] == k)
        for k in ks
    }

    fig, (ax_total, ax_vowels) = plt.subplots(1, 2, figsize=(12.5, 5.2))
    ax_total.plot(
        ks,
        [totals[k] for k in ks],
        marker="o",
        linewidth=2,
        color="#1f77b4",
    )
    ax_total.set_title("Tổng bình phương khoảng cách đến tâm cụm")
    ax_total.set_xlabel("K (số tâm cho mỗi nguyên âm)")
    ax_total.set_ylabel("Tổng bình phương khoảng cách")
    ax_total.set_xticks(ks)
    ax_total.grid(True, alpha=0.3)

    for vowel in VOWELS:
        rows = {
            row["K"]: row
            for row in training_results
            if row["vowel"] == vowel
        }
        ax_vowels.plot(
            ks,
            [rows[k]["inertia"] / rows[k]["n_frames"] for k in ks],
            marker="o",
            linewidth=1.8,
            color=VOWEL_COLORS[vowel],
            label=f"/{vowel}/",
        )
    ax_vowels.set_title("Khoảng cách bình phương trung bình theo nguyên âm")
    ax_vowels.set_xlabel("K (số tâm cho mỗi nguyên âm)")
    ax_vowels.set_ylabel("Bình phương khoảng cách trung bình mỗi khung")
    ax_vowels.set_xticks(ks)
    ax_vowels.grid(True, alpha=0.3)
    ax_vowels.legend(title="Nguyên âm")

    fig.suptitle(
        "PHÂN CỤM K-MEANS TRÊN TẬP HUẤN LUYỆN — ĐỘ PHÂN TÁN GIẢM KHI TĂNG SỐ TÂM",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Chỉ số này đo độ chặt của cụm trên tập huấn luyện, không phải độ chính xác nhận dạng.",
        ha="center",
        fontsize=9.5,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_kmeans_convergence(
    train_records: List[dict],
    out_path: str,
    max_iterations: int = 20,
) -> None:
    """Plot best training clustering objective under increasing iteration limits."""
    fig, axes = plt.subplots(
        len(VOWELS),
        1,
        figsize=(10, 14),
        sharex=True,
    )
    iteration_limits = range(1, max_iterations + 1)

    for ax, vowel in zip(axes, VOWELS):
        records = [record for record in train_records if record["vowel"] == vowel]
        frames = np.vstack([record["mfcc_frames"] for record in records])
        for k in K_VALUES:
            mean_inertias = []
            for iteration_limit in iteration_limits:
                model = KMeans(
                    n_clusters=k,
                    random_state=42,
                    n_init=20,
                    max_iter=iteration_limit,
                )
                model.fit(frames)
                mean_inertias.append(model.inertia_ / len(frames))

            ax.plot(
                list(iteration_limits),
                mean_inertias,
                marker="o",
                markersize=3,
                linewidth=1.5,
                label=f"K={k}",
            )

        ax.set_title(f"Nguyên âm /{vowel}/")
        ax.set_ylabel("Bình phương khoảng cách\ntrung bình mỗi khung")
        ax.grid(True, alpha=0.25)

    axes[-1].set_xlabel("Số vòng lặp tối đa được cho phép")
    axes[0].legend(title="Số tâm mỗi nguyên âm", ncol=len(K_VALUES), loc="upper right")
    fig.suptitle(
        "QUÁ TRÌNH GIẢM ĐỘ PHÂN TÁN CỦA K-MEANS TRÊN TẬP HUẤN LUYỆN",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.008,
        "Mỗi mốc chạy lại từ đầu với 20 lần khởi tạo và giữ kết quả có khoảng cách thấp nhất; "
        "không phải đường đi của một lần khởi tạo duy nhất.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.02, 0.035, 0.98, 0.97))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_train_test_comparison(
    train_records: List[dict],
    test_records: List[dict],
    k_results: List[dict],
    out_path: str,
) -> None:
    """Compare utterance-level feature distributions and recognition accuracy."""
    train_means = np.vstack([rec["mfcc_mean"] for rec in train_records])
    test_means = np.vstack([rec["mfcc_mean"] for rec in test_records])
    scaler = StandardScaler().fit(train_means)
    train_scaled = scaler.transform(train_means)
    test_scaled = scaler.transform(test_means)
    pca = PCA(n_components=2, random_state=42).fit(train_scaled)
    train_2d = pca.transform(train_scaled)
    test_2d = pca.transform(test_scaled)

    fig, (ax_distribution, ax_accuracy) = plt.subplots(
        1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.35, 1]}
    )
    train_labels = np.asarray([rec["vowel"] for rec in train_records])
    test_labels = np.asarray([rec["vowel"] for rec in test_records])

    for vowel in VOWELS:
        train_indices = np.flatnonzero(train_labels == vowel)
        test_indices = np.flatnonzero(test_labels == vowel)
        color = VOWEL_COLORS[vowel]
        ax_distribution.scatter(
            train_2d[train_indices, 0],
            train_2d[train_indices, 1],
            color=color,
            marker="o",
            alpha=0.55,
            s=35,
        )
        ax_distribution.scatter(
            test_2d[test_indices, 0],
            test_2d[test_indices, 1],
            color=color,
            marker="^",
            alpha=0.9,
            s=48,
        )

        train_center = train_2d[train_indices].mean(axis=0)
        test_center = test_2d[test_indices].mean(axis=0)
        ax_distribution.plot(
            [train_center[0], test_center[0]],
            [train_center[1], test_center[1]],
            color=color,
            linestyle="--",
            linewidth=1.2,
            alpha=0.75,
        )
        ax_distribution.scatter(
            train_center[0],
            train_center[1],
            color=color,
            marker="X",
            edgecolor="black",
            s=115,
            zorder=4,
        )
        ax_distribution.scatter(
            test_center[0],
            test_center[1],
            color=color,
            marker="P",
            edgecolor="black",
            s=115,
            zorder=4,
        )

    vowel_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=VOWEL_COLORS[vowel],
            markersize=8,
            label=f"/{vowel}/",
        )
        for vowel in VOWELS
    ]
    split_handles = [
        plt.Line2D(
            [0], [0], marker="o", color="black", linestyle="None",
            label="Huấn luyện",
        ),
        plt.Line2D(
            [0], [0], marker="^", color="black", linestyle="None",
            label="Kiểm thử",
        ),
        plt.Line2D(
            [0], [0], marker="X", color="black", linestyle="None",
            label="Tâm huấn luyện",
        ),
        plt.Line2D(
            [0], [0], marker="P", color="black", linestyle="None",
            label="Tâm kiểm thử",
        ),
    ]
    vowel_legend = ax_distribution.legend(
        handles=vowel_handles, title="Nguyên âm", loc="upper right"
    )
    ax_distribution.add_artist(vowel_legend)
    ax_distribution.legend(handles=split_handles, loc="lower right", fontsize=8)
    variance = pca.explained_variance_ratio_ * 100
    ax_distribution.set_title("Phân bố MFCC trung bình theo từng file")
    ax_distribution.set_xlabel(f"Thành phần chính 1 ({variance[0]:.1f}% phương sai)")
    ax_distribution.set_ylabel(f"Thành phần chính 2 ({variance[1]:.1f}% phương sai)")
    ax_distribution.grid(True, alpha=0.25)
    ax_distribution.text(
        0.02,
        0.02,
        "Đường đứt nối tâm train–test cùng nguyên âm.\n"
        "PCA chỉ hiển thị hai chiều đầu.",
        transform=ax_distribution.transAxes,
        fontsize=8.5,
        bbox={"facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )

    ks = [row["K"] for row in k_results]
    x = np.arange(len(ks))
    width = 0.36
    train_accuracy = [row["train_accuracy"] for row in k_results]
    test_accuracy = [row["accuracy"] for row in k_results]
    train_bars = ax_accuracy.bar(
        x - width / 2,
        train_accuracy,
        width,
        label="Huấn luyện (đánh giá lại)",
        color="#4c78a8",
    )
    test_bars = ax_accuracy.bar(
        x + width / 2,
        test_accuracy,
        width,
        label="Kiểm thử",
        color="#f58518",
    )
    for bars in (train_bars, test_bars):
        ax_accuracy.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax_accuracy.set_xticks(x, [f"K={k}" for k in ks])
    ax_accuracy.set_ylim(0, 110)
    ax_accuracy.set_ylabel("Độ chính xác nhận dạng (%)")
    ax_accuracy.set_title("Độ chính xác theo K")
    ax_accuracy.legend(fontsize=8)
    ax_accuracy.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "SO SÁNH TẬP HUẤN LUYỆN VÀ TẬP KIỂM THỬ",
        fontsize=13,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Đánh giá lại trên tập huấn luyện không độc lập vì các file này đã dùng để học tâm cụm.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_train_test_by_vowel(
    train_records: List[dict],
    test_records: List[dict],
    out_path: str,
) -> None:
    """Plot train/test utterance-level MFCC distributions in separate vowel panels."""
    train_means = np.vstack([rec["mfcc_mean"] for rec in train_records])
    test_means = np.vstack([rec["mfcc_mean"] for rec in test_records])
    scaler = StandardScaler().fit(train_means)
    train_scaled = scaler.transform(train_means)
    test_scaled = scaler.transform(test_means)
    pca = PCA(n_components=2, random_state=42).fit(train_scaled)
    train_2d = pca.transform(train_scaled)
    test_2d = pca.transform(test_scaled)
    train_labels = np.asarray([rec["vowel"] for rec in train_records])
    test_labels = np.asarray([rec["vowel"] for rec in test_records])

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(12, 13),
        sharex=True,
        sharey=True,
    )
    flat_axes = axes.ravel()

    for idx, vowel in enumerate(VOWELS):
        ax = flat_axes[idx]
        train_indices = np.flatnonzero(train_labels == vowel)
        test_indices = np.flatnonzero(test_labels == vowel)
        color = VOWEL_COLORS[vowel]
        ax.scatter(
            train_2d[train_indices, 0],
            train_2d[train_indices, 1],
            color=color,
            marker="o",
            alpha=0.55,
            s=42,
            label="Tập huấn luyện",
        )
        ax.scatter(
            test_2d[test_indices, 0],
            test_2d[test_indices, 1],
            color=color,
            marker="^",
            alpha=0.9,
            s=55,
            label="Tập kiểm thử",
        )

        train_center = train_2d[train_indices].mean(axis=0)
        test_center = test_2d[test_indices].mean(axis=0)
        ax.plot(
            [train_center[0], test_center[0]],
            [train_center[1], test_center[1]],
            color="#333333",
            linestyle="--",
            linewidth=1.5,
            zorder=3,
        )
        ax.scatter(
            train_center[0],
            train_center[1],
            color="#222222",
            marker="X",
            s=125,
            zorder=4,
            label="Tâm tập huấn luyện",
        )
        ax.scatter(
            test_center[0],
            test_center[1],
            color="#222222",
            marker="P",
            s=125,
            zorder=4,
            label="Tâm tập kiểm thử",
        )
        ax.set_title(f"Nguyên âm /{vowel}/")
        ax.grid(True, alpha=0.25)

    flat_axes[-1].axis("off")
    variance = pca.explained_variance_ratio_ * 100
    for ax in axes[-1, :]:
        if ax.axison:
            ax.set_xlabel(f"Thành phần chính 1 ({variance[0]:.1f}% phương sai)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Thành phần chính 2 ({variance[1]:.1f}% phương sai)")

    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.045),
    )
    fig.suptitle(
        "PHÂN BỐ MFCC TRUNG BÌNH THEO TỪNG NGUYÊN ÂM: HUẤN LUYỆN VÀ KIỂM THỬ",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.015,
        "Mỗi điểm là một file; đường đứt nối tâm hai tập. PCA được fit trên tập huấn luyện; "
        "hình chỉ thể hiện hai chiều đầu.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.02, 0.09, 0.98, 0.96))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix_highlighted(cm: np.ndarray, k: int, acc: float, out_path: str) -> None:
    """
    Vẽ confusion matrix cho một K, highlight nguyên âm nhận dạng đúng nhiều nhất
    (xanh lá) và bị nhận dạng sai nhiều nhất (đỏ cam).
    """
    n = len(VOWELS)
    diag = np.diag(cm)
    row_sums = np.sum(cm, axis=1)
    errors_per_vowel = row_sums - diag

    best_vowel_idx = int(np.argmax(diag))
    worst_vowel_idx = int(np.argmax(errors_per_vowel))

    fig, ax = plt.subplots(figsize=(8.0, 6.6))
    im = ax.imshow(cm, cmap="Blues", aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"/{v}/" for v in VOWELS], fontsize=11, fontweight="bold")
    ax.set_yticklabels([f"/{v}/" for v in VOWELS], fontsize=11, fontweight="bold")
    ax.set_xlabel("Nhãn dự đoán", fontsize=11.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Nhãn đúng", fontsize=11.5, fontweight="bold", labelpad=8)

    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            val = cm[i, j]
            pct = 100.0 * val / row_sums[i] if row_sums[i] > 0 else 0.0
            txt = f"{val}\n({pct:.1f}%)" if i == j or val > 0 else "0"
            color = "white" if val > thresh else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=10, fontweight="bold")

    # Highlight ô nhận dạng đúng nhiều nhất
    rect_best = patches.Rectangle(
        (best_vowel_idx - 0.48, best_vowel_idx - 0.48), 0.96, 0.96,
        linewidth=3.0, edgecolor="#2ca02c", facecolor="none",
        label=f"Đúng nhiều nhất: /{VOWELS[best_vowel_idx]}/ ({diag[best_vowel_idx]}/{row_sums[best_vowel_idx]})"
    )
    ax.add_patch(rect_best)

    # Highlight hàng của nguyên âm bị nhận dạng sai nhiều nhất
    rect_worst = patches.Rectangle(
        (-0.48, worst_vowel_idx - 0.48), n - 0.04, 0.96,
        linewidth=3.0, edgecolor="#d62728", linestyle="--", facecolor="none",
        label=f"Sai nhiều nhất: /{VOWELS[worst_vowel_idx]}/ (sai {errors_per_vowel[worst_vowel_idx]}/{row_sums[worst_vowel_idx]})"
    )
    ax.add_patch(rect_worst)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Số file kiểm thử")
    ax.set_title(
        f"MA TRẬN NHẦM LẪN (CONFUSION MATRIX) — MFCC + K-MEANS (K = {k})\n"
        f"Độ chính xác tổng hợp trên tập kiểm thử (70 file): {acc:.2f}%",
        fontsize=11.5, fontweight="bold", pad=12
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9.5, frameon=True)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pca_clusters(
    train_records: List[dict],
    by_vowel_centers: Dict[str, np.ndarray],
    k: int,
    out_path: str,
    pca: PCA,
) -> None:
    """
    Chiếu các khung MFCC huấn luyện và tâm K-Means của một K lên không gian PCA.
    """
    frame_blocks = [r["mfcc_frames"] for r in train_records]
    X_frames = np.vstack(frame_blocks)
    frame_labels = np.concatenate([
        np.full(len(r["mfcc_frames"]), r["vowel"], dtype=object)
        for r in train_records
    ])

    X_2d = pca.transform(X_frames)
    rng = np.random.default_rng(42)

    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    for v in VOWELS:
        class_indices = np.flatnonzero(frame_labels == v)
        if class_indices.size > 500:
            class_indices = np.sort(rng.choice(class_indices, size=500, replace=False))
        c = VOWEL_COLORS[v]
        ax.scatter(
            X_2d[class_indices, 0], X_2d[class_indices, 1],
            color=c, alpha=0.25, s=10, label=f"Khung train /{v}/",
        )

        centers_2d = pca.transform(by_vowel_centers[v])
        ax.scatter(
            centers_2d[:, 0], centers_2d[:, 1],
            color=c, marker="*", s=220, edgecolor="black", linewidth=1.2,
            label=f"Tâm cụm K-means /{v}/"
        )

    var_exp = pca.explained_variance_ratio_ * 100.0
    ax.set_xlabel(f"Thành phần chính 1 (PC1 - {var_exp[0]:.1f}% phương sai)", fontsize=10)
    ax.set_ylabel(f"Thành phần chính 2 (PC2 - {var_exp[1]:.1f}% phương sai)", fontsize=10)
    ax.set_title(f"PHÂN BỐ KHÔNG GIAN ĐẶC TRƯNG MFCC VÀ CÁC TÂM CỤM K-MEANS (K = {k})",
                 fontsize=11.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5, ncol=1)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pca_test_file_means(
    test_records: List[dict],
    by_vowel_centers: Dict[str, np.ndarray],
    k: int,
    out_path: str,
    pca: PCA,
) -> None:
    """Plot one mean-MFCC point per test file beside the selected train centers."""
    test_means = np.vstack([record["mfcc_mean"] for record in test_records])
    test_labels = np.asarray([record["vowel"] for record in test_records])
    test_2d = pca.transform(test_means)

    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    for vowel in VOWELS:
        indices = np.flatnonzero(test_labels == vowel)
        color = VOWEL_COLORS[vowel]
        ax.scatter(
            test_2d[indices, 0],
            test_2d[indices, 1],
            color=color,
            marker="o",
            alpha=0.75,
            s=42,
            label=f"File test nhãn /{vowel}/",
        )

        centers_2d = pca.transform(by_vowel_centers[vowel])
        ax.scatter(
            centers_2d[:, 0],
            centers_2d[:, 1],
            color=color,
            marker="*",
            s=220,
            edgecolor="black",
            linewidth=1.2,
            zorder=4,
            label=f"Tâm K-Means train K={k} /{vowel}/",
        )

    variance = pca.explained_variance_ratio_ * 100.0
    ax.set_xlabel(f"Thành phần chính 1 (PC1 - {variance[0]:.1f}% phương sai)")
    ax.set_ylabel(f"Thành phần chính 2 (PC2 - {variance[1]:.1f}% phương sai)")
    ax.set_title(
        f"MFCC TRUNG BÌNH MỖI FILE TEST VÀ TÂM K-MEANS TRAIN (K = {k})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5)
    fig.text(
        0.5,
        0.015,
        "Mỗi chấm là một file test, tô màu theo nhãn thật; ngôi sao là tâm K-Means "
        f"học từ frame train (K={k}). PCA được fit trên frame MFCC train.",
        ha="center",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0.02, 0.06, 0.98, 0.97))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="BT2 v2: MFCC + K-Means với VAD fixed-threshold.")
    parser.add_argument("--dataset-dir", default="", help="Đường dẫn tới Dataset_vowels.")
    parser.add_argument("--output-dir", default="", help="Thư mục lưu bảng kết quả và đồ thị.")
    args = parser.parse_args()

    dataset_dir = find_dataset_dir(args.dataset_dir)
    train_dir = os.path.join(dataset_dir, "NguyenAmHuanLuyen-16k")
    test_dir = os.path.join(dataset_dir, "NguyenAmKiemThu-16k")

    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.output_dir or os.path.join(script_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 88)
    print("BÀI TẬP 2 v2: MFCC + K-MEANS VỚI PHÂN ĐOẠN STE FIXED-THRESHOLD")
    print(f">> Tập huấn luyện: {train_dir}")
    print(f">> Tập kiểm thử  : {test_dir}")
    print("=" * 88)

    train_records = load_split_dataset(train_dir)
    test_records = load_split_dataset(test_dir)
    print(f"Đã nạp: {len(train_records)} file train (28 người) | {len(test_records)} file test (14 người)\n")
    pca_train_frames = np.vstack([r["mfcc_frames"] for r in train_records])
    pca = PCA(n_components=2, random_state=42).fit(pca_train_frames)

    # Đối chiếu BT1 (FFT)
    fft_results = get_github_fft_baseline()
    print(">> ĐỐI CHIẾU BÀI TẬP 1 (ĐẶC TRƯNG PHỔ FFT):")
    print(f"   Nguồn baseline: {fft_results[0]['source']}")
    for r in fft_results:
        print(
            f"   * {r['method']} (N_FFT={r['n_fft']}): "
            f"{r['accuracy']:.2f}% ({r['correct']}/{r['total']})"
        )
    save_csv(fft_results, os.path.join(out_dir, "fft_baseline_github.csv"))

    # Dùng cùng pool frame train và cùng vector test trung bình cho mọi K.
    k_results = []
    training_results = []
    all_runs = {}
    fitted_runs = {}

    print("\n>> KẾT QUẢ K-MEANS TRÊN TẬP HUẤN LUYỆN:")
    print("   Inertia là tổng bình phương khoảng cách của frame train tới tâm cụm; không phải accuracy.")
    print(f"{'K':<4} | {'Nguyên âm':<11} | {'Số frame':<9} | {'Inertia':<14} | {'Inertia/frame':<14} | {'Số vòng lặp':<11}")
    print("-" * 91)

    for k in K_VALUES:
        protos, proto_lbls, by_vowel_k, training_stats = build_prototypes_for_K(
            train_records, k=k
        )
        total_frames = 0
        total_inertia = 0.0
        for stat in training_stats:
            row = {"K": k, **stat}
            row["inertia_per_frame"] = stat["inertia"] / stat["n_frames"]
            training_results.append(row)
            total_frames += stat["n_frames"]
            total_inertia += stat["inertia"]
            print(
                f"{k:<4} | /{stat['vowel']}/".ljust(18)
                + f" | {stat['n_frames']:<9d} | {stat['inertia']:<14.3f} "
                + f"| {row['inertia_per_frame']:<14.3f} | {stat['n_iter']:<11d}"
            )
        print(
            f"{k:<4} | {'TỔNG':<11} | {total_frames:<9d} | {total_inertia:<14.3f} "
            f"| {total_inertia / total_frames:<14.3f} | {'-':<11}"
        )
        fitted_runs[k] = {
            "prototypes": protos,
            "proto_labels": proto_lbls,
            "by_vowel": by_vowel_k,
            "training_stats": training_stats,
        }

    print("\n>> SO SÁNH ĐỘ CHÍNH XÁC TRÊN TRAIN VÀ TEST (MFCC N_MFCC=13):")
    print(
        f"{'K':<4} | {'Train đúng/tổng':<16} | {'Train (%)':<11} "
        f"| {'Test đúng/tổng':<15} | {'Test (%)':<10}"
    )
    print("-" * 75)

    for k in K_VALUES:
        fitted = fitted_runs[k]
        train_acc, _, train_details = evaluate_on_test(
            train_records,
            fitted["prototypes"],
            fitted["proto_labels"],
        )
        train_correct = sum(row["result"] == "Đúng" for row in train_details)
        acc, cm, details = evaluate_on_test(
            test_records,
            fitted["prototypes"],
            fitted["proto_labels"],
        )
        correct_cnt = sum(1 for d in details if d["result"] == "Đúng")
        total_cnt = len(details)

        label = f"MFCC + K-Means (K={k})"
        print(
            f"{k:<4} | {f'{train_correct}/{len(train_records)}':<16} "
            f"| {train_acc:<11.2f} | {f'{correct_cnt}/{total_cnt}':<15} "
            f"| {acc:<10.2f}"
        )

        k_results.append({
            "K": k,
            "method": label,
            "n_mfcc": N_MFCC,
            "num_prototypes": len(fitted["prototypes"]),
            "train_correct": train_correct,
            "train_total": len(train_records),
            "train_accuracy": round(train_acc, 2),
            "correct": correct_cnt,
            "total": total_cnt,
            "accuracy": round(acc, 2),
        })
        all_runs[k] = {
            "acc": acc,
            "train_acc": train_acc,
            "cm": cm,
            "details": details,
            "by_vowel": fitted["by_vowel"],
            "training_stats": fitted["training_stats"],
        }

    # Chọn K tốt nhất trong K = {2, 3, 4, 5} theo yêu cầu Output của đề bài
    best_k = max([2, 3, 4, 5], key=lambda k: (all_runs[k]["acc"], -k))
    best_run = all_runs[best_k]

    print("-" * 80)
    print(f">> MÔ HÌNH TỐI ƯU TRONG K={{2,3,4,5}}: K = {best_k} -> Độ chính xác = {best_run['acc']:.2f}%\n")

    # In và lưu confusion matrix cùng dự đoán cho mọi K.
    for k in K_VALUES:
        run = all_runs[k]
        cm = run["cm"]
        diag = np.diag(cm)
        row_sums = np.sum(cm, axis=1)
        errs = row_sums - diag
        best_v = VOWELS[int(np.argmax(diag))]
        worst_v = VOWELS[int(np.argmax(errs))]

        print(f"\n>> MA TRẬN NHẦM LẪN (K = {k}, accuracy = {run['acc']:.2f}%):")
        print("Nhãn đúng \\ Dự đoán | " + " | ".join(f"/{v}/".center(5) for v in VOWELS) + " | Đúng (%)")
        print("-" * 68)
        for i, v in enumerate(VOWELS):
            row_str = " | ".join(f"{cm[i, j]:^5d}" for j in range(len(VOWELS)))
            pct = 100.0 * cm[i, i] / row_sums[i] if row_sums[i] else 0.0
            print(f"{f'/{v}/':<19} | {row_str} | {pct:5.1f}%")
        print("-" * 68)
        print(
            f"   * Đúng nhiều nhất: /{best_v}/ "
            f"({diag[VOWELS.index(best_v)]}/{row_sums[VOWELS.index(best_v)]})"
        )
        print(
            f"   * Sai nhiều nhất : /{worst_v}/ "
            f"(sai {errs[VOWELS.index(worst_v)]}/{row_sums[VOWELS.index(worst_v)]})"
        )

        save_csv(
            run["details"],
            os.path.join(out_dir, f"test_predictions_K{k}.csv"),
        )
        save_confusion_matrix_csv(
            cm,
            os.path.join(out_dir, f"confusion_matrix_K{k}.csv"),
        )
        plot_confusion_matrix_highlighted(
            cm,
            k,
            run["acc"],
            os.path.join(out_dir, f"fig4_confusion_matrix_K{k}.png"),
        )
        plot_pca_clusters(
            train_records,
            run["by_vowel"],
            k,
            os.path.join(out_dir, f"fig5_pca_clusters_K{k}.png"),
            pca,
        )
        if k in (1, 3):
            plot_pca_test_file_means(
                test_records,
                run["by_vowel"],
                k,
                os.path.join(out_dir, f"fig5_pca_test_file_means_K{k}.png"),
                pca,
            )

    # Gộp dự đoán theo file để nhìn trực tiếp K nào sửa hoặc làm sai từng mẫu.
    detail_by_k = {
        k: {row["file"]: row for row in all_runs[k]["details"]}
        for k in K_VALUES
    }
    comparison_rows = []
    for rec in test_records:
        comparison = {
            "speaker": rec["speaker"],
            "file": rec["filename"],
            "true_vowel": f"/{rec['vowel']}/",
        }
        for k in K_VALUES:
            detail = detail_by_k[k][rec["filename"]]
            comparison[f"pred_K{k}"] = detail["pred_vowel"]
            comparison[f"result_K{k}"] = detail["result"]
        comparison_rows.append(comparison)
    save_csv(
        comparison_rows,
        os.path.join(out_dir, "test_predictions_all_K.csv"),
    )

    baseline_by_file = detail_by_k[1]
    changed_counts = {1: (0, 0)}
    print("\n>> SO SÁNH TỪNG K VỚI K=1:")
    for k in K_VALUES[1:]:
        corrected = sum(
            baseline_by_file[file]["result"] == "Sai"
            and detail_by_k[k][file]["result"] == "Đúng"
            for file in baseline_by_file
        )
        regressed = sum(
            baseline_by_file[file]["result"] == "Đúng"
            and detail_by_k[k][file]["result"] == "Sai"
            for file in baseline_by_file
        )
        changed_counts[k] = (corrected, regressed)
        print(
            f"   K={k}: sửa {corrected} mẫu K=1 sai; "
            f"làm sai {regressed} mẫu K=1 đúng; "
            f"chênh lệch ròng {corrected - regressed:+d} mẫu."
        )

    # Lưu bảng accuracy chung.
    for result in k_results:
        corrected, regressed = changed_counts[result["K"]]
        result["fixed_vs_K1"] = corrected
        result["new_errors_vs_K1"] = regressed
        result["net_change_vs_K1"] = corrected - regressed
    save_csv(k_results, os.path.join(out_dir, "accuracy_summary_K.csv"))
    save_csv(
        training_results,
        os.path.join(out_dir, "kmeans_training_summary.csv"),
    )

    # Vẽ toàn bộ đồ thị trực quan
    plot_training_inertia(
        training_results,
        os.path.join(out_dir, "fig6_kmeans_training_inertia.png"),
    )
    plot_kmeans_convergence(
        train_records,
        os.path.join(out_dir, "fig9_kmeans_convergence.png"),
    )
    plot_train_test_comparison(
        train_records,
        test_records,
        k_results,
        os.path.join(out_dir, "fig7_train_test_comparison.png"),
    )
    plot_train_test_by_vowel(
        train_records,
        test_records,
        os.path.join(out_dir, "fig8_train_test_by_vowel.png"),
    )
    plot_segmentation_demo(train_records, os.path.join(out_dir, "fig1_segmentation_stable_region.png"))
    plot_five_vowel_vectors(
        all_runs[1]["by_vowel"],
        train_records,
        os.path.join(out_dir, "fig2_five_vowel_mfcc_vectors.png"),
    )
    plot_fft_vs_mfcc_same_frame(
        train_records,
        os.path.join(out_dir, "fig2b_fft_vs_mfcc_same_frame.png"),
    )
    plot_accuracy_comparison(k_results, fft_results, os.path.join(out_dir, "fig3_accuracy_vs_K_and_FFT.png"))
    print(
        f"\n>> Đã xuất so sánh train-test, bảng kết quả train, inertia theo K, "
        f"dự đoán, confusion matrix và PCA tại: {out_dir}"
    )
    print("=" * 88)


if __name__ == "__main__":
    main()
