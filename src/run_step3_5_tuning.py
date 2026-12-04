import os
import sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.audio_utils import load_audio, scan_dataset
from src.modules.feature_fft import (
    extract_fft_vector,
    build_vowel_templates,
    get_stable_frames,
    _l2_normalize,
    VOWELS,
)
from src.modules.classifier import predict_vowel, evaluate_dataset

RESULTS_DIR = str(PROJECT_ROOT / "results")
BASELINE_ACC = {512: 82.86, 1024: 84.29, 2048: 84.29}
N_FFT_LIST = [512, 1024, 2048]


def resolve_data_dir(base_dir: Path, folder_name: str) -> Path:
    """Tìm đúng thư mục dữ liệu (hỗ trợ tên có hoặc không có hậu tố '_')."""
    candidate = base_dir / folder_name
    if candidate.exists():
        return candidate
    candidate_alt = base_dir / f"{folder_name}_"
    return candidate_alt if candidate_alt.exists() else candidate


def make_speaker_folds(records: list, n_folds: int = 4) -> list:
    """Chia danh sách speaker_id thành n_folds nhóm không chồng lấn (GroupKFold)."""
    speakers = sorted(set(r["speaker_id"] for r in records))
    folds = [set(speakers[i::n_folds]) for i in range(n_folds)]
    return folds


def preload_audio(records: list) -> dict:
    """Nạp sẵn tín hiệu vào RAM để tăng tốc Grid Search."""
    return {rec["file_path"]: load_audio(rec["file_path"]) for rec in records}


def run_cv_for_params(
    train_records: list,
    audio_cache: dict,
    folds: list,
    n_fft: int,
    frame_len_ms: int,
    threshold_ratio: float,
    window_type: str,
    l2_norm: bool,
) -> float:
    """Chạy 4-fold Speaker-Independent CV cho 1 bộ tham số."""
    seg_params = {
        "frame_len_ms": frame_len_ms,
        "frame_shift_ms": 10,
        "threshold_ratio": threshold_ratio,
    }

    file_vectors = {}
    for rec in train_records:
        fp = rec["file_path"]
        signal, sr = audio_cache[fp]
        frames = get_stable_frames(signal, sr, seg_params)
        file_vectors[fp] = extract_fft_vector(
            frames, n_fft, window_type=window_type, l2_norm=l2_norm
        )

    total_correct = 0
    total_samples = 0

    for val_speakers in folds:
        grouped_train = {v: [] for v in VOWELS}
        val_subset = []

        for rec in train_records:
            label = rec.get("vowel", rec.get("label"))
            vec = file_vectors[rec["file_path"]]
            if rec["speaker_id"] in val_speakers:
                val_subset.append((label, vec))
            else:
                grouped_train[label].append(vec)

        templates = {}
        for v in VOWELS:
            tpl = np.mean(grouped_train[v], axis=0)
            if l2_norm:
                tpl = _l2_normalize(tpl)
            templates[v] = tpl

        for true_label, vec in val_subset:
            pred_label, _ = predict_vowel(vec, templates)
            if pred_label == true_label:
                total_correct += 1
            total_samples += 1

    return (total_correct / total_samples) * 100.0 if total_samples > 0 else 0.0


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data_root = PROJECT_ROOT / "data"
    train_dir = resolve_data_dir(data_root, "NguyenAmHuanLuyen-16k")
    test_dir = resolve_data_dir(data_root, "NguyenAmKiemThu-16k")

    train_records = scan_dataset(train_dir)
    test_records = scan_dataset(test_dir)
    print(f"Loaded Train: {len(train_records)} files | Test: {len(test_records)} files")

    folds = make_speaker_folds(train_records, n_folds=4)
    audio_cache = preload_audio(train_records)

    param_grid = list(
        product(
            [False, True],
            ["hamming", "hann"],
            [20, 25, 30],
            [0.01, 0.03, 0.05, 0.08],
        )
    )

    print(f"Đang chạy 4-fold Speaker CV cho {len(param_grid)} tổ hợp tham số (N_FFT=1024)...")
    cv_rows = []
    for l2_norm, window_type, frame_len_ms, threshold_ratio in param_grid:
        cv_acc = run_cv_for_params(
            train_records,
            audio_cache,
            folds,
            n_fft=1024,
            frame_len_ms=frame_len_ms,
            threshold_ratio=threshold_ratio,
            window_type=window_type,
            l2_norm=l2_norm,
        )
        cv_rows.append(
            {
                "l2_norm": l2_norm,
                "window_type": window_type,
                "frame_len_ms": frame_len_ms,
                "threshold_ratio": threshold_ratio,
                "CV_Accuracy (%)": round(cv_acc, 2),
            }
        )

    cv_df = (
        pd.DataFrame(cv_rows)
        .sort_values(by="CV_Accuracy (%)", ascending=False)
        .reset_index(drop=True)
    )
    cv_path = os.path.join(RESULTS_DIR, "step3_5_cv_tuning.csv")
    cv_df.to_csv(cv_path, index=False, encoding="utf-8-sig")

    print("\n=== TOP 5 BỘ THAM SỐ TRÊN 4-FOLD SPEAKER CV ===")
    print(cv_df.head(5).to_string(index=False))

    best = cv_df.iloc[0]
    best_seg_params = {
        "frame_len_ms": int(best["frame_len_ms"]),
        "frame_shift_ms": 10,
        "threshold_ratio": float(best["threshold_ratio"]),
    }
    best_window = str(best["window_type"])
    best_l2 = bool(best["l2_norm"])

    print(
        f"\n>>> CHỐT THAM SỐ TỐT NHẤT TỪ CV: l2_norm={best_l2}, window_type='{best_window}', "
        f"frame_len_ms={best_seg_params['frame_len_ms']}, threshold_ratio={best_seg_params['threshold_ratio']} "
        f"(CV_Acc = {best['CV_Accuracy (%)']:.2f}%)"
    )

    compare_rows = []
    best_test_acc = -1.0
    best_test_n_fft = None
    best_test_cm = None

    for n_fft in N_FFT_LIST:
        templates = build_vowel_templates(
            train_records,
            n_fft,
            best_seg_params,
            window_type=best_window,
            l2_norm=best_l2,
        )
        acc, results_df, cm = evaluate_dataset(
            test_records,
            templates,
            n_fft,
            best_seg_params,
            window_type=best_window,
            l2_norm=best_l2,
        )
        base_acc = BASELINE_ACC[n_fft]
        compare_rows.append(
            {
                "N_FFT": n_fft,
                "Baseline (%)": base_acc,
                "Tuned (%)": round(acc, 2),
                "Chênh lệch (%)": round(acc - base_acc, 2),
                "Tuned Correct": f"{int(results_df['is_correct'].sum())}/{len(results_df)}",
            }
        )
        if acc > best_test_acc:
            best_test_acc = acc
            best_test_n_fft = n_fft
            best_test_cm = cm

    print("\n=== SO SÁNH TRÊN TẬP TEST (70 FILES): BASELINE (STEP 3) VS. TUNED (STEP 3.5) ===")
    print(pd.DataFrame(compare_rows).to_string(index=False))

    cm_df = pd.DataFrame(
        best_test_cm,
        index=[f"True /{v}/" for v in VOWELS],
        columns=[f"Pred /{v}/" for v in VOWELS],
    )
    print(
        f"\n=== CONFUSION MATRIX BẢN TUNED (N_FFT = {best_test_n_fft}, Accuracy = {best_test_acc:.2f}%) ==="
    )
    print(cm_df)
    print(f"\nĐã lưu bảng dò tham số CV tại: {cv_path}")


if __name__ == "__main__":
    main()

