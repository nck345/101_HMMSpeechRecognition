import os
import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modules.audio_utils import scan_dataset
from src.modules.feature_fft import build_vowel_templates, VOWELS
from src.modules.classifier import evaluate_dataset


def _resolve_data_dir(name: str) -> str:
    data_dir = PROJECT_ROOT / "data"
    for candidate in (data_dir / name, data_dir / f"{name}_"):
        if candidate.exists():
            return str(candidate)
    return str(data_dir / name)


TRAIN_DIR = _resolve_data_dir("NguyenAmHuanLuyen-16k")
TEST_DIR = _resolve_data_dir("NguyenAmKiemThu-16k")
RESULTS_DIR = str(PROJECT_ROOT / "results")

N_FFT_LIST = [512, 1024, 2048]
SEG_PARAMS = {
    "frame_len_ms": 25,
    "frame_shift_ms": 10,
    "threshold_ratio": 0.05,
}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_records = scan_dataset(TRAIN_DIR)
    test_records = scan_dataset(TEST_DIR)
    print(f"Loaded Train: {len(train_records)} files | Test: {len(test_records)} files\n")

    summary_rows = []
    best_acc = -1.0
    best_n_fft = None
    best_df = None
    best_cm = None

    for n_fft in N_FFT_LIST:
        templates = build_vowel_templates(train_records, n_fft, SEG_PARAMS)
        acc, results_df, cm = evaluate_dataset(test_records, templates, n_fft, SEG_PARAMS)

        correct_cnt = int(results_df["is_correct"].sum())
        total_cnt = len(results_df)
        summary_rows.append(
            {
                "N_FFT": n_fft,
                "Correct": correct_cnt,
                "Total": total_cnt,
                "Accuracy (%)": round(acc, 2),
            }
        )

        if acc > best_acc:
            best_acc = acc
            best_n_fft = n_fft
            best_df = results_df
            best_cm = cm

    summary_df = pd.DataFrame(summary_rows)
    print("=== BẢNG ĐỘ CHÍNH XÁC THEO N_FFT ===")
    print(summary_df.to_string(index=False))

    cm_df = pd.DataFrame(
        best_cm,
        index=[f"True /{v}/" for v in VOWELS],
        columns=[f"Pred /{v}/" for v in VOWELS],
    )
    print(f"\n=== CONFUSION MATRIX (N_FFT = {best_n_fft}, Accuracy = {best_acc:.2f}%) ===")
    print(cm_df)

    summary_path = os.path.join(RESULTS_DIR, "step3_accuracy_summary.csv")
    best_pred_path = os.path.join(RESULTS_DIR, "step3_predictions_best.csv")

    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    best_df.to_csv(best_pred_path, index=False, encoding="utf-8-sig")
    print(f"\nĐã lưu kết quả vào:\n- {summary_path}\n- {best_pred_path}")


if __name__ == "__main__":
    main()

