"""Step 2 script: train and evaluate the default Left-Right Baseline HMM (52 words)."""

from __future__ import annotations

import csv
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bt4.features import extract_features_from_file, load_audio, trim_silence_ste
from src.bt4.hmm_model import IsolatedWordHMMRecognizer
from src.bt4.labels import CLASS_CODES, VC_LABELS, filename_to_class_code
from src.bt4.visualizer import (
    plot_confusion_matrix_52,
    plot_top_confusions,
    plot_viterbi_segmentation,
)

TRAIN_SPEAKERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P"]
TEST_SPEAKERS = ["Q", "R", "S", "T"]


def load_speaker_split(data_dir: Path) -> tuple[list[tuple[str, str, Path]], list[tuple[str, str, Path]], str]:
    """Build speaker-independent train/test file lists."""
    train_root = data_dir / "train"
    test_root = data_dir / "test"

    if test_root.exists() and any(test_root.iterdir()):
        split_mode = "data/train vs data/test"
        train_items = _collect_from_root(train_root)
        test_items = _collect_from_root(test_root)
        return train_items, test_items, split_mode

    split_mode = "Speaker-Independent 80/20 (Train: A..P [16], Test: Q..T [4])"
    train_items: list[tuple[str, str, Path]] = []
    test_items: list[tuple[str, str, Path]] = []
    for spk in TRAIN_SPEAKERS:
        train_items.extend(_collect_speaker(train_root / spk, spk))
    for spk in TEST_SPEAKERS:
        test_items.extend(_collect_speaker(train_root / spk, spk))
    return train_items, test_items, split_mode


def _collect_speaker(spk_dir: Path, spk_name: str) -> list[tuple[str, str, Path]]:
    items: list[tuple[str, str, Path]] = []
    for wav_path in sorted(spk_dir.glob("*.wav")):
        code = filename_to_class_code(wav_path)
        items.append((spk_name, code, wav_path))
    return items


def _collect_from_root(root: Path) -> list[tuple[str, str, Path]]:
    items: list[tuple[str, str, Path]] = []
    for spk_dir in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name):
        items.extend(_collect_speaker(spk_dir, spk_dir.name))
    return items


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    train_items, test_items, split_mode = load_speaker_split(data_dir)

    train_spks = sorted({spk for spk, _, _ in train_items})
    test_spks = sorted({spk for spk, _, _ in test_items})
    assert set(train_spks).isdisjoint(set(test_spks)), "Speaker leakage detected!"

    print("=" * 72)
    print("CHIA TAP TRAIN / TEST (SPEAKER-INDEPENDENT)")
    print("=" * 72)
    print(f"  Che do chia: {split_mode}")
    print(f"  Train: {len(train_spks)} speakers {train_spks} -> {len(train_items)} files")
    print(f"  Test : {len(test_spks)} speakers {test_spks} -> {len(test_items)} files")

    t_feat0 = time.perf_counter()
    X_train_dict: dict[str, list[np.ndarray]] = defaultdict(list)
    for _, code, wav_path in train_items:
        feats, _ = extract_features_from_file(wav_path, cmvn=False)
        X_train_dict[code].append(feats)

    test_samples: list[tuple[str, str, Path, np.ndarray]] = []
    for spk, code, wav_path in test_items:
        feats, _ = extract_features_from_file(wav_path, cmvn=False)
        test_samples.append((spk, code, wav_path, feats))
    feat_time_sec = time.perf_counter() - t_feat0
    print(f"\nThoi gian trich xuat dac trung MFCC 39 chieu (Train+Test): {feat_time_sec:.2f}s")

    recognizer = IsolatedWordHMMRecognizer(
        class_codes=CLASS_CODES,
        n_states=5,
        n_mix=1,
        covariance_type="diag",
        n_iter=20,
        min_covar=1e-3,
        allow_skip=False,
        random_state=42,
    )
    recognizer.fit(X_train_dict)

    model_path = PROJECT_ROOT / "models" / "bt4" / "hmm_baseline_52words.pkl"
    recognizer.save(model_path)
    print(f"Thoi gian huan luyen 52 mo hinh Baseline HMM: {recognizer.train_time_sec:.2f}s")
    print(f"Da luu model tai: {model_path}")

    y_true: list[str] = []
    y_pred: list[str] = []
    top5_hits = 0
    for _, true_code, _, feats in test_samples:
        top5 = recognizer.predict_topk(feats, k=5)
        y_true.append(true_code)
        y_pred.append(top5[0])
        if true_code in top5:
            top5_hits += 1

    n_test = len(y_true)
    n_correct = int(sum(yt == yp for yt, yp in zip(y_true, y_pred)))
    top1_acc = 100.0 * accuracy_score(y_true, y_pred)
    top5_acc = 100.0 * top5_hits / n_test
    macro_f1 = 100.0 * f1_score(y_true, y_pred, labels=CLASS_CODES, average="macro", zero_division=0)

    print("\n" + "=" * 72)
    print("KET QUA DANH GIA BASELINE HMM TREN TAP TEST")
    print("=" * 72)
    print(f"  Top-1 Accuracy : {top1_acc:.2f}% ({n_correct}/{n_test})")
    print(f"  Top-5 Accuracy : {top5_acc:.2f}% ({top5_hits}/{n_test})")
    print(f"  Macro F1-score : {macro_f1:.2f}%")

    prec, rec, f1_arr, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_CODES, zero_division=0
    )

    per_word_csv = PROJECT_ROOT / "outputs" / "bt4" / "step2_baseline_per_word.csv"
    per_word_csv.parent.mkdir(parents=True, exist_ok=True)
    word_rows: list[tuple[str, str, int, int, float]] = []

    with per_word_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "class_code",
                "label_vi",
                "test_samples",
                "correct",
                "accuracy_pct",
                "precision",
                "recall",
                "f1_score",
                "most_confused_with",
            ]
        )
        for idx, code in enumerate(CLASS_CODES):
            preds_for_code = [yp for yt, yp in zip(y_true, y_pred) if yt == code]
            correct_cnt = sum(1 for yp in preds_for_code if yp == code)
            total_cnt = len(preds_for_code)
            acc_word = 100.0 * correct_cnt / max(1, total_cnt)
            errs = Counter(yp for yp in preds_for_code if yp != code)
            if errs:
                top_err_code, top_err_cnt = errs.most_common(1)[0]
                confused_str = f"{top_err_code} ({VC_LABELS[top_err_code]}): {top_err_cnt}"
            else:
                confused_str = "None"
            writer.writerow(
                [
                    code,
                    VC_LABELS[code],
                    total_cnt,
                    correct_cnt,
                    f"{acc_word:.2f}",
                    f"{prec[idx]:.4f}",
                    f"{rec[idx]:.4f}",
                    f"{f1_arr[idx]:.4f}",
                    confused_str,
                ]
            )
            word_rows.append((code, VC_LABELS[code], total_cnt, correct_cnt, acc_word))

    sorted_best = sorted(word_rows, key=lambda r: (-r[4], r[0]))[:5]
    sorted_worst = sorted(word_rows, key=lambda r: (r[4], r[0]))[:5]
    print("\n  Top 5 tu dat do chinh xac cao nhat:")
    for c, lbl, tot, cor, acc in sorted_best:
        print(f"    {c} ({lbl}): {acc:.2f}% ({cor}/{tot})")
    print("  Top 5 tu dat do chinh xac thap nhat:")
    for c, lbl, tot, cor, acc in sorted_worst:
        print(f"    {c} ({lbl}): {acc:.2f}% ({cor}/{tot})")

    cm_path = PROJECT_ROOT / "outputs" / "bt4" / "step2_baseline_cm_52x52.png"
    plot_confusion_matrix_52(y_true, y_pred, CLASS_CODES, cm_path)

    err_path = PROJECT_ROOT / "outputs" / "bt4" / "step2_baseline_top_errors.png"
    top_confusions = plot_top_confusions(y_true, y_pred, CLASS_CODES, VC_LABELS, err_path, top_n=15)

    print("\n  Top 15 cap tu bi nham lan nhieu nhat:")
    for rank, (t_code, p_code, cnt, pct) in enumerate(top_confusions, start=1):
        print(
            f"    {rank:2d}. {t_code} ({VC_LABELS[t_code]}) -> "
            f"{p_code} ({VC_LABELS[p_code]}): {cnt} lan ({pct:.1f}%)"
        )

    # Plot Viterbi segmentation on a multi-syllable/distinctive test sample (VC052 "Thổ địa", speaker Q)
    viterbi_target = next(
        ((spk, code, wp, fts) for spk, code, wp, fts in test_samples if code == "VC052" and spk == "Q"),
        test_samples[0],
    )
    v_spk, v_code, v_path, v_feats = viterbi_target
    v_sig, v_sr = load_audio(v_path, target_sr=16000)
    _, start_s, end_s = trim_silence_ste(v_sig, v_sr, return_bounds=True)
    _, state_seq = recognizer.decode_viterbi(v_feats, v_code)
    vit_path = PROJECT_ROOT / "outputs" / "bt4" / "step2_viterbi_segmentation.png"
    plot_viterbi_segmentation(
        signal=v_sig,
        sr=v_sr,
        trim_bounds=(start_s, end_s),
        state_seq=state_seq,
        frame_shift_ms=10.0,
        word_code=v_code,
        word_label=f"{VC_LABELS[v_code]} - Speaker {v_spk}",
        output_path=vit_path,
    )
    print(f"\nDa xuat day du cac file ket qua tai outputs/bt4/ va models/bt4/.")


if __name__ == "__main__":
    main()

