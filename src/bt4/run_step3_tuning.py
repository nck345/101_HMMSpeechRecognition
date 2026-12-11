"""Step 3 script: Speaker-grouped 4-Fold CV ablation/tuning & final Test comparison."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import csv
import logging
import sys
import time
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold

logging.getLogger("hmmlearn").setLevel(logging.ERROR)
logging.getLogger("src.bt4.hmm_model").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bt4.features import extract_features_from_file
from src.bt4.hmm_model import IsolatedWordHMMRecognizer
from src.bt4.labels import CLASS_CODES, VC_LABELS
from src.bt4.run_step2_baseline import load_speaker_split
from src.bt4.visualizer import plot_ablation_chart, plot_baseline_vs_tuned_errors


@dataclass(frozen=True)
class ExperimentConfig:
    exp_id: str
    stage: str
    cmvn: bool
    energy_thresh_ratio: float
    pad_frames: int
    n_states: int | str
    n_mix: int
    min_covar: float
    n_iter: int


def _extract_feature_cache(
    items: list[tuple[str, str, Path]],
    cmvn: bool,
    energy_thresh_ratio: float,
    pad_frames: int,
) -> list[tuple[str, str, Path, np.ndarray]]:
    """Extract 39-dim MFCC features for a list of (speaker, class_code, path)."""
    out: list[tuple[str, str, Path, np.ndarray]] = []
    for spk, code, wav_path in items:
        feats, _ = extract_features_from_file(
            wav_path,
            energy_thresh_ratio=energy_thresh_ratio,
            pad_frames=pad_frames,
            cmvn=cmvn,
        )
        out.append((spk, code, wav_path, feats))
    return out


def _run_single_fold(
    args: tuple[
        str,
        int,
        list[tuple[str, np.ndarray]],
        list[tuple[str, np.ndarray]],
        int | str,
        int,
        float,
        int,
    ],
) -> tuple[str, int, float, float, float]:
    """Worker function to fit and evaluate one CV fold."""
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)
    logging.getLogger("src.bt4.hmm_model").setLevel(logging.ERROR)
    warnings.filterwarnings("ignore")

    exp_id, fold_idx, tr_samples, val_samples, n_states, n_mix, min_covar, n_iter = args

    X_tr_dict: dict[str, list[np.ndarray]] = defaultdict(list)
    for code, feats in tr_samples:
        X_tr_dict[code].append(feats)

    rec = IsolatedWordHMMRecognizer(
        class_codes=CLASS_CODES,
        n_states=n_states,
        n_mix=n_mix,
        covariance_type="diag",
        n_iter=n_iter,
        min_covar=min_covar,
        allow_skip=False,
        random_state=42,
    )
    rec.fit(X_tr_dict)

    top1_hits = 0
    top5_hits = 0
    for true_code, feats in val_samples:
        top5 = rec.predict_topk(feats, k=5)
        if top5[0] == true_code:
            top1_hits += 1
        if true_code in top5:
            top5_hits += 1

    n_val = max(1, len(val_samples))
    return exp_id, fold_idx, 100.0 * top1_hits / n_val, 100.0 * top5_hits / n_val, rec.train_time_sec


def evaluate_stage_cv(
    cfgs_with_feats: list[tuple[ExperimentConfig, list[tuple[str, str, Path, np.ndarray]]]],
    folds: list[tuple[np.ndarray, np.ndarray]],
    executor: ProcessPoolExecutor,
) -> list[dict[str, object]]:
    """Run all (config, fold) tasks for a stage concurrently across 8 workers."""
    tasks = []
    for cfg, cached_train in cfgs_with_feats:
        for fold_idx, (tr_idx, val_idx) in enumerate(folds):
            tr_samples = [(cached_train[i][1], cached_train[i][3]) for i in tr_idx]
            val_samples = [(cached_train[i][1], cached_train[i][3]) for i in val_idx]
            tasks.append(
                (cfg.exp_id, fold_idx, tr_samples, val_samples, cfg.n_states, cfg.n_mix, cfg.min_covar, cfg.n_iter)
            )

    grouped: dict[str, list[tuple[int, float, float, float]]] = defaultdict(list)
    for exp_id, fold_idx, top1, top5, t_sec in executor.map(_run_single_fold, tasks):
        grouped[exp_id].append((fold_idx, top1, top5, t_sec))

    rows: list[dict[str, object]] = []
    for cfg, _ in cfgs_with_feats:
        results = sorted(grouped[cfg.exp_id], key=lambda r: r[0])
        fold_top1 = [r[1] for r in results]
        fold_top5 = [r[2] for r in results]
        total_train_sec = sum(r[3] for r in results)

        row: dict[str, object] = {
            "exp_id": cfg.exp_id,
            "stage": cfg.stage,
            "cmvn": cfg.cmvn,
            "energy_thresh_ratio": cfg.energy_thresh_ratio,
            "pad_frames": cfg.pad_frames,
            "n_states": cfg.n_states,
            "n_mix": cfg.n_mix,
            "min_covar": cfg.min_covar,
            "n_iter": cfg.n_iter,
            "fold1_acc": round(fold_top1[0], 4),
            "fold2_acc": round(fold_top1[1], 4),
            "fold3_acc": round(fold_top1[2], 4),
            "fold4_acc": round(fold_top1[3], 4),
            "mean_cv_top1_acc": round(float(np.mean(fold_top1)), 4),
            "std_cv_top1_acc": round(float(np.std(fold_top1)), 4),
            "mean_cv_top5_acc": round(float(np.mean(fold_top5)), 4),
            "train_time_sec": round(float(total_train_sec), 2),
        }
        print(
            f"  [{cfg.exp_id}] {cfg.stage} | cmvn={cfg.cmvn}, thresh={cfg.energy_thresh_ratio}, "
            f"pad={cfg.pad_frames}, n_states={cfg.n_states}, n_mix={cfg.n_mix}, min_cov={cfg.min_covar} "
            f"-> CV Top1 = {row['mean_cv_top1_acc']:.2f}% ± {row['std_cv_top1_acc']:.2f}% "
            f"| Top5 = {row['mean_cv_top5_acc']:.2f}% ({row['train_time_sec']:.1f}s)",
            flush=True,
        )
        rows.append(row)
    return rows


def _pick_best(rows: list[dict[str, object]]) -> dict[str, object]:
    """Select best experiment row by mean_cv_top1_acc (tie-break: top5, -std)."""
    return max(
        rows,
        key=lambda r: (
            float(r["mean_cv_top1_acc"]),
            float(r["mean_cv_top5_acc"]),
            -float(r["std_cv_top1_acc"]),
        ),
    )


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    train_items, test_items, split_mode = load_speaker_split(data_dir)

    print("=" * 78)
    print("STEP 3: SPEAKER-GROUPED 4-FOLD CV ABLATION & TUNING (CHI TREN TAP TRAIN)")
    print("=" * 78)
    print(f"  Split co dinh: {split_mode} | Train={len(train_items)} files | Test={len(test_items)} files")

    groups = np.array([spk for spk, _, _ in train_items])
    dummy_X = np.zeros((len(train_items), 1))
    dummy_y = np.array([code for _, code, _ in train_items])
    gkf = GroupKFold(n_splits=4)
    folds = list(gkf.split(dummy_X, dummy_y, groups))

    print("\n  Danh sach 4 speakers moi Fold (GroupKFold n_splits=4):")
    for f_idx, (tr_idx, val_idx) in enumerate(folds, start=1):
        tr_spks = sorted(set(groups[tr_idx]))
        val_spks = sorted(set(groups[val_idx]))
        assert set(tr_spks).isdisjoint(set(val_spks))
        print(f"    Fold {f_idx}: Val={val_spks} ({len(val_idx)} files) | Train={len(tr_spks)} speakers ({len(tr_idx)} files)")

    feature_cache: dict[tuple[bool, float, int], list[tuple[str, str, Path, np.ndarray]]] = {}

    def get_train_feats(cmvn: bool, thresh: float, pad: int) -> list[tuple[str, str, Path, np.ndarray]]:
        key = (cmvn, thresh, pad)
        if key not in feature_cache:
            t0 = time.perf_counter()
            feature_cache[key] = _extract_feature_cache(train_items, cmvn, thresh, pad)
            print(f"  [Cache] Extracted Train MFCC (cmvn={cmvn}, thresh={thresh}, pad={pad}) in {time.perf_counter() - t0:.2f}s")
        return feature_cache[key]

    all_rows: list[dict[str, object]] = []

    with ProcessPoolExecutor(max_workers=8) as executor:
        print("\n--- GIAI DOAN 1: CMVN & STE SILENCE TRIMMING ---", flush=True)
        stage1_cfgs = [
            ExperimentConfig("Exp_1.0", "Stage1_Preproc", False, 0.02, 3, 5, 1, 1e-3, 20),
            ExperimentConfig("Exp_1.1", "Stage1_Preproc", True, 0.02, 3, 5, 1, 1e-3, 20),
            ExperimentConfig("Exp_1.2", "Stage1_Preproc", True, 0.01, 4, 5, 1, 1e-3, 20),
            ExperimentConfig("Exp_1.3", "Stage1_Preproc", True, 0.008, 5, 5, 1, 1e-3, 20),
        ]
        stage1_rows = evaluate_stage_cv(
            [(c, get_train_feats(c.cmvn, c.energy_thresh_ratio, c.pad_frames)) for c in stage1_cfgs],
            folds,
            executor,
        )
        all_rows.extend(stage1_rows)
        best_s1 = _pick_best(stage1_rows)
        best_cmvn = bool(best_s1["cmvn"])
        best_thresh = float(best_s1["energy_thresh_ratio"])
        best_pad = int(best_s1["pad_frames"])
        print(f"  => Chot Giai doan 1 ({best_s1['exp_id']}): cmvn={best_cmvn}, thresh={best_thresh}, pad={best_pad}", flush=True)

        print("\n--- GIAI DOAN 2: KHAO SAT SO TRANG THAI HMM (n_states) ---", flush=True)
        pre_feats = get_train_feats(best_cmvn, best_thresh, best_pad)
        stage2_cfgs = [
            ExperimentConfig("Exp_2.1", "Stage2_nStates", best_cmvn, best_thresh, best_pad, 4, 1, 1e-3, 20),
            ExperimentConfig("Exp_2.2", "Stage2_nStates", best_cmvn, best_thresh, best_pad, 5, 1, 1e-3, 20),
            ExperimentConfig("Exp_2.3", "Stage2_nStates", best_cmvn, best_thresh, best_pad, 6, 1, 1e-3, 20),
            ExperimentConfig("Exp_2.4", "Stage2_nStates", best_cmvn, best_thresh, best_pad, 7, 1, 1e-3, 20),
            ExperimentConfig("Exp_2.5", "Stage2_nStates", best_cmvn, best_thresh, best_pad, "adaptive", 1, 1e-3, 20),
        ]
        stage2_rows = evaluate_stage_cv([(c, pre_feats) for c in stage2_cfgs], folds, executor)
        all_rows.extend(stage2_rows)
        best_s2 = _pick_best(stage2_rows)
        best_n_states: int | str = best_s2["n_states"]  # type: ignore[assignment]
        print(f"  => Chot Giai doan 2 ({best_s2['exp_id']}): n_states={best_n_states}", flush=True)

        print("\n--- GIAI DOAN 3: KHAO SAT GMM MIXTURES (n_mix) & REGULARIZATION (min_covar) ---", flush=True)
        stage3_cfgs = []
        s3_idx = 1
        for n_mix in [1, 2, 3]:
            for min_cov in [1e-3, 1e-2]:
                stage3_cfgs.append(
                    ExperimentConfig(
                        f"Exp_3.{s3_idx}",
                        "Stage3_GMM_Reg",
                        best_cmvn,
                        best_thresh,
                        best_pad,
                        best_n_states,
                        n_mix,
                        min_cov,
                        30,
                    )
                )
                s3_idx += 1
        stage3_rows = evaluate_stage_cv([(c, pre_feats) for c in stage3_cfgs], folds, executor)
        all_rows.extend(stage3_rows)

    cv_csv = PROJECT_ROOT / "outputs" / "bt4" / "step3_cv_experiments.csv"
    cv_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "exp_id",
        "stage",
        "cmvn",
        "energy_thresh_ratio",
        "pad_frames",
        "n_states",
        "n_mix",
        "min_covar",
        "n_iter",
        "fold1_acc",
        "fold2_acc",
        "fold3_acc",
        "fold4_acc",
        "mean_cv_top1_acc",
        "std_cv_top1_acc",
        "mean_cv_top5_acc",
        "train_time_sec",
    ]
    with cv_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nDa luu lich su CV tai: {cv_csv}")

    ranked_cv = sorted(
        all_rows,
        key=lambda r: (
            float(r["mean_cv_top1_acc"]),
            float(r["mean_cv_top5_acc"]),
            -float(r["std_cv_top1_acc"]),
        ),
        reverse=True,
    )
    print("\n" + "=" * 78)
    print("TOP 5 CAU HINH TRONG 4-FOLD GROUPKFOLD CV (TAP TRAIN)")
    print("=" * 78)
    for rank, r in enumerate(ranked_cv[:5], start=1):
        print(
            f"  #{rank} {r['exp_id']} ({r['stage']}): Mean CV Top1={r['mean_cv_top1_acc']:.2f}% "
            f"(std={r['std_cv_top1_acc']:.2f}%), Top5={r['mean_cv_top5_acc']:.2f}% | "
            f"cmvn={r['cmvn']}, thresh={r['energy_thresh_ratio']}, pad={r['pad_frames']}, "
            f"n_states={r['n_states']}, n_mix={r['n_mix']}, min_covar={r['min_covar']}, n_iter={r['n_iter']}"
        )

    best_overall = ranked_cv[0]
    best_s3 = _pick_best(stage3_rows)

    # =========================================================================
    # BUOC 3.2: HUAN LUYEN TUNED MODEL TREN 100% TRAIN & DANH GIA 1 LAN TREN TEST
    # =========================================================================
    print("\n" + "=" * 78)
    print("HUAN LUYEN TUNED MODEL TREN 100% TRAIN & CHAM DIEM 1 LAN TREN TEST")
    print("=" * 78)

    opt_cmvn = bool(best_overall["cmvn"])
    opt_thresh = float(best_overall["energy_thresh_ratio"])
    opt_pad = int(best_overall["pad_frames"])
    opt_states: int | str = best_overall["n_states"]  # type: ignore[assignment]
    opt_mix = int(best_overall["n_mix"])
    opt_cov = float(best_overall["min_covar"])
    opt_iter = int(best_overall["n_iter"])

    full_train_feats = get_train_feats(opt_cmvn, opt_thresh, opt_pad)
    X_train_dict: dict[str, list[np.ndarray]] = defaultdict(list)
    for _, code, _, feats in full_train_feats:
        X_train_dict[code].append(feats)

    tuned_rec = IsolatedWordHMMRecognizer(
        class_codes=CLASS_CODES,
        n_states=opt_states,
        n_mix=opt_mix,
        covariance_type="diag",
        n_iter=opt_iter,
        min_covar=opt_cov,
        allow_skip=False,
        random_state=42,
        feature_params={
            "target_sr": 16000,
            "frame_len_ms": 25.0,
            "frame_shift_ms": 10.0,
            "pre_emphasis": 0.97,
            "n_mfcc": 13,
            "n_mels": 26,
            "n_fft": 512,
            "cmvn": opt_cmvn,
            "energy_thresh_ratio": opt_thresh,
            "pad_frames": opt_pad,
        },
    )
    tuned_rec.fit(X_train_dict)

    tuned_model_path = PROJECT_ROOT / "models" / "bt4" / "hmm_tuned_52words.pkl"
    tuned_rec.save(tuned_model_path)
    print(f"  Da luu Tuned Model tai: {tuned_model_path}")
    print(f"  Thoi gian huan luyen Tuned Model (100% Train): {tuned_rec.train_time_sec:.2f}s")

    # Baseline evaluation on Test (from saved baseline model & baseline preprocessing)
    base_model_path = PROJECT_ROOT / "models" / "bt4" / "hmm_baseline_52words.pkl"
    base_rec = IsolatedWordHMMRecognizer.load(base_model_path)
    test_feats_base = _extract_feature_cache(test_items, cmvn=False, energy_thresh_ratio=0.02, pad_frames=3)
    test_feats_tuned = _extract_feature_cache(test_items, cmvn=opt_cmvn, energy_thresh_ratio=opt_thresh, pad_frames=opt_pad)

    y_true: list[str] = []
    y_pred_base: list[str] = []
    y_pred_tuned: list[str] = []
    base_top5_hits = 0
    tuned_top5_hits = 0
    tuned_errors_detail: list[tuple[str, str, str, str, int]] = []

    for (spk, true_code, wav_path, f_base), (_, _, _, f_tuned) in zip(test_feats_base, test_feats_tuned):
        y_true.append(true_code)

        top5_b = base_rec.predict_topk(f_base, k=5)
        y_pred_base.append(top5_b[0])
        if true_code in top5_b:
            base_top5_hits += 1

        scores_t = tuned_rec.score_all(f_tuned)
        ranked_t = [c for c, _ in sorted(scores_t.items(), key=lambda kv: kv[1], reverse=True)]
        pred_t = ranked_t[0]
        y_pred_tuned.append(pred_t)
        if true_code in ranked_t[:5]:
            tuned_top5_hits += 1
        if pred_t != true_code:
            rank_true = ranked_t.index(true_code) + 1
            tuned_errors_detail.append((spk, wav_path.name, true_code, pred_t, rank_true))

    n_test = len(y_true)
    base_correct = sum(yt == yp for yt, yp in zip(y_true, y_pred_base))
    tuned_correct = sum(yt == yp for yt, yp in zip(y_true, y_pred_tuned))

    base_top1 = 100.0 * accuracy_score(y_true, y_pred_base)
    tuned_top1 = 100.0 * accuracy_score(y_true, y_pred_tuned)
    base_top5 = 100.0 * base_top5_hits / n_test
    tuned_top5 = 100.0 * tuned_top5_hits / n_test
    base_f1 = 100.0 * f1_score(y_true, y_pred_base, labels=CLASS_CODES, average="macro", zero_division=0)
    tuned_f1 = 100.0 * f1_score(y_true, y_pred_tuned, labels=CLASS_CODES, average="macro", zero_division=0)

    print("\n  SO SANH TRUC TIEP BASELINE vs TUNED TREN TAP TEST:")
    print(f"    Top-1 Accuracy : Baseline = {base_top1:.2f}% ({base_correct}/{n_test}) -> Tuned = {tuned_top1:.2f}% ({tuned_correct}/{n_test}) | Delta = {tuned_top1 - base_top1:+.2f}%")
    print(f"    Top-5 Accuracy : Baseline = {base_top5:.2f}% ({base_top5_hits}/{n_test}) -> Tuned = {tuned_top5:.2f}% ({tuned_top5_hits}/{n_test}) | Delta = {tuned_top5 - base_top5:+.2f}%")
    print(f"    Macro F1-score : Baseline = {base_f1:.2f}% -> Tuned = {tuned_f1:.2f}% | Delta = {tuned_f1 - base_f1:+.2f}%")
    print(f"    Train time     : Baseline = {base_rec.train_time_sec:.2f}s -> Tuned = {tuned_rec.train_time_sec:.2f}s")

    _, _, f1_base_arr, _ = precision_recall_fscore_support(y_true, y_pred_base, labels=CLASS_CODES, zero_division=0)
    _, _, f1_tuned_arr, _ = precision_recall_fscore_support(y_true, y_pred_tuned, labels=CLASS_CODES, zero_division=0)

    per_word_csv = PROJECT_ROOT / "outputs" / "bt4" / "step3_tuned_per_word.csv"
    improved_words: list[tuple[str, str, float, float, float]] = []

    with per_word_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "class_code",
                "label_vi",
                "test_samples",
                "baseline_acc_pct",
                "tuned_acc_pct",
                "delta_acc_pct",
                "baseline_f1",
                "tuned_f1",
                "tuned_most_confused_with",
            ]
        )
        for idx, code in enumerate(CLASS_CODES):
            b_preds = [yp for yt, yp in zip(y_true, y_pred_base) if yt == code]
            t_preds = [yp for yt, yp in zip(y_true, y_pred_tuned) if yt == code]
            tot = len(b_preds)
            b_acc = 100.0 * sum(1 for yp in b_preds if yp == code) / max(1, tot)
            t_acc = 100.0 * sum(1 for yp in t_preds if yp == code) / max(1, tot)
            delta = t_acc - b_acc
            errs = Counter(yp for yp in t_preds if yp != code)
            if errs:
                ec, ec_cnt = errs.most_common(1)[0]
                confused_str = f"{ec} ({VC_LABELS[ec]}): {ec_cnt}"
            else:
                confused_str = "None"
            writer.writerow(
                [
                    code,
                    VC_LABELS[code],
                    tot,
                    f"{b_acc:.2f}",
                    f"{t_acc:.2f}",
                    f"{delta:+.2f}",
                    f"{f1_base_arr[idx]:.4f}",
                    f"{f1_tuned_arr[idx]:.4f}",
                    confused_str,
                ]
            )
            improved_words.append((code, VC_LABELS[code], b_acc, t_acc, delta))

    print("\n  Top 10 tu cai thien manh nhat (Delta Acc):")
    for c, lbl, b_a, t_a, d_a in sorted(improved_words, key=lambda x: (-x[4], x[0]))[:10]:
        if d_a > 0:
            print(f"    {c} ({lbl}): {b_a:.2f}% -> {t_a:.2f}% ({d_a:+.2f}%)")

    print(f"\n  Danh sach day du cac mau Test con bi Tuned Model doan sai ({len(tuned_errors_detail)} mau):")
    for spk, fname, t_code, p_code, rank_true in tuned_errors_detail:
        rank_str = f"Top-{rank_true}" if rank_true <= 5 else f"Ngoai Top-5 (Hang {rank_true}/52)"
        print(
            f"    [{spk}] {fname} | Thuc te: {t_code} ({VC_LABELS[t_code]}) -> "
            f"Du doan: {p_code} ({VC_LABELS[p_code]}) | Hang nhan thuc trong Top-5: {rank_str}"
        )

    # Milestone ablation chart
    exp_10 = stage1_rows[0]
    exp_11 = stage1_rows[1]
    milestones = [
        {
            "label": "1. Baseline\n(no CMVN, S=5, M=1)",
            "cv_acc": float(exp_10["mean_cv_top1_acc"]),
            "test_acc": base_top1,
        },
        {
            "label": "2. + CMVN\n(thresh=0.02, pad=3)",
            "cv_acc": float(exp_11["mean_cv_top1_acc"]),
            "test_acc": None,
        },
        {
            "label": f"3. + Optimal STE\n(t={best_thresh}, pad={best_pad})",
            "cv_acc": float(best_s1["mean_cv_top1_acc"]),
            "test_acc": None,
        },
        {
            "label": f"4. + Optimal n_states\n(n_states={best_n_states})",
            "cv_acc": float(best_s2["mean_cv_top1_acc"]),
            "test_acc": None,
        },
        {
            "label": f"5. + Optimal GMM\n(M={opt_mix}, cov={opt_cov})",
            "cv_acc": float(best_overall["mean_cv_top1_acc"]),
            "test_acc": tuned_top1,
        },
    ]
    ablation_png = PROJECT_ROOT / "outputs" / "bt4" / "step3_ablation_chart.png"
    plot_ablation_chart(milestones, ablation_png)

    err_cmp_png = PROJECT_ROOT / "outputs" / "bt4" / "step3_baseline_vs_tuned_errors.png"
    plot_baseline_vs_tuned_errors(y_true, y_pred_base, y_pred_tuned, VC_LABELS, err_cmp_png, top_n=12)

    print(f"\nDa xuat day du cac file Step 3:")
    print(f"  - {tuned_model_path}")
    print(f"  - {cv_csv}")
    print(f"  - {per_word_csv}")
    print(f"  - {ablation_png}")
    print(f"  - {err_cmp_png}")


if __name__ == "__main__":
    main()

