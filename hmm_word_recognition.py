import argparse
import csv
import json
import math
import pickle
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import librosa
import matplotlib
import numpy as np
from hmmlearn.hmm import GMMHMM
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
LABELS_PATH = ROOT / "word_labels.csv"
DEFAULT_TRAIN_DIR = ROOT / "train"
DEFAULT_TEST_DIR = ROOT / "test"
DEFAULT_OUTPUT_DIR = ROOT / "outputs"
SAMPLE_RATE = 16000
FRAME_MS = 25.0
HOP_MS = 10.0
N_MFCC = 39
STATE_VALUES = (3, 4, 5, 6, 7)
MIX_VALUES = (1, 2, 3)
VAD_THRESHOLD = 0.05
DEFAULT_MAX_ITER = 30


def load_labels(path: Path = LABELS_PATH) -> List[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        labels = list(csv.DictReader(file))
    for row in labels:
        row["word_index"] = int(row["word_index"])
    labels.sort(key=lambda row: row["word_index"])
    if len(labels) != 52 or [row["word_index"] for row in labels] != list(range(1, 53)):
        raise ValueError(f"Expected exactly 52 ordered word labels in {path}")
    if len({row["word_id"] for row in labels}) != len(labels):
        raise ValueError(f"Word IDs are not unique in {path}")
    return labels


def word_index_from_filename(filename: str) -> int:
    match = re.search(r"(\d{1,2})$", Path(filename).stem)
    if match is None:
        raise ValueError(f"Cannot read the word number from filename: {filename}")
    index = int(match.group(1))
    if not 1 <= index <= 52:
        raise ValueError(f"Word number must be between 01 and 52: {filename}")
    return index


def load_records(split_dir: Path, labels: Sequence[dict]) -> List[dict]:
    split_dir = Path(split_dir)
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Audio split folder does not exist: {split_dir}")

    by_index = {row["word_index"]: row for row in labels}
    files = sorted(path for path in split_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".wav")
    if not files:
        raise FileNotFoundError(f"No WAV files found under {split_dir}")

    records = []
    seen = set()
    speaker_words: Dict[str, set] = {}
    for path in files:
        index = word_index_from_filename(path.name)
        label = by_index[index]
        speaker = path.parent.name
        key = (speaker, index)
        if key in seen:
            raise ValueError(f"Duplicate word {index:02d} for speaker {speaker} in {split_dir}")
        seen.add(key)
        speaker_words.setdefault(speaker, set()).add(index)
        records.append({
            "speaker": speaker,
            "word_index": index,
            "word_id": label["word_id"],
            "word": label["word"],
            "wav_path": path,
        })

    expected = set(by_index)
    incomplete = {
        speaker: sorted(expected - indices)
        for speaker, indices in speaker_words.items()
        if indices != expected
    }
    if incomplete:
        examples = "; ".join(
            f"{speaker}: missing {missing[:5]}"
            for speaker, missing in list(sorted(incomplete.items()))[:5]
        )
        raise ValueError(
            f"Each speaker must have one WAV for all 52 words under {split_dir}; {examples}"
        )
    return records


def load_audio(path: Path) -> Tuple[int, np.ndarray]:
    sample_rate, data = wavfile.read(str(path))
    if data.size == 0:
        raise ValueError(f"Empty WAV file: {path}")
    original_dtype = data.dtype
    if data.ndim == 2:
        data = np.mean(data.astype(np.float64), axis=1)
    else:
        data = data.astype(np.float64)

    if np.issubdtype(original_dtype, np.integer):
        info = np.iinfo(original_dtype)
        midpoint = (info.max + info.min + 1) / 2.0
        scale = (info.max - info.min + 1) / 2.0
        data = (data - midpoint) / scale
    if not np.all(np.isfinite(data)):
        raise ValueError(f"WAV contains non-finite samples: {path}")
    data -= float(np.mean(data))

    if sample_rate != SAMPLE_RATE:
        divisor = math.gcd(int(sample_rate), SAMPLE_RATE)
        data = resample_poly(data, SAMPLE_RATE // divisor, sample_rate // divisor)
        sample_rate = SAMPLE_RATE
    return int(sample_rate), np.asarray(data, dtype=np.float64)


def frame_rms(signal: np.ndarray, sample_rate: int) -> Tuple[np.ndarray, int, int]:
    frame_length = max(1, int(round(sample_rate * FRAME_MS / 1000.0)))
    hop_length = max(1, int(round(sample_rate * HOP_MS / 1000.0)))
    if signal.size < frame_length:
        signal = np.pad(signal, (0, frame_length - signal.size))
    frames = np.lib.stride_tricks.sliding_window_view(signal, frame_length)[::hop_length]
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    return rms, frame_length, hop_length


def trim_word(signal: np.ndarray, sample_rate: int) -> dict:
    rms, frame_length, hop_length = frame_rms(signal, sample_rate)
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak <= 1e-8:
        raise ValueError("Cannot find speech in a silent or near-silent recording")
    active = rms >= max(peak * VAD_THRESHOLD, 1e-6)
    indices = np.flatnonzero(active)
    if indices.size == 0:
        raise ValueError("No active speech frames found")

    start_frame = max(0, int(indices[0]) - 1)
    end_frame = min(len(rms), int(indices[-1]) + 2)
    start_sample = start_frame * hop_length
    end_sample = min(signal.size, (end_frame - 1) * hop_length + frame_length)
    if end_sample <= start_sample:
        raise ValueError("Silence trimming produced an empty speech segment")
    return {
        "signal": signal[start_sample:end_sample],
        "start_sample": start_sample,
        "end_sample": end_sample,
        "rms": rms,
        "active": active,
        "frame_length": frame_length,
        "hop_length": hop_length,
    }


def extract_features(path: Path) -> Tuple[np.ndarray, Tuple[float, float]]:
    sample_rate, signal = load_audio(path)
    segment = trim_word(signal, sample_rate)["signal"]
    frame_length = int(round(sample_rate * FRAME_MS / 1000.0))
    hop_length = int(round(sample_rate * HOP_MS / 1000.0))
    mfcc = librosa.feature.mfcc(
        y=segment,
        sr=sample_rate,
        n_mfcc=13,
        n_fft=512,
        win_length=frame_length,
        hop_length=hop_length,
        center=True,
    )
    static = mfcc[:13]

    plot_pair = (float(np.mean(static[0])), float(np.mean(static[1])))
    static -= np.mean(static, axis=1, keepdims=True)
    delta = librosa.feature.delta(static, order=1, axis=1, mode="nearest")
    delta2 = librosa.feature.delta(static, order=2, axis=1, mode="nearest")
    sequence = np.concatenate((static, delta, delta2), axis=0).T
    if sequence.shape[1] != N_MFCC or not np.all(np.isfinite(sequence)):
        raise ValueError(f"Expected finite 39-dimensional MFCC features for {path}")
    return sequence.astype(np.float64), plot_pair


def prepare_records(records: List[dict]) -> None:
    for index, record in enumerate(records, start=1):
        record["_sequence"], pair = extract_features(record["wav_path"])
        record["_plot_c1"], record["_plot_c2"] = pair
        if index % 100 == 0 or index == len(records):
            print(f"Extracted MFCC: {index}/{len(records)}")


def make_left_right_model(
    n_states: int,
    n_mixes: int,
    random_state: int,
    n_iter: int,
) -> GMMHMM:
    allowed = np.zeros((n_states, n_states), dtype=bool)
    for state in range(n_states):
        allowed[state, state] = True
        if state + 1 < n_states:
            allowed[state, state + 1] = True

    transition_prior = np.zeros((n_states, n_states), dtype=np.float64)
    transition_prior[allowed] = 1.1
    transition = np.zeros((n_states, n_states), dtype=np.float64)
    for state in range(n_states - 1):
        transition[state, state] = 0.6
        transition[state, state + 1] = 0.4
    transition[-1, -1] = 1.0

    model = GMMHMM(
        n_components=n_states,
        n_mix=n_mixes,
        covariance_type="diag",
        min_covar=1e-3,
        n_iter=n_iter,
        tol=1e-2,
        random_state=random_state,
        params="tmcw",
        init_params="mcw",
        transmat_prior=transition_prior,
        weights_prior=1.1,
        means_weight=1.0,
        covars_prior=0.01,
        covars_weight=1.0,
        verbose=False,
    )
    model.startprob_ = np.eye(1, n_states, 0, dtype=np.float64).ravel()
    model.transmat_ = transition
    return model


def train_models(
    records: Sequence[dict],
    n_states: int,
    n_mixes: int,
    n_iter: int,
    seed: int,
) -> Tuple[Dict[str, GMMHMM], StandardScaler]:
    scaler = StandardScaler()
    scaler.fit(np.concatenate([record["_sequence"] for record in records], axis=0))
    models = {}
    labels = sorted({record["word_id"] for record in records})
    for word_number, word_id in enumerate(labels):
        sequences = [
            scaler.transform(record["_sequence"])
            for record in records
            if record["word_id"] == word_id
        ]
        if not sequences:
            raise ValueError(f"No training sequences found for {word_id}")
        if min(len(sequence) for sequence in sequences) < n_states:
            raise ValueError(f"Some {word_id} sequences are shorter than n_states={n_states}")
        model = make_left_right_model(
            n_states=n_states,
            n_mixes=n_mixes,
            random_state=seed + word_number,
            n_iter=n_iter,
        )
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            model.fit(
                np.concatenate(sequences, axis=0),
                lengths=[len(sequence) for sequence in sequences],
            )
        parameters = (
            model.startprob_,
            model.transmat_,
            model.weights_,
            model.means_,
            model.covars_,
        )
        if not all(np.all(np.isfinite(parameter)) for parameter in parameters):
            raise FloatingPointError(f"Non-finite GMM-HMM parameters for {word_id}")
        if not np.allclose(model.transmat_.sum(axis=1), 1.0):
            raise FloatingPointError(f"Invalid transition probabilities for {word_id}")
        if np.any(model.weights_ < 0.0) or not np.allclose(model.weights_.sum(axis=1), 1.0):
            raise FloatingPointError(f"Invalid Gaussian mixture weights for {word_id}")
        if np.any(model.covars_ <= 0.0):
            raise FloatingPointError(f"Non-positive diagonal covariance for {word_id}")
        models[word_id] = model
    return models, scaler


def score_models(models: Dict[str, GMMHMM], sequence: np.ndarray) -> Tuple[str, Dict[str, float]]:
    scores = {word_id: float(model.score(sequence)) for word_id, model in models.items()}
    if not scores or not all(np.isfinite(score) for score in scores.values()):
        raise FloatingPointError("HMM scoring returned an empty or non-finite score set")
    return max(scores, key=scores.get), scores


def cross_validate(
    records: Sequence[dict],
    labels: Sequence[dict],
    folds: int,
    n_iter: int,
) -> Tuple[List[dict], Dict[Tuple[int, int], List[dict]]]:
    speakers = sorted({record["speaker"] for record in records})
    if not 2 <= folds <= len(speakers):
        raise ValueError(f"cv-folds must be between 2 and {len(speakers)}")

    splitter = GroupKFold(n_splits=folds)
    groups = np.asarray([record["speaker"] for record in records])
    dummy = np.zeros(len(records))
    splits = list(splitter.split(dummy, groups=groups))
    summaries = []
    predictions_by_config = {}

    for n_states in STATE_VALUES:
        for n_mixes in MIX_VALUES:
            fold_accuracies = []
            oof = [None] * len(records)
            for fold_number, (train_indices, valid_indices) in enumerate(splits, start=1):
                train_records = [records[index] for index in train_indices]
                valid_records = [records[index] for index in valid_indices]
                models, scaler = train_models(
                    train_records,
                    n_states,
                    n_mixes,
                    n_iter,
                    seed=4200 + fold_number * 100 + n_states * 10 + n_mixes,
                )
                correct = 0
                for index in valid_indices:
                    record = records[index]
                    scaled_sequence = scaler.transform(record["_sequence"])
                    predicted, scores = score_models(models, scaled_sequence)
                    correct += int(predicted == record["word_id"])
                    oof[index] = {
                        "fold": fold_number,
                        "predicted_word_id": predicted,
                        "score": scores[predicted],
                    }
                fold_accuracy = 100.0 * correct / len(valid_indices)
                fold_accuracies.append(fold_accuracy)
                print(
                    f"CV states={n_states}, mixes={n_mixes}, "
                    f"fold={fold_number}/{folds}: {fold_accuracy:.2f}%"
                )

            if any(row is None for row in oof):
                raise RuntimeError("Cross-validation did not generate an out-of-fold prediction for every file")
            correct_total = sum(
                row["predicted_word_id"] == record["word_id"]
                for row, record in zip(oof, records)
            )
            total = len(records)
            accuracy = 100.0 * correct_total / total
            summaries.append({
                "n_mfcc": N_MFCC,
                "n_states": n_states,
                "n_mixes": n_mixes,
                "folds": folds,
                "correct": int(correct_total),
                "total": total,
                "accuracy_percent": accuracy,
                "mean_fold_accuracy_percent": float(np.mean(fold_accuracies)),
                "std_fold_accuracy_percent": float(np.std(fold_accuracies)),
            })
            predictions_by_config[(n_states, n_mixes)] = [
                {
                    "fold": row["fold"],
                    "speaker": record["speaker"],
                    "file": record["wav_path"].name,
                    "true_word_id": record["word_id"],
                    "true_word": record["word"],
                    "predicted_word_id": row["predicted_word_id"],
                    "predicted_word": next(
                        label["word"]
                        for label in labels
                        if label["word_id"] == row["predicted_word_id"]
                    ),
                    "winning_log_likelihood": row["score"],
                    "correct": int(row["predicted_word_id"] == record["word_id"]),
                }
                for row, record in zip(oof, records)
            ]
            print(
                f"CV summary states={n_states}, mixes={n_mixes}: "
                f"{correct_total}/{total} ({accuracy:.2f}%)"
            )
    return summaries, predictions_by_config


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def confusion_matrix(
    truth: Sequence[str],
    predicted: Sequence[str],
    labels: Sequence[dict],
) -> np.ndarray:
    indices = {row["word_id"]: index for index, row in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for actual, guess in zip(truth, predicted):
        matrix[indices[actual], indices[guess]] += 1
    return matrix


def save_confusion_csv(path: Path, matrix: np.ndarray, labels: Sequence[dict]) -> None:
    header = ["true_word_id", "true_word"] + [row["word_id"] for row in labels]
    rows = []
    for index, label in enumerate(labels):
        row = {"true_word_id": label["word_id"], "true_word": label["word"]}
        row.update({
            labels[column]["word_id"]: int(matrix[index, column])
            for column in range(len(labels))
        })
        rows.append(row)
    write_csv(path, header, rows)


def plot_accuracy(summaries: Sequence[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for n_mixes in MIX_VALUES:
        values = sorted(
            (row for row in summaries if row["n_mixes"] == n_mixes),
            key=lambda row: row["n_states"],
        )
        ax.plot(
            [row["n_states"] for row in values],
            [row["accuracy_percent"] for row in values],
            marker="o",
            label=f"nMixes={n_mixes}",
        )
    ax.set(
        title="BT4 - Speaker-independent validation accuracy",
        xlabel="Number of HMM states",
        ylabel="Out-of-fold accuracy (%)",
        xticks=STATE_VALUES,
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_pipeline(path: Path) -> None:
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    fig, ax = plt.subplots(figsize=(20, 12))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 12)
    ax.axis("off")

    def add_box(
        x: float,
        y: float,
        width: float,
        height: float,
        title: str,
        detail: str,
        color: str,
        detail_size: float = 7.5,
    ) -> None:
        ax.add_patch(FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.04",
            facecolor=color,
            edgecolor="#375a7f",
            linewidth=1.2,
        ))
        ax.text(
            x + width / 2,
            y + height - 0.25,
            title,
            ha="center",
            va="top",
            fontsize=8.5,
            fontweight="bold",
        )
        ax.text(
            x + width / 2,
            y + height / 2 - 0.12,
            detail,
            ha="center",
            va="center",
            fontsize=detail_size,
            linespacing=1.2,
        )

    def add_arrow(start: Tuple[float, float], end: Tuple[float, float]) -> None:
        ax.add_patch(FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.1,
            color="#4b5563",
        ))

    ax.text(
        10,
        11.8,
        "PIPELINE CHI TIẾT BT4 — HÌNH DẠNG DỮ LIỆU QUA TỪNG BƯỚC",
        ha="center",
        va="center",
        fontsize=15,
        fontweight="bold",
    )
    ax.text(
        0.25,
        11.15,
        "A. MỘT FILE WAV → MỘT CHUỖI MFCC",
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#234a73",
    )
    feature_steps = [
        ("1. Đọc WAV", "PCM [N0] hoặc\n[N0, số kênh]\ntần số lấy mẫu gốc", "#e8f1fb"),
        ("2. Giải mã / resample", "mono float64 [N]\ntrừ DC, 16 kHz\nN đổi nếu resample", "#e8f1fb"),
        ("3. VAD và cắt lặng", "RMS [R], frame 400 mẫu\nhop 160 mẫu\nđoạn từ [Ns] mẫu", "#e8f1fb"),
        ("4. Đặc trưng tĩnh", "MFCC C0–C12\nvector tĩnh [T,13]", "#e8f1fb"),
        ("5. Đặc trưng động", "delta [T,13]\ndelta-delta [T,13]\nstatic trừ trung bình", "#e8f1fb"),
        ("6. Chuỗi đặc trưng", "X [T,39]\n13 + 13 + 13\nT thay đổi theo file", "#dceeff"),
    ]
    feature_x = [0.2, 3.5, 6.8, 10.1, 13.4, 16.7]
    feature_y = 9.45
    feature_width = 3.05
    feature_height = 1.45
    for x, (title, detail, color) in zip(feature_x, feature_steps):
        add_box(x, feature_y, feature_width, feature_height, title, detail, color)
    for index in range(len(feature_x) - 1):
        add_arrow(
            (feature_x[index] + feature_width + 0.02, feature_y + feature_height / 2),
            (feature_x[index + 1] - 0.04, feature_y + feature_height / 2),
        )
    ax.text(
        10,
        9.1,
        "Measured example: train/A/A01.wav → raw 27,640 samples → trimmed 5,840 samples → feature matrix [37, 39]",
        ha="center",
        va="center",
        fontsize=8,
        color="#374151",
    )

    ax.text(
        0.25,
        8.55,
        "B. CROSS-VALIDATION THEO SPEAKER VÀ CHỌN MÔ HÌNH",
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#234a73",
    )
    ax.text(
        10,
        8.2,
        "Train: 20 speaker × 52 từ = 1.040 WAV  |  Mỗi fold: 16 speaker / 832 WAV train + 4 speaker chưa thấy / 208 WAV validation",
        ha="center",
        va="center",
        fontsize=8,
    )
    train_steps = [
        ("1. Fit scaler của fold", "Fit trên frame train\n39 chiều; X_i giữ [T_i,39]\nkhông đổi số frame", "#e8f5e9"),
        ("2. Gom theo từ", "Mỗi từ: 16 chuỗi\n[T_i,39]; nối [ΣT_i,39]\nlengths giữ ranh giới", "#e8f5e9"),
        ("3. Khởi tạo HMM", "52 mô hình/cấu hình\nmỗi mô hình ứng với 1 từ\ntrái-phải, S state", "#e8f5e9"),
        ("4. Baum–Welch / EM", "E: ước lượng state/mixture\nM: cập nhật chuyển tiếp,\nweights, mean, variance", "#e8f5e9"),
        ("5. Tham số phát xạ", "M mixtures/state\nweights [S,M]\nmeans/covars [S,M,39]", "#e8f5e9"),
    ]
    train_x = [0.25, 4.2, 8.15, 12.1, 16.05]
    train_y = 6.25
    train_width = 3.7
    train_height = 1.45
    for x, (title, detail, color) in zip(train_x, train_steps):
        add_box(x, train_y, train_width, train_height, title, detail, color, detail_size=7.2)
    for index in range(len(train_x) - 1):
        add_arrow(
            (train_x[index] + train_width + 0.02, train_y + train_height / 2),
            (train_x[index + 1] - 0.04, train_y + train_height / 2),
        )
    ax.text(
        10,
        6.02,
        "15 cấu hình (nStates=3…7, nMixes=1…3) × 5 folds; mỗi lượt fit 52 HMM, tối đa 30 vòng EM",
        ha="center",
        va="center",
        fontsize=7.8,
        color="#374151",
    )
    valid_steps = [
        ("Dữ liệu validation", "208 WAV của 4 speaker\nmỗi file X [T_i,39]\ndùng scaler của fold", "#fff4df"),
        ("Chấm 52 mô hình", "một file → 52 log-likelihood\nvector điểm [52]\ndự đoán argmax(score)", "#fff4df"),
        ("Gộp 5 fold", "1.040 dự đoán out-of-fold\ncao nhất: S=6, M=3\n799/1.040 = 76,83%", "#ffebc2"),
    ]
    valid_x = [0.65, 7.05, 13.45]
    valid_y = 3.9
    valid_width = 5.9
    valid_height = 1.45
    for x, (title, detail, color) in zip(valid_x, valid_steps):
        add_box(x, valid_y, valid_width, valid_height, title, detail, color, detail_size=8)
    add_arrow((valid_x[0] + valid_width + 0.04, valid_y + valid_height / 2),
              (valid_x[1] - 0.04, valid_y + valid_height / 2))
    add_arrow((valid_x[1] + valid_width + 0.04, valid_y + valid_height / 2),
              (valid_x[2] - 0.04, valid_y + valid_height / 2))
    add_arrow((17.9, train_y), (10.0, valid_y + valid_height))
    final_steps = [
        ("6. Train lại sau khi chọn CV", "Chọn S=6, M=3; fit scaler trên train.\nMỗi HMM dùng 20 chuỗi của từ đó.\nLưu 52 mô hình + scaler chung.", "#eee8fa"),
        ("7. Khi có test chính thức", "X_test [T,39] → 52 điểm → nhãn từ\nViterbi của mô hình thắng → state [T]\nXuất dự đoán và confusion matrix.", "#f1ebfa"),
    ]
    final_x = [1.1, 10.5]
    final_y = 1.45
    final_width = 8.4
    final_height = 1.55
    for x, (title, detail, color) in zip(final_x, final_steps):
        add_box(x, final_y, final_width, final_height, title, detail, color, detail_size=8)
    add_arrow((final_x[0] + final_width + 0.05, final_y + final_height / 2),
              (final_x[1] - 0.05, final_y + final_height / 2))
    ax.text(
        10,
        3.35,
        "Sau khi chọn cấu hình tốt nhất bằng CV, mới train lại trên toàn bộ train",
        ha="center",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="#5b3f84",
    )

    ax.text(
        10,
        0.7,
        "Ký hiệu: N/Ns = sample âm thanh; R = frame RMS; T/Ti = frame MFCC; 39 cột = tĩnh + delta + delta-delta; T thay đổi theo độ dài từ.",
        ha="center",
        va="center",
        fontsize=8,
        color="#374151",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=210, bbox_inches="tight")
    plt.close(fig)


def plot_hmm_topology(n_states: int, n_mixes: int, path: Path) -> None:
    from matplotlib.patches import Circle, FancyArrowPatch

    fig, ax = plt.subplots(figsize=(12, 4))
    positions = [(index + 1, 0.5) for index in range(n_states)]
    for index, (x, y) in enumerate(positions):
        ax.add_patch(Circle((x, y), 0.28, facecolor="#e8f1fb", edgecolor="#375a7f", linewidth=1.5))
        ax.text(x, y + 0.05, f"State {index + 1}", ha="center", va="center", fontsize=10)
        ax.text(x, y - 0.10, f"{n_mixes} diagonal Gaussians", ha="center", va="center", fontsize=7)
        ax.add_patch(FancyArrowPatch(
            (x - 0.16, y + 0.22),
            (x + 0.16, y + 0.22),
            connectionstyle="arc3,rad=-1.8",
            arrowstyle="-|>",
            mutation_scale=11,
            color="#2b7a3d",
        ))
        ax.text(x, 0.92, r"$a_{%d,%d}$" % (index + 1, index + 1), ha="center", fontsize=8)
        if index + 1 < n_states:
            next_x = positions[index + 1][0]
            ax.add_patch(FancyArrowPatch(
                (x + 0.28, y),
                (next_x - 0.28, y),
                arrowstyle="-|>",
                mutation_scale=12,
                color="#375a7f",
            ))
            ax.text((x + next_x) / 2, 0.57, r"$a_{%d,%d}$" % (index + 1, index + 2),
                    ha="center", fontsize=8)
    ax.annotate("", xy=(0.72, 0.5), xytext=(0.25, 0.5),
                arrowprops={"arrowstyle": "-|>", "color": "#555555"})
    ax.text(0.35, 0.60, "start", ha="center", fontsize=8)
    ax.annotate("", xy=(n_states + 0.85, 0.5), xytext=(n_states + 0.28, 0.5),
                arrowprops={"arrowstyle": "-|>", "color": "#555555"})
    ax.text(n_states + 0.9, 0.60, "end", ha="left", va="center", fontsize=8)
    ax.set_xlim(0, n_states + 1.4)
    ax.set_ylim(0.05, 1.15)
    ax.axis("off")
    ax.set_title("Left-to-right word HMM: self-loops and transitions to the next state")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_mfcc_2d(records: Sequence[dict], labels: Sequence[dict], path: Path) -> None:
    cmap = plt.get_cmap("turbo", len(labels))
    fig, ax = plt.subplots(figsize=(13, 9))
    for index, label in enumerate(labels):
        samples = [record for record in records if record["word_id"] == label["word_id"]]
        ax.scatter(
            [record["_plot_c1"] for record in samples],
            [record["_plot_c2"] for record in samples],
            c=[index + 1] * len(samples),
            cmap=cmap,
            vmin=0.5,
            vmax=len(labels) + 0.5,
            s=15,
            alpha=0.5,
            linewidths=0,
        )
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(
            norm=plt.Normalize(vmin=0.5, vmax=len(labels) + 0.5),
            cmap=cmap,
        ),
        ax=ax,
        ticks=np.arange(1, len(labels) + 1),
        pad=0.02,
    )
    colorbar.ax.set_yticklabels([f"{row['word_index']:02d}" for row in labels], fontsize=6)
    colorbar.set_label("Word index (mapping in word_labels.csv)")
    ax.set(
        title="BT4 - Word examples in the first two static MFCC dimensions",
        xlabel="Mean MFCC C0 over the trimmed utterance",
        ylabel="Mean MFCC C1 over the trimmed utterance",
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_confusion(
    matrix: np.ndarray,
    labels: Sequence[dict],
    accuracy: float,
    title: str,
    path: Path,
) -> None:
    size = len(labels)
    fig, ax = plt.subplots(figsize=(23, 21))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.set_xticks(range(size))
    ax.set_yticks(range(size))
    short_labels = [f"{row['word_index']:02d} {row['word']}" for row in labels]
    ax.set_xticklabels(short_labels, rotation=90, fontsize=5)
    ax.set_yticklabels(short_labels, fontsize=5)
    ax.set_xlabel("Predicted word")
    ax.set_ylabel("True word")
    ax.set_title(f"{title} - accuracy {accuracy:.2f}%")
    threshold = max(1, int(matrix.max() * 0.55))
    for row in range(size):
        for column in range(size):
            if matrix[row, column]:
                ax.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    fontsize=4.2,
                    color="white" if matrix[row, column] >= threshold else "black",
                )
    diagonal = np.diag(matrix)
    if diagonal.size and diagonal.max() > 0:
        best_correct = int(np.argmax(diagonal))
        ax.add_patch(plt.Rectangle(
            (best_correct - 0.5, best_correct - 0.5),
            1,
            1,
            fill=False,
            edgecolor="limegreen",
            linewidth=2,
        ))
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    if off_diagonal.size and off_diagonal.max() > 0:
        most_confused = np.unravel_index(np.argmax(off_diagonal), off_diagonal.shape)
        ax.add_patch(plt.Rectangle(
            (most_confused[1] - 0.5, most_confused[0] - 0.5),
            1,
            1,
            fill=False,
            edgecolor="red",
            linewidth=2,
        ))
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=240)
    plt.close(fig)


def plot_segmentation_example(path: Path, output_path: Path) -> None:
    sample_rate, signal = load_audio(path)
    segment = trim_word(signal, sample_rate)
    times = np.arange(signal.size) / sample_rate
    rms, _, hop_length = frame_rms(signal, sample_rate)
    frame_times = (np.arange(rms.size) * hop_length + int(sample_rate * FRAME_MS / 2000)) / sample_rate
    start = segment["start_sample"] / sample_rate
    end = segment["end_sample"] / sample_rate
    peak = float(np.max(rms))
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(times, signal, linewidth=0.6)
    axes[0].axvspan(start, end, color="orange", alpha=0.25, label="Kept word region")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(loc="upper right")
    axes[1].plot(frame_times, rms, linewidth=1)
    axes[1].axhline(peak * VAD_THRESHOLD, color="red", linestyle="--", label="5% RMS threshold")
    axes[1].axvspan(start, end, color="orange", alpha=0.25)
    axes[1].set(xlabel="Time (s)", ylabel="Frame RMS")
    axes[1].legend(loc="upper right")
    fig.suptitle(f"Word-level silence trimming: {path.parent.name}/{path.name}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_em_convergence(model: GMMHMM, word: str, path: Path) -> None:
    history = np.asarray(list(model.monitor_.history), dtype=float)
    if history.size == 0:
        raise RuntimeError("The selected GMM-HMM did not record an EM likelihood history")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(1, len(history) + 1), history, marker=".", linewidth=1.5)
    ax.set(
        title=f"Baum-Welch / EM convergence for the word “{word}”",
        xlabel="EM iteration",
        ylabel="Training log-likelihood",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def plot_em_convergence_all(
    models: Dict[str, GMMHMM],
    labels: Sequence[dict],
    path: Path,
) -> None:
    columns = 4
    rows = math.ceil(len(labels) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(18, 2.2 * rows), squeeze=False)
    for index, label in enumerate(labels):
        ax = axes.flat[index]
        history = np.asarray(list(models[label["word_id"]].monitor_.history), dtype=float)
        if history.size == 0:
            raise RuntimeError(f"No EM likelihood history for {label['word_id']}")
        ax.plot(np.arange(1, len(history) + 1), history, linewidth=1)
        ax.set_title(f"{label['word_index']:02d} {label['word']}", fontsize=8)
        ax.grid(alpha=0.2)
    for ax in axes.flat[len(labels):]:
        ax.set_visible(False)
    fig.suptitle("Baum-Welch / EM training log-likelihood for all 52 word models")
    fig.supxlabel("EM iteration")
    fig.supylabel("Training log-likelihood")
    fig.tight_layout(rect=(0.02, 0.02, 1, 0.98))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_viterbi_examples(
    records: Sequence[dict],
    models: Dict[str, GMMHMM],
    scaler: StandardScaler,
    labels_by_id: Dict[str, dict],
    output_dir: Path,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(records), size=min(5, len(records)), replace=False)
    samples = [records[int(index)] for index in sample_indices]
    path_rows = []
    sample_rows = []
    fig, axes = plt.subplots(len(samples), 2, figsize=(12, 2.8 * len(samples)), squeeze=False)

    for row_index, record in enumerate(samples):
        scaled_sequence = scaler.transform(record["_sequence"])
        predicted, scores = score_models(models, scaled_sequence)
        model = models[predicted]
        _, states = model.decode(scaled_sequence, algorithm="viterbi")
        sample_rate, signal = load_audio(record["wav_path"])
        speech = trim_word(signal, sample_rate)
        segment = speech["signal"]
        time_signal = np.arange(segment.size) / sample_rate
        time_frames = np.arange(len(states)) * HOP_MS / 1000.0
        axes[row_index, 0].plot(time_signal, segment, linewidth=0.6)
        axes[row_index, 0].set_ylabel("Amplitude")
        axes[row_index, 0].set_title(
            f"{record['speaker']}/{record['wav_path'].name}: "
            f"actual={record['word']}, predicted={labels_by_id[predicted]['word']}"
        )
        axes[row_index, 1].step(time_frames, states + 1, where="post")
        axes[row_index, 1].set_ylim(0.5, model.n_components + 0.5)
        axes[row_index, 1].set_yticks(range(1, model.n_components + 1))
        axes[row_index, 1].set_ylabel("HMM state")
        axes[row_index, 1].set_xlabel("Time / frame index")
        sample_rows.append({
            "speaker": record["speaker"],
            "file": record["wav_path"].name,
            "true_word_id": record["word_id"],
            "true_word": record["word"],
            "predicted_word_id": predicted,
            "predicted_word": labels_by_id[predicted]["word"],
            "correct": int(predicted == record["word_id"]),
            "winning_log_likelihood": scores[predicted],
        })
        for frame_index, state in enumerate(states):
            path_rows.append({
                "speaker": record["speaker"],
                "file": record["wav_path"].name,
                "frame_index": frame_index,
                "time_seconds": frame_index * HOP_MS / 1000.0,
                "state_zero_based": int(state),
                "state_one_based": int(state) + 1,
                "predicted_word_id": predicted,
            })

    axes[-1, 0].set_xlabel("Time (s)")
    fig.suptitle("Viterbi optimal-state paths for five randomly selected test utterances")
    fig.tight_layout()
    fig.savefig(output_dir / "fig_viterbi_test_samples.png", dpi=220)
    plt.close(fig)
    write_csv(
        output_dir / "viterbi_test_samples.csv",
        ["speaker", "file", "true_word_id", "true_word", "predicted_word_id",
         "predicted_word", "correct", "winning_log_likelihood"],
        sample_rows,
    )
    write_csv(
        output_dir / "viterbi_state_paths.csv",
        ["speaker", "file", "frame_index", "time_seconds", "state_zero_based",
         "state_one_based", "predicted_word_id"],
        path_rows,
    )


def write_model_diagnostics(models: Dict[str, GMMHMM], path: Path) -> None:
    rows = []
    for word_id, model in sorted(models.items()):
        history = list(model.monitor_.history)
        final_delta = history[-1] - history[-2] if len(history) > 1 else ""
        rows.append({
            "word_id": word_id,
            "iterations": len(history),
            "final_training_log_likelihood": float(history[-1]) if history else "",
            "final_log_likelihood_delta": float(final_delta) if final_delta != "" else "",
            "stopped_before_max_iter": len(history) < model.n_iter,
        })
    write_csv(
        path,
        ["word_id", "iterations", "final_training_log_likelihood",
         "final_log_likelihood_delta", "stopped_before_max_iter"],
        rows,
    )


def write_em_history(
    models: Dict[str, GMMHMM],
    labels: Sequence[dict],
    path: Path,
) -> None:
    rows = []
    for label in labels:
        history = list(models[label["word_id"]].monitor_.history)
        rows.extend({
            "word_id": label["word_id"],
            "word_index": label["word_index"],
            "word": label["word"],
            "iteration": iteration,
            "training_log_likelihood": float(value),
        } for iteration, value in enumerate(history, start=1))
    write_csv(
        path,
        ["word_id", "word_index", "word", "iteration", "training_log_likelihood"],
        rows,
    )


def save_model_artifacts(
    models: Dict[str, GMMHMM],
    scaler: StandardScaler,
    labels: Sequence[dict],
    params: dict,
    output_dir: Path,
) -> None:
    expected_ids = {label["word_id"] for label in labels}
    if set(models) != expected_ids:
        raise ValueError("Cannot save final models: model IDs do not match all 52 labels")

    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    for label in labels:
        model_path = model_dir / f"{label['word_id']}.pkl"
        with model_path.open("wb") as file:
            pickle.dump(models[label["word_id"]], file, protocol=pickle.HIGHEST_PROTOCOL)

    with (model_dir / "scaler.pkl").open("wb") as file:
        pickle.dump(scaler, file, protocol=pickle.HIGHEST_PROTOCOL)

    manifest = {
        "format": "Python pickle",
        "n_mfcc": N_MFCC,
        "feature_definition": "13 MFCC coefficients C0-C12 + delta + delta-delta",
        "n_states": int(params["n_states"]),
        "n_mixes": int(params["n_mixes"]),
        "model_count": len(models),
        "models": [
            {
                "word_id": label["word_id"],
                "word_index": label["word_index"],
                "word": label["word"],
                "file": f"{label['word_id']}.pkl",
            }
            for label in labels
        ],
        "scaler_file": "scaler.pkl",
    }
    (model_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def select_best(summaries: Sequence[dict]) -> dict:
    return max(
        summaries,
        key=lambda row: (
            row["accuracy_percent"],
            -row["n_states"],
            -row["n_mixes"],
        ),
    )


def run_validation(
    train_dir: Path,
    output_dir: Path,
    labels: Sequence[dict],
    folds: int,
    n_iter: int,
) -> dict:
    records = load_records(train_dir, labels)
    if len({record["speaker"] for record in records}) < folds:
        raise ValueError("There are fewer speakers than requested CV folds")
    print(f"Training records: {len(records)} from {len({r['speaker'] for r in records})} speakers")
    prepare_records(records)
    plot_pipeline(output_dir / "fig_bt4_pipeline.png")
    plot_mfcc_2d(records, labels, output_dir / "fig_mfcc_2d_word_space.png")
    plot_segmentation_example(records[0]["wav_path"], output_dir / "fig_word_silence_trimming.png")

    summaries, predictions = cross_validate(records, labels, folds, n_iter)
    write_csv(
        output_dir / "validation_accuracy_GMMHMM.csv",
        ["n_mfcc", "n_states", "n_mixes", "folds", "correct", "total",
         "accuracy_percent", "mean_fold_accuracy_percent", "std_fold_accuracy_percent"],
        summaries,
    )
    plot_accuracy(summaries, output_dir / "fig_validation_accuracy_GMMHMM.png")
    best = select_best(summaries)
    best_key = (best["n_states"], best["n_mixes"])
    best_predictions = predictions[best_key]
    write_csv(
        output_dir / "validation_predictions_best.csv",
        ["fold", "speaker", "file", "true_word_id", "true_word",
         "predicted_word_id", "predicted_word", "winning_log_likelihood", "correct"],
        best_predictions,
    )
    matrix = confusion_matrix(
        [row["true_word_id"] for row in best_predictions],
        [row["predicted_word_id"] for row in best_predictions],
        labels,
    )
    save_confusion_csv(output_dir / "validation_confusion_matrix_best.csv", matrix, labels)
    plot_confusion(
        matrix,
        labels,
        best["accuracy_percent"],
        "BT4 - best speaker-independent CV model",
        output_dir / "fig_validation_confusion_matrix_best.png",
    )
    best_params = {
        "n_mfcc": N_MFCC,
        "feature_definition": "13 MFCC coefficients C0-C12 + delta + delta-delta",
        "n_states": best["n_states"],
        "n_mixes": best["n_mixes"],
        "max_iter": n_iter,
        "cv_folds": folds,
        "cv_correct": best["correct"],
        "cv_total": best["total"],
        "cv_accuracy_percent": best["accuracy_percent"],
        "tie_break": "Prefer fewer states, then fewer Gaussian mixtures.",
    }
    (output_dir / "best_params.json").write_text(
        json.dumps(best_params, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    plot_hmm_topology(best["n_states"], best["n_mixes"], output_dir / "fig_hmm_topology_best.png")

    models, scaler = train_models(
        records,
        best["n_states"],
        best["n_mixes"],
        n_iter,
        seed=42,
    )
    save_model_artifacts(models, scaler, labels, best_params, output_dir)
    write_model_diagnostics(models, output_dir / "training_diagnostics_best.csv")
    write_em_history(models, labels, output_dir / "em_log_likelihood_history_best.csv")
    plot_em_convergence_all(
        models,
        labels,
        output_dir / "fig_em_convergence_all_words.png",
    )
    plot_em_convergence(
        models[labels[0]["word_id"]],
        labels[0]["word"],
        output_dir / "fig_em_convergence_best_word.png",
    )
    print(
        f"Best validation model: nStates={best['n_states']}, nMixes={best['n_mixes']}, "
        f"{best['correct']}/{best['total']} ({best['accuracy_percent']:.2f}%)"
    )
    print("No official test set is present yet; validation results are not test results.")
    return best_params


def run_test(
    train_dir: Path,
    test_dir: Path,
    output_dir: Path,
    labels: Sequence[dict],
    n_iter: Optional[int] = None,
) -> None:
    params_path = output_dir / "best_params.json"
    if not params_path.is_file():
        raise FileNotFoundError(
            f"{params_path} is missing; run --mode validate before evaluating a test set"
        )
    params = json.loads(params_path.read_text(encoding="utf-8"))
    if params.get("n_mfcc") != N_MFCC:
        raise ValueError(f"Saved model selection does not use N_MFCC={N_MFCC}")
    expected_features = "13 MFCC coefficients C0-C12 + delta + delta-delta"
    if params.get("feature_definition") != expected_features:
        raise ValueError(
            "Saved model selection uses a different feature definition; rerun validation "
            "with the current extractor before test evaluation"
        )
    if n_iter is None:
        n_iter = int(params.get("max_iter", DEFAULT_MAX_ITER))

    train_records = load_records(train_dir, labels)
    test_records = load_records(test_dir, labels)
    print(f"Refitting selected model on {len(train_records)} training utterances")
    prepare_records(train_records)
    prepare_records(test_records)
    plot_pipeline(output_dir / "fig_bt4_pipeline.png")
    plot_hmm_topology(params["n_states"], params["n_mixes"], output_dir / "fig_hmm_topology_best.png")
    models, scaler = train_models(
        train_records,
        params["n_states"],
        params["n_mixes"],
        n_iter,
        seed=42,
    )
    save_model_artifacts(models, scaler, labels, params, output_dir)
    write_model_diagnostics(models, output_dir / "training_diagnostics_best.csv")
    write_em_history(models, labels, output_dir / "em_log_likelihood_history_best.csv")
    plot_em_convergence_all(
        models,
        labels,
        output_dir / "fig_em_convergence_all_words.png",
    )
    plot_em_convergence(
        models[labels[0]["word_id"]],
        labels[0]["word"],
        output_dir / "fig_em_convergence_best_word.png",
    )

    labels_by_id = {row["word_id"]: row for row in labels}
    predictions = []
    for record in test_records:
        scaled_sequence = scaler.transform(record["_sequence"])
        predicted, scores = score_models(models, scaled_sequence)
        predictions.append({
            "speaker": record["speaker"],
            "file": record["wav_path"].name,
            "true_word_id": record["word_id"],
            "true_word": record["word"],
            "predicted_word_id": predicted,
            "predicted_word": labels_by_id[predicted]["word"],
            "winning_log_likelihood": scores[predicted],
            "correct": int(predicted == record["word_id"]),
        })
    correct = sum(row["correct"] for row in predictions)
    accuracy = 100.0 * correct / len(predictions)
    matrix = confusion_matrix(
        [row["true_word_id"] for row in predictions],
        [row["predicted_word_id"] for row in predictions],
        labels,
    )
    write_csv(
        output_dir / "test_predictions_HMM.csv",
        ["speaker", "file", "true_word_id", "true_word", "predicted_word_id",
         "predicted_word", "winning_log_likelihood", "correct"],
        predictions,
    )
    save_confusion_csv(output_dir / "test_confusion_matrix.csv", matrix, labels)
    plot_confusion(
        matrix,
        labels,
        accuracy,
        "BT4 - held-out test set",
        output_dir / "fig_test_confusion_matrix.png",
    )
    (output_dir / "test_metrics.json").write_text(
        json.dumps(
            {"correct": correct, "total": len(predictions), "accuracy_percent": accuracy},
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    plot_viterbi_examples(test_records, models, scaler, labels_by_id, output_dir)
    print(f"Test accuracy: {correct}/{len(predictions)} ({accuracy:.2f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BT4: speaker-independent isolated-word recognition using 39-D MFCC and GMM-HMM."
    )
    parser.add_argument("--mode", choices=("validate", "test"), default="validate")
    parser.add_argument("--train-dir", type=Path, default=DEFAULT_TRAIN_DIR)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=None)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    labels = load_labels()

    if args.mode == "validate":
        run_validation(
            args.train_dir,
            args.output_dir,
            labels,
            args.cv_folds,
            args.max_iter if args.max_iter is not None else DEFAULT_MAX_ITER,
        )
    else:
        run_test(
            args.train_dir,
            args.test_dir,
            args.output_dir,
            labels,
            args.max_iter,
        )


if __name__ == "__main__":
    main()
