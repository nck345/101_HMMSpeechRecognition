import os
import numpy as np
import pandas as pd
from .audio_utils import load_audio
from .feature_fft import extract_fft_vector, get_stable_frames, _resolve_seg_params, VOWELS


def predict_vowel(test_vector: np.ndarray, templates: dict) -> tuple:
    """So khớp vector test với 5 vector mẫu bằng khoảng cách Euclidean."""
    distances = {
        vowel: float(np.linalg.norm(test_vector - template_vec))
        for vowel, template_vec in templates.items()
    }
    predicted_label = min(distances, key=distances.get)
    return predicted_label, distances


def evaluate_dataset(
    test_records: list,
    templates: dict,
    n_fft: int,
    seg_params: dict = None,
    window_type: str = "hamming",
    l2_norm: bool = False,
    frame_len_ms: float = 25,
    frame_shift_ms: float = 10,
    threshold_ratio: float = 0.05,
) -> tuple:
    """Đánh giá toàn bộ tập Test, trả về (accuracy %, results_df, confusion_matrix 5x5)."""
    resolved_seg = _resolve_seg_params(
        seg_params, frame_len_ms, frame_shift_ms, threshold_ratio
    )
    rows = []
    cm = np.zeros((len(VOWELS), len(VOWELS)), dtype=int)
    label_to_idx = {v: i for i, v in enumerate(VOWELS)}

    for rec in test_records:
        file_path = rec["file_path"]
        true_label = rec.get("label", rec.get("vowel"))
        speaker_id = rec.get("speaker_id", "")
        filename = rec.get("filename", os.path.basename(file_path))

        signal, sr = load_audio(file_path)
        frames = get_stable_frames(signal, sr, resolved_seg)
        test_vec = extract_fft_vector(
            frames, n_fft, window_type=window_type, l2_norm=l2_norm
        )

        pred_label, _ = predict_vowel(test_vec, templates)
        is_correct = pred_label == true_label

        rows.append(
            {
                "speaker_id": speaker_id,
                "filename": filename,
                "true_label": true_label,
                "pred_label": pred_label,
                "is_correct": is_correct,
            }
        )

        cm[label_to_idx[true_label], label_to_idx[pred_label]] += 1

    results_df = pd.DataFrame(rows)
    accuracy = float(results_df["is_correct"].mean() * 100.0) if len(results_df) > 0 else 0.0
    return accuracy, results_df, cm

