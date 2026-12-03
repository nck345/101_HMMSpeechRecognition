import numpy as np
from .audio_utils import load_audio
from .segmentation import segment_vowel

VOWELS = ["a", "e", "i", "o", "u"]


def get_stable_frames(signal: np.ndarray, sr: int, seg_params: dict) -> np.ndarray:
    """Chạy phân đoạn nguyên âm và chuẩn hóa đầu ra về mảng 2D các khung ổn định."""
    seg_out = segment_vowel(signal, sr, **seg_params)
    if isinstance(seg_out, dict):
        return seg_out["stable_frames"]
    if isinstance(seg_out, tuple):
        return seg_out[0]
    return seg_out


def extract_fft_vector(frames: np.ndarray, n_fft: int) -> np.ndarray:
    """Tính vector biên độ phổ FFT trung bình của M khung ổn định."""
    if frames.ndim != 2 or frames.shape[0] == 0:
        raise ValueError("Mảng frames phải là 2D và có ít nhất 1 khung.")

    frame_len = frames.shape[1]
    window = np.hamming(frame_len)
    windowed_frames = frames * window

    fft_mag = np.abs(np.fft.fft(windowed_frames, n=n_fft, axis=1))[:, : n_fft // 2]
    mean_vector = np.mean(fft_mag, axis=0)
    return mean_vector


def build_vowel_templates(train_records: list, n_fft: int, seg_params: dict) -> dict:
    """Xây dựng 5 vector mẫu đại diện cho 5 nguyên âm từ tập Train."""
    grouped_vectors = {v: [] for v in VOWELS}

    for rec in train_records:
        file_path = rec["file_path"]
        label = rec.get("label", rec.get("vowel"))

        signal, sr = load_audio(file_path)
        frames = get_stable_frames(signal, sr, seg_params)
        vec = extract_fft_vector(frames, n_fft)
        grouped_vectors[label].append(vec)

    templates = {}
    for v in VOWELS:
        if len(grouped_vectors[v]) == 0:
            raise ValueError(f"Không có dữ liệu tập Train cho nguyên âm '{v}'.")
        templates[v] = np.mean(grouped_vectors[v], axis=0)

    return templates

