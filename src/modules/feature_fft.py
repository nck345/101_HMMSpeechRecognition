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


def _get_window(frame_len: int, window_type: str = "hamming") -> np.ndarray:
    """Trả về hàm cửa sổ Hamming hoặc Hann có độ dài frame_len."""
    w_type = window_type.lower()
    if w_type == "hamming":
        return np.hamming(frame_len)
    if w_type == "hann":
        return np.hanning(frame_len)
    raise ValueError(
        f"Không hỗ trợ window_type='{window_type}'. Chỉ hỗ trợ 'hamming' hoặc 'hann'."
    )


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Chuẩn hóa vector theo chuẩn L2."""
    return vec / (np.linalg.norm(vec) + 1e-12)


def extract_fft_vector(
    frames: np.ndarray,
    n_fft: int,
    window_type: str = "hamming",
    l2_norm: bool = False,
) -> np.ndarray:
    """Tính vector biên độ phổ FFT trung bình của M khung ổn định."""
    if frames.ndim != 2 or frames.shape[0] == 0:
        raise ValueError("Mảng frames phải là 2D và có ít nhất 1 khung.")

    frame_len = frames.shape[1]
    window = _get_window(frame_len, window_type)
    windowed_frames = frames * window

    fft_mag = np.abs(np.fft.fft(windowed_frames, n=n_fft, axis=1))[:, : n_fft // 2]
    mean_vector = np.mean(fft_mag, axis=0)

    if l2_norm:
        mean_vector = _l2_normalize(mean_vector)

    return mean_vector


def _resolve_seg_params(
    seg_params: dict = None,
    frame_len_ms: float = 25,
    frame_shift_ms: float = 10,
    threshold_ratio: float = 0.05,
) -> dict:
    """Chuẩn hóa tham số phân đoạn từ dict seg_params hoặc các tham số rời."""
    if seg_params is not None:
        return seg_params
    return {
        "frame_len_ms": frame_len_ms,
        "frame_shift_ms": frame_shift_ms,
        "threshold_ratio": threshold_ratio,
    }


def build_vowel_templates(
    train_records: list,
    n_fft: int,
    seg_params: dict = None,
    window_type: str = "hamming",
    l2_norm: bool = False,
    frame_len_ms: float = 25,
    frame_shift_ms: float = 10,
    threshold_ratio: float = 0.05,
) -> dict:
    """Xây dựng 5 vector mẫu đại diện cho 5 nguyên âm từ tập Train."""
    resolved_seg = _resolve_seg_params(
        seg_params, frame_len_ms, frame_shift_ms, threshold_ratio
    )
    grouped_vectors = {v: [] for v in VOWELS}

    for rec in train_records:
        file_path = rec["file_path"]
        label = rec.get("vowel", rec.get("label"))

        signal, sr = load_audio(file_path)
        frames = get_stable_frames(signal, sr, resolved_seg)
        vec = extract_fft_vector(frames, n_fft, window_type=window_type, l2_norm=l2_norm)
        grouped_vectors[label].append(vec)

    templates = {}
    for v in VOWELS:
        if len(grouped_vectors[v]) == 0:
            raise ValueError(f"Không có dữ liệu tập Train cho nguyên âm '{v}'.")
        tpl = np.mean(grouped_vectors[v], axis=0)
        if l2_norm:
            tpl = _l2_normalize(tpl)
        templates[v] = tpl

    return templates

