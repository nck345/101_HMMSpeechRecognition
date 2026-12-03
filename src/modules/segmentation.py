import numpy as np


def compute_ste(signal, sr=16000, frame_len_ms=25, frame_shift_ms=10):
    """Tính năng lượng ngắn hạn (STE) chuẩn hóa về [0, 1] theo từng khung."""
    signal = np.asarray(signal, dtype=np.float64)
    frame_len = int(sr * frame_len_ms / 1000)
    frame_shift = int(sr * frame_shift_ms / 1000)

    if len(signal) < frame_len:
        signal = np.pad(signal, (0, frame_len - len(signal)), mode="constant")

    num_frames = 1 + (len(signal) - frame_len) // frame_shift
    indices = np.arange(frame_len)[None, :] + np.arange(num_frames)[:, None] * frame_shift
    frames = signal[indices]

    ste_raw = np.sum(frames ** 2, axis=1)
    max_ste = np.max(ste_raw)
    if max_ste > 0:
        ste = ste_raw / max_ste
    else:
        ste = np.zeros_like(ste_raw, dtype=np.float64)

    return ste, frames, int(frame_len), int(frame_shift)


def _find_longest_true_run(mask):
    """Tìm đoạn liên tục dài nhất có giá trị True trong mảng boolean."""
    best_start, best_end = None, None
    best_len = 0
    in_seg = False
    seg_start = 0

    for idx, is_active in enumerate(mask):
        if is_active and not in_seg:
            seg_start = idx
            in_seg = True
        elif not is_active and in_seg:
            seg_len = idx - seg_start
            if seg_len > best_len:
                best_len = seg_len
                best_start, best_end = seg_start, idx
            in_seg = False

    if in_seg:
        seg_len = len(mask) - seg_start
        if seg_len > best_len:
            best_start, best_end = seg_start, len(mask)

    return best_start, best_end


def segment_vowel(signal, sr=16000, frame_len_ms=25, frame_shift_ms=10, threshold_ratio=0.05):
    """Phân đoạn vùng nguyên âm bằng STE và trích xuất 1/3 đoạn ổn định ở giữa."""
    ste, frames, frame_len, frame_shift = compute_ste(
        signal, sr=sr, frame_len_ms=frame_len_ms, frame_shift_ms=frame_shift_ms
    )

    active_mask = ste >= threshold_ratio
    best_start, best_end = _find_longest_true_run(active_mask)

    if best_start is None:
        idx = int(np.argmax(ste))
        start_frame, end_frame = idx, idx + 1
    else:
        start_frame, end_frame = best_start, best_end

    vowel_len = end_frame - start_frame
    if vowel_len >= 3:
        mid_start = start_frame + vowel_len // 3
        mid_end = start_frame + (2 * vowel_len) // 3
    else:
        mid_start = start_frame + vowel_len // 2
        mid_end = mid_start + 1

    if mid_end <= mid_start:
        mid_idx = start_frame + vowel_len // 2
        mid_start = mid_idx
        mid_end = mid_idx + 1

    stable_frames = frames[mid_start:mid_end]

    return {
        "ste": ste,
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "mid_start": int(mid_start),
        "mid_end": int(mid_end),
        "num_stable_frames": int(mid_end - mid_start),
        "stable_frames": stable_frames,
        "frame_len": int(frame_len),
        "frame_shift": int(frame_shift),
    }

