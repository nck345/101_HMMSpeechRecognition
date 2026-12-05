# -*- coding: utf-8 -*-
"""STE segmentation matching the baseline pipeline in the friend's BT1 code."""

from typing import Tuple

import numpy as np
from scipy.io import wavfile


def load_wav_mono(wav_path: str) -> Tuple[int, np.ndarray]:
    """Load WAV, select the first channel if needed, scale integer PCM, and remove DC."""
    sr, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data[:, 0]

    signal = np.asarray(data, dtype=np.float64)
    if signal.size == 0:
        raise ValueError(f"Empty WAV file: {wav_path}")

    if np.issubdtype(data.dtype, np.integer):
        info = np.iinfo(data.dtype)
        scale = float(max(abs(info.min), abs(info.max)))
        if scale > 0:
            signal /= scale
    else:
        peak = float(np.max(np.abs(signal)))
        if peak > 1.0:
            signal /= peak

    signal -= float(np.mean(signal))
    return int(sr), signal


def compute_ste(
    signal: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Compute max-normalized short-time energy and its analysis frames."""
    frame_len = max(1, int(sr * frame_ms / 1000.0))
    hop_len = max(1, int(sr * hop_ms / 1000.0))

    if signal.size < frame_len:
        signal = np.pad(signal, (0, frame_len - signal.size), mode="constant")

    n_frames = 1 + (signal.size - frame_len) // hop_len
    starts = np.arange(n_frames) * hop_len
    frames = signal[starts[:, None] + np.arange(frame_len)[None, :]]
    ste = np.sum(frames * frames, axis=1)
    peak = float(np.max(ste))
    if peak > 0.0:
        ste /= peak

    frame_times = (starts + frame_len / 2.0) / sr
    return ste, frame_times, frames, frame_len, hop_len


def _find_longest_true_run(mask: np.ndarray) -> Tuple[int, int]:
    """Return the [start, end) indices of the longest contiguous true run."""
    best_start = None
    best_end = None
    best_len = 0
    run_start = None

    for idx, active in enumerate(mask):
        if active and run_start is None:
            run_start = idx
        elif not active and run_start is not None:
            run_len = idx - run_start
            if run_len > best_len:
                best_start, best_end, best_len = run_start, idx, run_len
            run_start = None

    if run_start is not None:
        run_len = len(mask) - run_start
        if run_len > best_len:
            best_start, best_end = run_start, len(mask)

    return best_start, best_end


def segment_vowel_region(
    signal: np.ndarray,
    sr: int,
    frame_ms: float = 25.0,
    hop_ms: float = 10.0,
    threshold_ratio: float = 0.05,
) -> dict:
    """Use a fixed relative STE threshold and take the middle third of the longest run."""
    ste, frame_times, frames, frame_len, hop_len = compute_ste(
        signal, sr, frame_ms, hop_ms
    )
    active = ste >= threshold_ratio
    start_frame, end_frame = _find_longest_true_run(active)

    if start_frame is None:
        start_frame = int(np.argmax(ste))
        end_frame = start_frame + 1

    active_len = end_frame - start_frame
    if active_len >= 3:
        mid_start = start_frame + active_len // 3
        mid_end = start_frame + (2 * active_len) // 3
    else:
        mid_start = start_frame + active_len // 2
        mid_end = mid_start + 1

    if mid_end <= mid_start:
        mid_start = start_frame + active_len // 2
        mid_end = mid_start + 1

    speech_start_sample = start_frame * hop_len
    speech_end_sample = min(
        signal.size, (end_frame - 1) * hop_len + frame_len
    )
    mid_start_sample = mid_start * hop_len
    mid_end_sample = min(signal.size, (mid_end - 1) * hop_len + frame_len)

    return {
        "ste": ste,
        "frame_times": frame_times,
        "threshold_ratio": float(threshold_ratio),
        "t_low": float(threshold_ratio),
        "t_high": float(threshold_ratio),
        "speech_start_sample": int(speech_start_sample),
        "speech_end_sample": int(speech_end_sample),
        "mid_start_sample": int(mid_start_sample),
        "mid_end_sample": int(mid_end_sample),
        "speech_start_sec": float(speech_start_sample / sr),
        "speech_end_sec": float(speech_end_sample / sr),
        "mid_start_sec": float(mid_start_sample / sr),
        "mid_end_sec": float(mid_end_sample / sr),
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "mid_start_frame": int(mid_start),
        "mid_end_frame": int(mid_end),
        "stable_frames": frames[mid_start:mid_end],
    }
