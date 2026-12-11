"""Feature extraction pipeline (STE silence trimming + 39-dim MFCC) for BT4."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


def load_audio(filepath: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load a WAV file as normalized mono float32 audio at target_sr."""
    path = Path(filepath)
    signal, sr = sf.read(str(path), dtype="float32", always_2d=False)

    if signal.ndim > 1:
        signal = np.mean(signal, axis=1, dtype=np.float32)

    peak = float(np.max(np.abs(signal))) if signal.size > 0 else 0.0
    if peak > 1.0:
        signal = signal / peak

    if sr != target_sr:
        logger.warning(
            "Sample rate mismatch in %s: got %d Hz, resampling to %d Hz.",
            path,
            sr,
            target_sr,
        )
        signal = librosa.resample(signal, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr

    return signal.astype(np.float32, copy=False), int(sr)


def trim_silence_ste(
    signal: np.ndarray,
    sr: int,
    frame_len_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    energy_thresh_ratio: float = 0.02,
    pad_frames: int = 3,
    min_speech_frames: int = 5,
    return_bounds: bool = False,
) -> np.ndarray | tuple[np.ndarray, int, int]:
    """Trim leading and trailing silence using Short-Time Energy (STE).

    Preserves the full speech segment between start and end boundaries (with padding)
    so temporal dynamics across the entire word are retained for HMM modeling.
    """
    n_samples = len(signal)
    if n_samples == 0:
        return (signal, 0, 0) if return_bounds else signal

    frame_len = max(1, int(round(sr * frame_len_ms / 1000.0)))
    frame_shift = max(1, int(round(sr * frame_shift_ms / 1000.0)))

    if n_samples <= frame_len:
        return (signal, 0, n_samples) if return_bounds else signal

    frames = librosa.util.frame(signal, frame_length=frame_len, hop_length=frame_shift)
    ste = np.sum(frames.astype(np.float64) ** 2, axis=0)
    num_frames = len(ste)

    max_ste = float(np.max(ste))
    if max_ste <= 0.0 or num_frames < min_speech_frames:
        return (signal, 0, n_samples) if return_bounds else signal

    bg_floor = float(np.percentile(ste, 5))
    ratios = [energy_thresh_ratio, energy_thresh_ratio * 0.25, energy_thresh_ratio * 0.05]

    chosen_bounds: tuple[int, int] | None = None
    for ratio in ratios:
        thresh = bg_floor + ratio * max(0.0, max_ste - bg_floor)
        active = np.where(ste > thresh)[0]
        if active.size == 0:
            continue
        start_f = max(0, int(active[0]) - pad_frames)
        end_f = min(num_frames - 1, int(active[-1]) + pad_frames)
        if (end_f - start_f + 1) >= min_speech_frames:
            chosen_bounds = (start_f, end_f)
            break

    if chosen_bounds is None:
        return (signal, 0, n_samples) if return_bounds else signal

    start_f, end_f = chosen_bounds
    start_sample = max(0, start_f * frame_shift)
    end_sample = min(n_samples, end_f * frame_shift + frame_len)

    if end_sample <= start_sample:
        return (signal, 0, n_samples) if return_bounds else signal

    trimmed = signal[start_sample:end_sample]
    if return_bounds:
        return trimmed, start_sample, end_sample
    return trimmed


def extract_mfcc_39(
    signal: np.ndarray,
    sr: int,
    frame_len_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    pre_emphasis: float = 0.97,
    n_mfcc: int = 13,
    n_mels: int = 26,
    n_fft: int = 512,
    cmvn: bool = False,
) -> np.ndarray:
    """Extract 39-dim features: 13 static MFCC (incl. C0) + 13 Delta + 13 Delta-Delta.

    Returns array of shape (T, 39) with dtype float32.
    """
    if signal.size == 0:
        raise ValueError("Input audio signal is empty.")

    if pre_emphasis > 0.0 and signal.size > 1:
        y = np.empty_like(signal, dtype=np.float32)
        y[0] = signal[0]
        y[1:] = signal[1:] - pre_emphasis * signal[:-1]
    else:
        y = signal.astype(np.float32, copy=False)

    win_length = max(1, int(round(sr * frame_len_ms / 1000.0)))
    hop_length = max(1, int(round(sr * frame_shift_ms / 1000.0)))
    effective_n_fft = max(n_fft, win_length)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=effective_n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window="hamming",
        n_mels=n_mels,
        htk=True,
        lifter=0,
    )

    n_frames = mfcc.shape[1]
    if n_frames >= 3:
        delta_width = min(9, n_frames if n_frames % 2 == 1 else n_frames - 1)
        delta1 = librosa.feature.delta(mfcc, width=delta_width, order=1, mode="nearest")
        delta2 = librosa.feature.delta(mfcc, width=delta_width, order=2, mode="nearest")
    elif n_frames == 2:
        delta1 = np.gradient(mfcc, axis=1)
        delta2 = np.zeros_like(mfcc)
    else:
        delta1 = np.zeros_like(mfcc)
        delta2 = np.zeros_like(mfcc)

    features = np.vstack([mfcc, delta1, delta2]).T.astype(np.float32)

    if cmvn:
        mean = np.mean(features, axis=0, keepdims=True)
        std = np.std(features, axis=0, keepdims=True)
        features = (features - mean) / (std + 1e-8)

    return features


def extract_features_from_file(
    filepath: str | Path,
    target_sr: int = 16000,
    frame_len_ms: float = 25.0,
    frame_shift_ms: float = 10.0,
    energy_thresh_ratio: float = 0.02,
    pad_frames: int = 3,
    pre_emphasis: float = 0.97,
    n_mfcc: int = 13,
    n_mels: int = 26,
    n_fft: int = 512,
    cmvn: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run full audio -> STE silence trimming -> 39-dim MFCC extraction."""
    signal, sr = load_audio(filepath, target_sr=target_sr)
    trimmed, start_sample, end_sample = trim_silence_ste(
        signal,
        sr,
        frame_len_ms=frame_len_ms,
        frame_shift_ms=frame_shift_ms,
        energy_thresh_ratio=energy_thresh_ratio,
        pad_frames=pad_frames,
        return_bounds=True,
    )
    features = extract_mfcc_39(
        trimmed,
        sr,
        frame_len_ms=frame_len_ms,
        frame_shift_ms=frame_shift_ms,
        pre_emphasis=pre_emphasis,
        n_mfcc=n_mfcc,
        n_mels=n_mels,
        n_fft=n_fft,
        cmvn=cmvn,
    )
    metadata: dict[str, Any] = {
        "filepath": str(filepath),
        "sr": sr,
        "raw_samples": int(len(signal)),
        "trimmed_samples": int(len(trimmed)),
        "start_sample": int(start_sample),
        "end_sample": int(end_sample),
        "raw_duration": float(len(signal) / sr),
        "trimmed_duration": float(len(trimmed) / sr),
        "num_frames": int(features.shape[0]),
        "num_dims": int(features.shape[1]),
    }
    return features, metadata

