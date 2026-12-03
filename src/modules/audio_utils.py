import os
from pathlib import Path
import numpy as np
import scipy.io.wavfile as wavfile


def load_audio(file_path):
    """Đọc file WAV, chuyển mono, ép float64, khử DC và chuẩn hóa về [-1, 1]."""
    sr, signal = wavfile.read(os.fspath(file_path))

    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)

    signal = signal.astype(np.float64)
    signal = signal - np.mean(signal)

    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val

    return signal, int(sr)


def scan_dataset(root_dir):
    """Quét đệ quy các file .wav trong root_dir và trích xuất speaker_id, vowel."""
    records = []
    valid_vowels = {"a", "e", "i", "o", "u"}

    wav_files = sorted(Path(root_dir).rglob("*.wav"), key=lambda p: str(p))
    for file_path in wav_files:
        speaker_id = file_path.parent.name
        stem = file_path.stem.strip().lower()

        if stem in valid_vowels:
            vowel = stem
        else:
            vowel = next((ch for ch in stem if ch in valid_vowels), stem)

        records.append(
            {
                "file_path": str(file_path),
                "speaker_id": speaker_id,
                "vowel": vowel,
            }
        )

    return records

