"""Create a teaching figure from one real BT2_v2 training utterance."""

from pathlib import Path

import librosa
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mfcc_kmeans import extract_mfcc_frames_and_mean, find_dataset_dir


ROOT = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
FRAME_MS = 25.0
HOP_MS = 10.0
N_FFT = 512
N_MELS = 128


def main() -> None:
    dataset_dir = Path(find_dataset_dir())
    train_dir = dataset_dir / "NguyenAmHuanLuyen-16k"
    preferred_sample = train_dir / "01MDA" / "a.wav"
    if preferred_sample.is_file():
        sample_path = preferred_sample
    else:
        samples = sorted(train_dir.glob("*/a.wav"))
        if not samples:
            raise FileNotFoundError(f"No training /a/ WAV found under {train_dir}")
        sample_path = samples[0]

    feature_record = extract_mfcc_frames_and_mean(str(sample_path))
    sample_rate = int(feature_record["sr"])
    signal = np.asarray(feature_record["signal"], dtype=np.float64)
    segment_info = feature_record["seg_info"]
    start = int(segment_info["mid_start_sample"])
    end = int(segment_info["mid_end_sample"])
    stable = signal[start:end]

    rms = float(np.sqrt(np.mean(np.square(stable))))
    if rms <= 1e-12:
        raise ValueError(f"Stable segment is silent: {sample_path}")
    stable = stable / rms

    frame_length = int(round(sample_rate * FRAME_MS / 1000.0))
    hop_length = int(round(sample_rate * HOP_MS / 1000.0))
    if stable.size < frame_length:
        raise ValueError(f"Stable segment is shorter than one frame: {sample_path}")

    spectrum = librosa.stft(
        stable,
        n_fft=N_FFT,
        win_length=frame_length,
        hop_length=hop_length,
        window="hann",
        center=False,
    )
    power_spectrum = np.square(np.abs(spectrum))
    mel_filters = librosa.filters.mel(
        sr=sample_rate,
        n_fft=N_FFT,
        n_mels=N_MELS,
        fmin=0.0,
        fmax=sample_rate / 2.0,
        htk=False,
        norm="slaney",
    )
    mel_power = mel_filters @ power_spectrum
    log_mel = librosa.power_to_db(mel_power, ref=1.0, top_db=80.0)
    mfcc = librosa.feature.mfcc(
        S=log_mel,
        n_mfcc=13,
        dct_type=2,
        norm="ortho",
    )

    expected_mfcc = np.asarray(feature_record["mfcc_frames"]).T
    if not np.allclose(mfcc, expected_mfcc, rtol=1e-5, atol=1e-5):
        raise RuntimeError("The plotted log-Mel/DCT path does not match BT2_v2 MFCC output")

    frame_index = spectrum.shape[1] // 2
    frequencies = librosa.fft_frequencies(sr=sample_rate, n_fft=N_FFT)
    frame_power_db = librosa.power_to_db(
        power_spectrum[:, frame_index],
        ref=np.max,
        top_db=80.0,
    )
    mel_indices = np.arange(N_MELS)
    frame_times = np.arange(spectrum.shape[1]) * hop_length / sample_rate
    duration = max(stable.size / sample_rate, frame_times[-1] + FRAME_MS / 1000.0)
    waveform_times = np.arange(stable.size) / sample_rate
    frame_start = frame_index * hop_length / sample_rate
    frame_end = frame_start + frame_length / sample_rate
    mel_limits = (
        float(np.percentile(log_mel, 5)),
        float(np.percentile(log_mel, 98)),
    )

    fig, axes = plt.subplots(3, 2, figsize=(15, 13))
    fig.suptitle(
        f"MFCC từ dữ liệu BT2 thật: {sample_path.parent.name}/a.wav",
        fontsize=17,
        fontweight="bold",
    )

    ax = axes[0, 0]
    ax.plot(waveform_times * 1000.0, stable, color="#34495e", linewidth=0.8)
    ax.axvspan(frame_start * 1000.0, frame_end * 1000.0, color="#e67e22", alpha=0.3)
    ax.set(
        title="1. Đoạn 1/3 giữa sau RMS-normalize",
        xlabel="Thời gian trong đoạn ổn định (ms)",
        ylabel="Biên độ",
    )
    ax.text(
        0.02,
        0.95,
        "Khung được tô: 25 ms; hop giữa khung: 10 ms",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    ax.plot(frequencies, frame_power_db, color="#2c7fb8", linewidth=1.1)
    ax.set(
        title="2. Phổ công suất của cùng một khung",
        xlabel="Tần số tuyến tính (Hz)",
        ylabel="Công suất tương đối (dB)",
        xlim=(0, sample_rate / 2),
    )
    ax.grid(alpha=0.2)

    ax = axes[1, 0]
    displayed_filters = np.arange(4, 49, 4)
    for filter_index in displayed_filters:
        filter_weights = mel_filters[filter_index]
        peak = np.max(filter_weights)
        if peak <= 0:
            continue
        ax.plot(
            frequencies,
            filter_weights / peak,
            linewidth=1.0,
            alpha=0.8,
        )
    ax.set(
        title="3. Một số tam giác Mel (phóng to)",
        xlabel="Tần số tuyến tính (Hz, vùng 0–2000)",
        ylabel="Trọng số chuẩn hóa theo đỉnh",
        xlim=(0, 2000),
        ylim=(0, 1.05),
    )
    ax.text(
        0.02,
        0.95,
        "12/128 filter; chuẩn hóa đỉnh chỉ để xem hình dạng",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none", "pad": 2},
    )

    ax = axes[1, 1]
    ax.plot(mel_indices, log_mel[:, frame_index], color="#d95f0e", linewidth=1.2)
    ax.scatter(mel_indices, log_mel[:, frame_index], s=7, color="#d95f0e")
    ax.set(
        title="4. Năng lượng qua từng dải Mel sau log",
        xlabel="Chỉ số dải Mel",
        ylabel="Log-power (dB)",
        xlim=(0, N_MELS - 1),
    )
    ax.grid(alpha=0.2)

    ax = axes[2, 0]
    image = ax.imshow(
        log_mel,
        origin="lower",
        aspect="auto",
        extent=(0, duration * 1000.0, 0, N_MELS),
        cmap="magma",
        vmin=mel_limits[0],
        vmax=mel_limits[1],
    )
    ax.set(
        title="5. Log-Mel spectrogram của các khung ổn định",
        xlabel="Thời gian (ms)",
        ylabel="Chỉ số dải Mel",
    )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="dB")

    ax = axes[2, 1]
    image = ax.imshow(
        mfcc,
        origin="lower",
        aspect="auto",
        extent=(0, duration * 1000.0, -0.5, 12.5),
        cmap="coolwarm",
    )
    ax.set(
        title="6. DCT biến log-Mel thành 13 MFCC (c0–c12)",
        xlabel="Thời gian (ms)",
        ylabel="Chỉ số hệ số MFCC",
        yticks=range(13),
    )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Giá trị MFCC")

    fig.text(
        0.5,
        0.015,
        "Luồng: phổ công suất → bộ lọc Mel → log → DCT-II. "
        "Đây là phép biến đổi trên cùng một đoạn /a/ thật của tập train BT2_v2.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.02, 0.04, 0.98, 0.95))
    output_path = ROOT / "outputs" / "fig_mfcc_mel_pipeline_real_sample.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    print(f"Saved {output_path}")
    print(
        f"Sample: {sample_path.relative_to(dataset_dir)}; "
        f"stable frames: {mfcc.shape[1]}; MFCC shape: {mfcc.T.shape}"
    )


if __name__ == "__main__":
    main()
