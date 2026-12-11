"""Step 1 script for BT4: dataset scan, labels.py generation, PDF summary, and MFCC verification."""

from __future__ import annotations

import csv
import re
import sys
import wave
from collections import Counter, defaultdict
from pathlib import Path

import docx
import matplotlib
import numpy as np
import pymupdf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bt4.features import extract_features_from_file, load_audio, trim_silence_ste


def extract_labels_from_docx(docx_path: Path) -> dict[str, str]:
    """Parse VC001..VC052 label mapping from TextLabels.docx."""
    doc = docx.Document(str(docx_path))
    labels: dict[str, str] = {}
    code_re = re.compile(r"^VC\d{3}$")

    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            idx = 0
            while idx < len(cells):
                cell = cells[idx]
                if code_re.match(cell):
                    label_val = ""
                    for j in range(idx + 1, len(cells)):
                        if cells[j]:
                            label_val = cells[j]
                            break
                    if label_val:
                        labels[cell] = label_val
                    idx += 2
                else:
                    idx += 1

    ordered = {code: labels[code] for code in sorted(labels.keys())}
    if len(ordered) != 52:
        raise ValueError(f"Expected 52 VC labels in {docx_path}, found {len(ordered)}")
    return ordered


def write_labels_module(labels: dict[str, str], out_path: Path) -> None:
    """Generate src/bt4/labels.py with VC_LABELS, LABEL_TO_IDX, IDX_TO_LABEL, CLASS_CODES."""
    class_codes = sorted(labels.keys())
    lines = [
        '"""Auto-generated 52-class Vietnamese command labels for BT4 from data/TextLabels.docx."""',
        "",
        "from __future__ import annotations",
        "",
        "import re",
        "from pathlib import Path",
        "",
        "VC_LABELS: dict[str, str] = {",
    ]
    for code in class_codes:
        lines.append(f'    "{code}": {labels[code]!r},')
    lines.append("}")
    lines.append("")
    lines.append("CLASS_CODES: list[str] = list(VC_LABELS.keys())")
    lines.append("LABEL_TO_IDX: dict[str, int] = {code: idx for idx, code in enumerate(CLASS_CODES)}")
    lines.append("IDX_TO_LABEL: dict[int, str] = {idx: code for idx, code in enumerate(CLASS_CODES)}")
    lines.extend(
        [
            "",
            "",
            "def filename_to_class_code(filepath: str | Path) -> str:",
            '    """Infer class code (VC001..VC052) from filename like A01.wav or VC001.wav."""',
            "    stem = Path(filepath).stem",
            '    vc_match = re.search(r"(VC\\d{3})", stem, re.IGNORECASE)',
            "    if vc_match:",
            "        code = vc_match.group(1).upper()",
            "        if code in VC_LABELS:",
            "            return code",
            '    spk_match = re.match(r"^[A-Za-z]+(\\d{1,3})(?:_.*)?$", stem)',
            "    if spk_match:",
            "        num = int(spk_match.group(1))",
            '        code = f"VC{num:03d}"',
            "        if code in VC_LABELS:",
            "            return code",
            '    raise ValueError(f"Cannot infer VC class code from filename: {filepath}")',
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def inspect_data_directory(data_dir: Path, labels: dict[str, str]) -> list[tuple[str, str, Path]]:
    """Scan data/ structure, naming conventions, and WAV metadata."""
    print("=" * 70)
    print("1. CAU TRUC THU MUC data/")
    print("=" * 70)
    level1 = sorted(data_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    for entry in level1:
        kind = "DIR " if entry.is_dir() else "FILE"
        print(f"  [{kind}] {entry.name}")
        if entry.is_dir():
            level2 = sorted(entry.iterdir(), key=lambda p: p.name.lower())
            print(f"    -> {len(level2)} muc con: {[p.name for p in level2]}")

    train_dir = data_dir / "train"
    speakers = sorted([p for p in train_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    print(f"\nSo luong nguoi noi trong data/train/: {len(speakers)} -> {[s.name for s in speakers]}")

    print("\n10 file mau dau tien o 2 nguoi noi (A, B):")
    for spk_name in [s.name for s in speakers[:2]]:
        spk_files = sorted((train_dir / spk_name).glob("*.wav"))
        print(f"  Speaker {spk_name}: {[f.name for f in spk_files[:10]]}")

    from src.bt4.labels import filename_to_class_code

    wav_records: list[tuple[str, str, Path]] = []
    sr_counter: Counter[int] = Counter()
    ch_counter: Counter[int] = Counter()
    bw_counter: Counter[int] = Counter()
    per_speaker_counts: dict[str, int] = {}
    per_class_counts: Counter[str] = Counter()
    durations: list[tuple[float, str]] = []

    for spk_dir in speakers:
        wavs = sorted(spk_dir.glob("*.wav"))
        per_speaker_counts[spk_dir.name] = len(wavs)
        for wav_path in wavs:
            code = filename_to_class_code(wav_path)
            per_class_counts[code] += 1
            wav_records.append((spk_dir.name, code, wav_path))
            with wave.open(str(wav_path), "rb") as w:
                sr = w.getframerate()
                ch = w.getnchannels()
                bw = w.getsampwidth() * 8
                n_frames = w.getnframes()
            sr_counter[sr] += 1
            ch_counter[ch] += 1
            bw_counter[bw] += 1
            dur = n_frames / sr
            durations.append((dur, f"{spk_dir.name}/{wav_path.name}"))

    dur_arr = np.array([d for d, _ in durations], dtype=np.float64)
    min_dur, min_name = min(durations, key=lambda x: x[0])
    max_dur, max_name = max(durations, key=lambda x: x[0])

    print("\nThong ke metadata WAV:")
    print(f"  Tong so file .wav: {len(wav_records)}")
    print(f"  So file moi nguoi noi: min={min(per_speaker_counts.values())}, max={max(per_speaker_counts.values())}")
    missing_or_extra = {
        c: per_class_counts[c] for c in sorted(labels.keys()) if per_class_counts[c] != len(speakers)
    }
    print(f"  So file moi lop VC001..VC052: min={min(per_class_counts.values())}, max={max(per_class_counts.values())}, bat thuong={missing_or_extra}")
    print(f"  Sample rate (Hz): {dict(sr_counter)}")
    print(f"  So kenh (1=mono, 2=stereo): {dict(ch_counter)}")
    print(f"  Bit depth: {dict(bw_counter)}")
    print(
        f"  Thoi luong (s): min={min_dur:.4f}s ({min_name}), "
        f"mean={dur_arr.mean():.4f}s, median={np.median(dur_arr):.4f}s, "
        f"max={max_dur:.4f}s ({max_name})"
    )
    return wav_records


def summarize_pdf(data_dir: Path) -> None:
    """Print key technical excerpts from the 2017 reference paper PDF."""
    pdfs = sorted(data_dir.glob("BaiBao_2017_Hoa_*.pdf"))
    if not pdfs:
        print("Khong tim thay file PDF bai bao 2017.")
        return
    pdf_path = pdfs[0]
    doc = pymupdf.open(str(pdf_path))
    full_text = "\n".join(page.get_text() for page in doc)
    print("\n" + "=" * 70)
    print(f"2. TOM TAT BAI BAO PDF: {pdf_path.name} ({len(doc)} trang)")
    print("=" * 70)
    for line in full_text.splitlines():
        s = line.strip()
        if any(
            kw in s
            for kw in [
                "16kHz",
                "16-bit",
                "MFCC",
                "39",
                "nState",
                "nMix",
                "đường chéo",
                "99,42%",
                "91,14%",
                "2756",
                "1012",
                "42 người",
                "HTK",
            ]
        ):
            print(f"  - {s}")


def verify_mfcc_pipeline(
    wav_records: list[tuple[str, str, Path]],
    labels: dict[str, str],
    out_csv: Path,
    out_png: Path,
) -> None:
    """Run STE + 39-dim MFCC over 100% WAV files, save CSV stats and sample figure."""
    print("\n" + "=" * 70)
    print("3. KIEM TRA MFCC 39 CHIEU TREN 100% FILE .WAV")
    print("=" * 70)

    class_stats: dict[str, list[dict[str, float | int]]] = defaultdict(list)
    success_count = 0
    fail_records: list[tuple[str, str]] = []
    all_frames: list[int] = []

    for spk, code, wav_path in wav_records:
        try:
            feats, meta = extract_features_from_file(wav_path, cmvn=False)
            assert feats.ndim == 2, f"ndim={feats.ndim}"
            assert feats.shape[1] == 39, f"dims={feats.shape[1]}"
            assert feats.shape[0] > 0, "num_frames == 0"
            assert np.isfinite(feats).all(), "contains NaN or Inf"
            success_count += 1
            all_frames.append(int(feats.shape[0]))
            class_stats[code].append(
                {
                    "raw_dur": float(meta["raw_duration"]),
                    "trimmed_dur": float(meta["trimmed_duration"]),
                    "num_frames": int(meta["num_frames"]),
                }
            )
        except Exception as exc:
            fail_records.append((str(wav_path), str(exc)))

    frames_arr = np.array(all_frames, dtype=np.int32)
    print(f"  Thanh cong: {success_count}/{len(wav_records)} | That bai: {len(fail_records)}")
    if fail_records:
        print(f"  Chi tiet loi: {fail_records[:10]}")
    print(
        f"  So khung T sau cat STE: min={frames_arr.min()}, "
        f"mean={frames_arr.mean():.2f}, median={np.median(frames_arr):.1f}, max={frames_arr.max()}"
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "class_code",
                "label_vi",
                "num_files",
                "mean_raw_dur_s",
                "mean_trimmed_dur_s",
                "min_frames",
                "mean_frames",
                "max_frames",
            ]
        )
        for code in sorted(labels.keys()):
            items = class_stats[code]
            raw_durs = [x["raw_dur"] for x in items]
            trim_durs = [x["trimmed_dur"] for x in items]
            n_frames = [x["num_frames"] for x in items]
            writer.writerow(
                [
                    code,
                    labels[code],
                    len(items),
                    f"{np.mean(raw_durs):.4f}",
                    f"{np.mean(trim_durs):.4f}",
                    int(np.min(n_frames)),
                    f"{np.mean(n_frames):.2f}",
                    int(np.max(n_frames)),
                ]
            )
    print(f"  Da luu bang thong ke: {out_csv}")

    sample_wav = PROJECT_ROOT / "data" / "train" / "A" / "A01.wav"
    sig, sr = load_audio(sample_wav, target_sr=16000)
    trimmed, start_s, end_s = trim_silence_ste(sig, sr, return_bounds=True)
    feats_sample, meta_sample = extract_features_from_file(sample_wav, cmvn=False)

    t_axis = np.arange(len(sig)) / sr
    start_t = start_s / sr
    end_t = end_s / sr

    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.5), dpi=300)

    ax1.plot(t_axis, sig, color="#1f77b4", linewidth=0.7, label="Tín hiệu gốc")
    ax1.axvline(start_t, color="#d62728", linestyle="--", linewidth=1.6, label=f"Biên đầu STE = {start_t:.3f}s")
    ax1.axvline(end_t, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"Biên cuối STE = {end_t:.3f}s")
    ax1.axvspan(start_t, end_t, color="#ffeb99", alpha=0.35, label="Vùng tiếng nói giữ lại")
    ax1.set_title(
        f"Mẫu {sample_wav.relative_to(PROJECT_ROOT)} (VC001 - '{labels['VC001']}') | "
        f"Trước cắt: {meta_sample['raw_duration']:.3f}s -> Sau cắt STE: {meta_sample['trimmed_duration']:.3f}s "
        f"({meta_sample['num_frames']} khung)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Thời gian (giây)")
    ax1.set_ylabel("Biên độ chuẩn hóa")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.5)

    mfcc_img = feats_sample.T  # shape (39, T)
    v_abs = float(np.percentile(np.abs(mfcc_img[1:, :]), 98))
    im = ax2.imshow(
        mfcc_img,
        aspect="auto",
        origin="lower",
        cmap="coolwarm",
        interpolation="nearest",
        vmin=-v_abs,
        vmax=v_abs,
    )
    ax2.axhline(12.5, color="black", linestyle="--", linewidth=1.2)
    ax2.axhline(25.5, color="black", linestyle="--", linewidth=1.2)
    ax2.set_yticks([6, 19, 32])
    ax2.set_yticklabels(["0..12: Static MFCC", "13..25: Delta", "26..38: Delta-Delta"], fontsize=9.5)
    ax2.set_title(
        "Ma trận đặc trưng MFCC 39 chiều (39 x T) sau cắt khoảng lặng STE",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Chỉ số khung thời gian (T)")
    cbar = fig.colorbar(im, ax=ax2, pad=0.015)
    cbar.set_label("Giá trị đặc trưng (clipped theo C1..Delta2)")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Da luu bieu do mau: {out_png}")


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    labels = extract_labels_from_docx(data_dir / "TextLabels.docx")
    labels_path = PROJECT_ROOT / "src" / "bt4" / "labels.py"
    write_labels_module(labels, labels_path)

    print("=" * 70)
    print(f"DA SINH {labels_path.relative_to(PROJECT_ROOT)} (52 NHAN)")
    print("=" * 70)
    for code, vi in labels.items():
        print(f"  {code}: {vi}")

    wav_records = inspect_data_directory(data_dir, labels)
    summarize_pdf(data_dir)
    verify_mfcc_pipeline(
        wav_records,
        labels,
        out_csv=PROJECT_ROOT / "outputs" / "bt4" / "step1_dataset_stats.csv",
        out_png=PROJECT_ROOT / "outputs" / "bt4" / "step1_mfcc_sample.png",
    )


if __name__ == "__main__":
    main()
