"""Auto-generated 52-class Vietnamese command labels for BT4 from data/TextLabels.docx."""

from __future__ import annotations

import re
from pathlib import Path

VC_LABELS: dict[str, str] = {
    "VC001": 'Chủ',
    "VC002": 'Về',
    "VC003": 'Vào',
    "VC004": 'Tải',
    "VC005": 'Đầu',
    "VC006": 'Cuối',
    "VC007": 'Kế',
    "VC008": 'Trước',
    "VC009": 'Dừng',
    "VC010": 'Ngừng',
    "VC011": 'Đọc',
    "VC012": 'Tiếp',
    "VC013": 'Lui',
    "VC014": 'Tới',
    "VC015": 'Tăng',
    "VC016": 'To',
    "VC017": 'Giảm',
    "VC018": 'Nhỏ',
    "VC019": 'Lại',
    "VC020": 'Lặp',
    "VC021": 'Nhanh',
    "VC022": 'Chậm',
    "VC023": 'Lưu',
    "VC024": 'Xóa',
    "VC025": 'Hủy',
    "VC026": 'Chạy',
    "VC027": 'Xong',
    "VC028": 'Đúng',
    "VC029": 'Sai',
    "VC030": 'Giúp',
    "VC031": 'Giờ',
    "VC032": 'Ngày',
    "VC033": 'Tươi',
    "VC034": 'Có',
    "VC035": 'Không',
    "VC036": 'Mục',
    "VC037": 'Bài',
    "VC038": 'Một',
    "VC039": 'Hai',
    "VC040": 'Ba',
    "VC041": 'Bốn',
    "VC042": 'Năm',
    "VC043": 'Sáu',
    "VC044": 'Bảy',
    "VC045": 'Tám',
    "VC046": 'Chín',
    "VC047": 'A',
    "VC048": 'E',
    "VC049": 'I',
    "VC050": 'O',
    "VC051": 'U',
    "VC052": 'Thổ địa',
}

CLASS_CODES: list[str] = list(VC_LABELS.keys())
LABEL_TO_IDX: dict[str, int] = {code: idx for idx, code in enumerate(CLASS_CODES)}
IDX_TO_LABEL: dict[int, str] = {idx: code for idx, code in enumerate(CLASS_CODES)}


def filename_to_class_code(filepath: str | Path) -> str:
    """Infer class code (VC001..VC052) from filename like A01.wav or VC001.wav."""
    stem = Path(filepath).stem
    vc_match = re.search(r"(VC\d{3})", stem, re.IGNORECASE)
    if vc_match:
        code = vc_match.group(1).upper()
        if code in VC_LABELS:
            return code
    spk_match = re.match(r"^[A-Za-z]+(\d{1,3})(?:_.*)?$", stem)
    if spk_match:
        num = int(spk_match.group(1))
        code = f"VC{num:03d}"
        if code in VC_LABELS:
            return code
    raise ValueError(f"Cannot infer VC class code from filename: {filepath}")
