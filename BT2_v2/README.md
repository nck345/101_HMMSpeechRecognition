# Bài 2 v2 — MFCC + K-Means với cách phân đoạn của BT1 GitHub

`BT2_v2` là bản độc lập cho Bài 2, dùng cách phân đoạn STE fixed-threshold của baseline BT1 trên GitHub. Bài 2 gốc trong `BT2_MFCC_KMeans` không bị thay đổi.

## Khác biệt so với BT2 gốc

- Dùng STE trên khung 25 ms, bước 10 ms; chuẩn hóa năng lượng theo giá trị cực đại.
- Dùng ngưỡng tương đối cố định `STE >= 0.05`.
- Chọn chuỗi frame hoạt động liên tục dài nhất, rồi lấy 1/3 giữa theo chỉ số frame, như `segment_vowel` trong repo BT1 của bạn.
- MFCC lấy từ đoạn waveform bao phủ đúng các frame 1/3 giữa đã chọn. Với các file WAV đủ dài, các frame MFCC vì thế có cùng mốc bắt đầu và bước dịch với các frame phân đoạn.

Các bước trích MFCC dùng 13 hệ số, RMS-normalize đoạn ổn định, `n_fft=512`, `win_length=25 ms`, `hop_length=10 ms`. Mỗi file test được đại diện bởi **một vector MFCC trung bình 13 chiều**. Khi K=1, vector này được so với một prototype của từng nguyên âm. Khi K=2..5, K-Means được fit riêng cho từng nguyên âm trên tất cả frame MFCC ổn định của tập train; vector test được so Euclidean với toàn bộ `5 × K` tâm, và nhãn của tâm gần nhất là dự đoán.

Dataset local hiện tại có 28 người/140 file train và 14 người/70 file test. Do đó các kết quả dưới đây là trên 70 file test local; không ghi như thể đã chạy 105 file test của đề.

## Kết quả hiện tại

| K | Mô hình | Số tâm tổng | Đúng / tổng | Accuracy |
|---:|---|---:|---:|---:|
| 1 | MFCC trung bình (baseline) | 5 | 64/70 | 91.43% |
| 2 | MFCC + K-Means | 10 | 62/70 | 88.57% |
| 3 | MFCC + K-Means | 15 | 57/70 | 81.43% |
| 4 | MFCC + K-Means | 20 | 61/70 | 87.14% |
| 5 | MFCC + K-Means | 25 | 62/70 | 88.57% |

K=2 và K=5 đồng hạng tốt nhất trong nhóm nâng cao; code chọn K=2 khi hòa để ưu tiên mô hình ít tâm hơn. K=1 vẫn là accuracy cao nhất toàn bộ các cấu hình, nhưng đề yêu cầu confusion matrix tốt nhất trong K=2..5 nên ma trận được xuất cho K=2.

K=1 đúng nhiều hơn K-Means tốt nhất 2 file (64 so với 62); trong nhóm K-Means, tăng K không làm accuracy tăng đều, và K=2/K=5 hòa ở 62/70. Với ma trận K=2, `/u/` đúng 14/14; `/e/` có nhiều lỗi nhất (3/14). Lỗi quan sát được chủ yếu là `/a/`↔`/o/` và `/e/`→`/o/`. Đây là phân tích mô tả 70 file hiện có, không khái quát thành đặc tính chung của các nguyên âm.

Điểm FFT trên biểu đồ được lấy từ **baseline chưa tuning của repo BT1 trên GitHub**, không phải kết quả FFT tính lại bởi v2:

| NFFT | Đúng / tổng | Accuracy |
|---:|---:|---:|
| 512 | 58/70 | 82.86% |
| 1024 | 59/70 | 84.29% |
| 2048 | 59/70 | 84.29% |

Nguồn: [`step3_accuracy_summary.csv`](https://github.com/nck345/101_HMMSpeechRecognition/blob/bt1-fft/results/step3_accuracy_summary.csv). Các số này cũng được lưu trong `outputs/fft_baseline_github.csv` để biểu đồ có nguồn truy xuất rõ ràng.

V2 kế thừa **quy tắc phân đoạn** của repo BT1, không sao chép toàn bộ pipeline FFT. So khớp K≥2 dùng một vector test trung bình với 5×K tâm, đúng cách so vector được mô tả trong phần nâng cao của đề. K=2 và K=5 hiện cùng đạt 62/70; confusion matrix được chọn cho K=2 theo tie-break ít tâm hơn.

Phép so sánh FFT/MFCC vẫn không đồng nhất tuyệt đối ở mọi chi tiết: GitHub BT1 peak-normalize waveform, trung bình các kênh và dùng Hamming; BT2 v2 chọn kênh đầu nếu WAV nhiều kênh, RMS-normalize đoạn ổn định và dùng Hann mặc định của librosa. Trình bày accuracy FFT như baseline tham chiếu, không kết luận MFCC luôn vượt FFT.

Các đầu ra bắt buộc và bổ sung nằm trong `outputs/`:

- `test_predictions_K2.csv`: dự đoán/Đúng-Sai cho từng file test của K tốt nhất trong K=2..5.
- `accuracy_summary_K.csv`: accuracy K=1..5, N_MFCC=13.
- `fig2_five_vowel_mfcc_vectors.png`: năm vector MFCC trên cùng một hình.
- `confusion_matrix_K2.csv`, `fig4_confusion_matrix_K2.png`: ma trận và hình highlight lớp nhận đúng/sai nhiều nhất.

## Hình so sánh FFT và MFCC

`outputs/fig2b_fft_vs_mfcc_same_frame.png` dùng cùng một frame 25 ms ở vùng ổn định của mẫu train `/a/`, rồi vẽ phổ FFT và 13 hệ số MFCC ở hai trục riêng. Hình minh họa trực tiếp đầu ra của hai nhánh, không chồng các giá trị có số chiều/thang đo khác nhau.

## Chạy

Từ thư mục dự án:

```bash
python BT2_v2/mfcc_kmeans.py
```

Hoặc chỉ định rõ dataset và thư mục output:

```bash
python BT2_v2/mfcc_kmeans.py --dataset-dir ./Dataset_vowels --output-dir ./BT2_v2/outputs
```

Kết quả được lưu trong `BT2_v2/outputs/`. So sánh v2 với BT1 chỉ có ý nghĩa khi BT1 cũng dùng cùng VAD fixed-threshold này; accuracy BT1 local cũ dùng VAD thích nghi nên không thay thế được baseline FFT mới được tính trong đồ thị của v2.
