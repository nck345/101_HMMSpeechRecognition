# Bài 4: Nhận dạng 52 từ tiếng Việt bằng MFCC và GMM-HMM

Hướng dẫn cài đặt, validation, chạy kiểm thử và đọc các kết quả hiện có của Bài 4. Hệ thống mô hình hóa từng từ bằng một GMM-HMM trái-phải, rồi chọn nhãn có log-likelihood lớn nhất cho chuỗi MFCC đầu vào.

## 1. Cấu trúc thư mục

```text
BT4/
├── README.md
├── requirements.txt
├── hmm_word_recognition.py
├── test_hmm_word_recognition.py
├── word_labels.csv
├── TextLabels.docx
├── train/
│   └── <speaker>/
│       ├── <speaker>01.wav
│       ├── ...
│       └── <speaker>52.wav
├── test/                         # chưa có dữ liệu test chính thức
├── outputs/
│   ├── best_params.json
│   ├── validation_accuracy_GMMHMM.csv
│   ├── validation_predictions_best.csv
│   ├── validation_confusion_matrix_best.csv
│   └── models/                   # mô hình sau khi chạy validation
└── outputs_baseline_12mfcc_logrms/
    └── kết quả pipeline MFCC baseline trước đây
```

`word_labels.csv` ánh xạ chỉ số 01–52 trong tên file sang nhãn VC001–VC052 và tên từ tiếng Việt. Các thư mục kết quả được tạo/cập nhật khi chạy chương trình.

## 2. Cài đặt môi trường

Từ thư mục `BT4`, cài các gói trong `requirements.txt` và chạy bộ kiểm thử:

```bash
python -m pip install -r requirements.txt
python -m unittest -v
```

Nếu dùng virtualenv `.venv` ở thư mục gốc dự án:

```bash
../.venv/bin/python -m pip install -r requirements.txt
../.venv/bin/python -m unittest -v
```

## 3. Dữ liệu sử dụng

- Tập train hiện có **1.040 file WAV**, gồm 20 người nói từ A đến T; mỗi người đọc đủ 52 từ.
- Dữ liệu được tổ chức theo `train/<speaker>/<speaker><word-number>.wav`, ví dụ `train/A/A01.wav`.
- WAV được đọc, chuyển mono nếu cần và resample về 16 kHz. Nhãn từ được lấy từ số ở cuối tên file, không suy ra từ tên thư mục speaker.
- **Chưa có tập test chính thức của giảng viên** trong thư mục hiện tại. Vì vậy, kết quả đang lưu là validation out-of-fold, không phải accuracy test độc lập.

Khi có test có nhãn, đặt theo cấu trúc `test/<speaker>/<speaker><word-number>.wav` với đủ 52 từ cho mỗi người nói, hoặc truyền đường dẫn test khác. Tên file phải có chỉ số từ 01–52 để chương trình xác định nhãn thật và tính accuracy/confusion matrix. Nếu dữ liệu test không có nhãn trong tên file, cần bổ sung cách cung cấp nhãn trước khi dùng chế độ đánh giá hiện tại.

## 4. Hướng dẫn chạy chương trình

### Chọn cấu hình bằng 5-fold validation

Từ thư mục `BT4`, chạy:

```bash
python hmm_word_recognition.py \
  --mode validate --train-dir train --cv-folds 5 --max-iter 30
```

Lệnh này chạy grid `nStates={3,4,5,6,7}` và `nMixes={1,2,3}` với 39 chiều MFCC. `GroupKFold` chia theo speaker để một người nói không đồng thời xuất hiện ở train và validation. Nếu cấu hình đồng hạng, ưu tiên ít state hơn rồi ít mixture hơn. Sau khi chọn cấu hình, chương trình lưu tham số và huấn luyện lại 52 mô hình trên toàn bộ tập train.

### Đánh giá trên tập test có nhãn

Chạy validation trước để tạo `outputs/best_params.json`, đặt dữ liệu test theo cấu trúc ở mục 3, sau đó chạy:

```bash
python hmm_word_recognition.py \
  --mode test --train-dir train --test-dir test
```

Chế độ test dùng cấu hình đã chọn, fit lại mô hình trên toàn bộ train rồi mới chấm điểm test. Có thể truyền `--max-iter` để ghi đè số vòng EM đã lưu.

### Tóm tắt pipeline

1. Tính RMS trên khung 25 ms, bước 10 ms; dùng ngưỡng 5% RMS cực đại, giữ từ frame hoạt động đầu tiên đến cuối cùng và thêm một frame đệm mỗi phía.
2. Trích 13 MFCC tĩnh C0–C12, delta và delta-delta thành chuỗi 39 chiều. Trừ trung bình theo thời gian của MFCC tĩnh trong từng utterance; `StandardScaler` chỉ fit trên dữ liệu train của fold tương ứng.
3. Với mỗi từ, huấn luyện GMM-HMM trái-phải bằng Baum–Welch/EM; mỗi state có thể tự lặp hoặc chuyển sang state kế tiếp, Gaussian covariance đường chéo. Prior và variance floor giúp hạn chế suy biến khi mixture có ít frame.
4. Chấm chuỗi quan sát dưới cả 52 mô hình và dự đoán nhãn có `score(sequence)`/log P(O|λ) cao nhất. Viterbi dùng để minh họa đường trạng thái tối ưu, không thay thế bước phân loại bằng likelihood.

## 5. Kết quả đầu ra trong `outputs/`

### Sau validation

- `validation_accuracy_GMMHMM.csv`, `fig_validation_accuracy_GMMHMM.png`: accuracy pooled out-of-fold cho 15 cấu hình.
- `best_params.json`: cấu hình được chọn cùng số vòng EM và kết quả validation.
- `validation_predictions_best.csv`, `validation_confusion_matrix_best.csv`, `fig_validation_confusion_matrix_best.png`: dự đoán và confusion matrix out-of-fold của cấu hình tốt nhất.
- `fig_bt4_pipeline.png`, `fig_word_silence_trimming.png`: sơ đồ pipeline và minh họa cắt khoảng lặng.
- `fig_mfcc_2d_word_space.png`: mỗi điểm là một utterance, hai trục là trung bình MFCC tĩnh C0/C1, màu là từ. Hình chỉ minh họa hai chiều; mô hình dùng chuỗi 39 chiều và thứ tự thời gian.
- `fig_hmm_topology_best.png`, `fig_em_convergence_best_word.png`, `fig_em_convergence_all_words.png`: topology, log-likelihood EM của từ minh họa và của các mô hình.
- `training_diagnostics_best.csv`, `em_log_likelihood_history_best.csv`: số vòng EM, biến thiên likelihood cuối và lịch sử likelihood theo vòng.
- `models/VC001.pkl` … `models/VC052.pkl`, `models/scaler.pkl`, `models/manifest.json`: 52 mô hình đã train lại trên toàn bộ train, scaler chung và manifest nhãn.

### Sau khi chạy test

- `test_predictions_HMM.csv`, `test_metrics.json`: dự đoán, likelihood thắng, đúng/sai và accuracy.
- `test_confusion_matrix.csv`, `fig_test_confusion_matrix.png`: confusion matrix test.
- `viterbi_test_samples.csv`, `viterbi_state_paths.csv`, `fig_viterbi_test_samples.png`: đường trạng thái Viterbi trên các mẫu test minh họa.

Các kết quả với cách biểu diễn cũ (12 MFCC C1–C12 + log-RMS) được giữ riêng trong `outputs_baseline_12mfcc_logrms/`; không trộn dự đoán hoặc mô hình giữa hai pipeline.

## 6. Kết quả thực nghiệm

Với 13 MFCC C0–C12 cùng delta và delta-delta, cấu hình được chọn trên validation 5-fold theo speaker là `nStates=6`, `nMixes=3`, đạt **799/1.040 = 76,83%** pooled out-of-fold (độ lệch chuẩn accuracy giữa 5 fold là 5,12 điểm phần trăm). Đây là điểm cao nhất trong grid được thử, không phải kết quả test độc lập.

| nStates | nMixes=1 | nMixes=2 | nMixes=3 |
|---:|---:|---:|---:|
| 3 | 58,75% | 69,42% | 74,52% |
| 4 | 61,83% | 72,02% | 74,81% |
| 5 | 66,54% | 71,44% | 76,25% |
| 6 | 67,69% | 74,52% | **76,83%** |
| 7 | 67,31% | 75,38% | 75,77% |

Theo confusion matrix out-of-fold, **Lui, Đúng, Thổ địa** đúng 19/20 mẫu mỗi từ; **Tới** thấp nhất với 11/20, còn **E** và **To** đúng 12/20. Các nhầm lẫn lặp lại nhiều nhất là **E → A (5 mẫu)**, **Sai → Xóa (4 mẫu)** và **Tới → Tươi (4 mẫu)**. Đây là các quan sát trên bộ dữ liệu hiện có, không đủ để kết luận nguyên nhân âm học nếu chưa nghe và phân tích các mẫu lỗi.

Biểu đồ C0–C1 có các điểm chồng lấn vì chỉ thể hiện 2/39 chiều và bỏ qua thứ tự thời gian; không dùng hình này thay cho accuracy hay confusion matrix. Với cấu hình được chọn huấn luyện lại trên toàn train, 5/52 mô hình dừng trước giới hạn 30 vòng EM và 47/52 chạm giới hạn. Vì vậy không nên khẳng định toàn bộ mô hình đã hội tụ theo tolerance; xem `final_log_likelihood_delta` và `stopped_before_max_iter` trong diagnostics.

Baseline trước đây (12 MFCC + log-RMS) đạt 805/1.040 = 77,40% ở 6 state/3 mixtures theo cùng CV protocol; pipeline hiện tại đạt 799/1.040 = 76,83%, chênh lệch −0,58 điểm phần trăm trên lần chạy này. Đây là so sánh thực nghiệm giữa hai cách biểu diễn trên bộ dữ liệu hiện tại, không chứng minh cách dùng C0 kém hơn nói chung.

### Tài liệu tham khảo

1. Hòa et al., bài báo CITA 2017 về nhận dạng từ rời rạc bằng HMM, có trong `BaiBao_2017_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf`. Bài báo dùng dữ liệu/cấu hình khác nên không dùng số liệu của bài báo làm kết quả BT4.
2. [tunghia1890/101_HMMSpeechRecognition](https://github.com/tunghia1890/101_HMMSpeechRecognition), tham khảo cấu trúc huấn luyện theo nhãn, HMM score và phân đoạn silence; BT4 được triển khai lại cho 52 từ, 39 chiều và validation tách theo speaker.
3. `Tai lieu tham khao/Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf`, tài liệu tham khảo về xử lý tiếng nói và RMS-frame.
