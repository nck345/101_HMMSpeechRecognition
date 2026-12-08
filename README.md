# Bài 3: Nhận dạng nguyên âm không phụ thuộc người nói dùng MFCC và GMM-HMM

Hướng dẫn cài đặt, huấn luyện, lựa chọn siêu tham số và kiểm thử cho Bài tập 3.

## 1. Cấu trúc thư mục

```text
101_HMMSpeechRecognition/
├── README.md
├── requirements.txt
├── bt3_features.py
├── bt3_train_cv.py
├── bt3_eval_viterbi.py
├── datasets/
│   └── Dataset_vowels/
│       ├── NguyenAmHuanLuyen-16k/
│       └── NguyenAmKiemThu-16k/
├── models/
│   └── bt3_best_model.pkl
└── outputs/
    ├── bt3_cv_results.csv
    ├── bt3_cv_heatmap.png
    ├── bt3_em_convergence.png
    ├── bt3_2d_gmm_states.png
    ├── bt3_test_predictions.csv
    ├── bt3_confusion_matrix.png
    └── bt3_viterbi_5samples.png
```

## 2. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

## 3. Dữ liệu sử dụng

- `datasets/Dataset_vowels/NguyenAmHuanLuyen-16k`: tập huấn luyện gồm 28 người nói với 140 file `.wav` ở tần số lấy mẫu 16 kHz cho 5 nguyên âm `/a/`, `/e/`, `/i/`, `/o/`, `/u/`.
- `datasets/Dataset_vowels/NguyenAmKiemThu-16k`: tập kiểm thử gồm 14 người nói với 70 file `.wav` ở tần số lấy mẫu 16 kHz.

## 4. Hướng dẫn chạy chương trình

Bước 1, chạy huấn luyện, lựa chọn mô hình qua 4-fold Cross-Validation tách theo người nói trên đủ 27 tổ hợp `{N_MFCC, nStates, nMixes}` với `N_MFCC` thuộc `{13, 26, 39}`, `nStates` thuộc `{3, 4, 5}`, `nMixes` thuộc `{1, 2, 3}`, sau đó re-train mô hình tối ưu trên toàn bộ tập huấn luyện và lưu tại `models/bt3_best_model.pkl`:

```bash
python bt3_train_cv.py
```

Bước 2, nạp mô hình đã lưu để đánh giá trên 70 file kiểm thử, xuất ma trận nhầm lẫn và trực quan hóa chuỗi trạng thái tối ưu bằng thuật toán Viterbi trên 5 mẫu ngẫu nhiên:

```bash
python bt3_eval_viterbi.py
```

## 5. Kết quả đầu ra trong `outputs/`

- `bt3_cv_results.csv` và `bt3_cv_heatmap.png`: độ chính xác 4-fold Cross-Validation của cả 27 bộ siêu tham số.
- `bt3_em_convergence.png`: đường cong hội tụ log-likelihood của thuật toán EM qua các vòng lặp cho 5 mô hình nguyên âm.
- `bt3_2d_gmm_states.png`: trực quan hóa phân bố đặc trưng 5 nguyên âm và tâm các state GMM trên không gian 2D.
- `bt3_test_predictions.csv`: dự đoán nhãn nguyên âm, kết quả đúng sai và điểm log-likelihood của từng file kiểm thử.
- `bt3_confusion_matrix.png`: ma trận nhầm lẫn của mô hình tối ưu trên tập kiểm thử có đánh dấu nguyên âm nhận dạng đúng nhiều nhất và sai nhiều nhất.
- `bt3_viterbi_5samples.png`: trực quan hóa chuỗi trạng thái Viterbi trên 5 mẫu kiểm thử ngẫu nhiên.

## 6. Kết quả thực nghiệm

- Cấu hình tối ưu qua 4-fold Cross-Validation tách theo người nói: `N_MFCC = 26`, `nStates = 4`, `nMixes = 1`.
- Độ chính xác Cross-Validation trung bình: 91.43%, độ lệch chuẩn 4.04%.
- Độ chính xác trên tập kiểm thử 14 người nói: 97.14% với 68 trên 70 file nhận dạng đúng.
- Nguyên âm đúng tuyệt đối 14 trên 14 mẫu gồm `/e/`, `/i/`, `/u/`; `/a/` và `/o/` nhầm lẫn chéo 1 mẫu mỗi lớp.
