# Bài 4: Nhận dạng tiếng nói rời rạc không phụ thuộc người nói dùng MFCC và GMM-HMM

Hướng dẫn cài đặt, huấn luyện, lựa chọn siêu tham số và đánh giá cho Bài tập 4 trên tập dữ liệu 52 từ lệnh tiếng Việt.

## 1. Cấu trúc thư mục

```text
101_HMMSpeechRecognition/
├── .gitignore
├── README.md
├── requirements.txt
├── bt4_features.py
├── bt4_train_cv.py
├── bt4_eval_viterbi.py
├── datasets/
│   └── Dataset_NhanDangTuRoiRac/
│       ├── TextLabels.docx
│       └── train/
│           ├── A/ ... T/ (20 người nói, 52 từ/người)
├── models/
│   └── bt4_best_model.pkl
└── outputs/
    ├── bt4_cv_results.csv
    ├── bt4_cv_heatmap.png
    ├── bt4_em_convergence.png
    ├── bt4_2d_words_states.png
    ├── bt4_oof_predictions.csv
    ├── bt4_oof_confusion_matrix.png
    ├── bt4_oof_top_errors.csv
    ├── bt4_val_fold0_predictions.csv
    ├── bt4_val_fold0_confusion_matrix.png
    ├── bt4_val_fold0_top_errors.csv
    └── bt4_viterbi_5samples.png
```

## 2. Cài đặt môi trường

```bash
pip install -r requirements.txt
```

## 3. Dữ liệu sử dụng

- `datasets/Dataset_NhanDangTuRoiRac/TextLabels.docx`: bảng ánh xạ mã lệnh `VC001` đến `VC052` sang 52 từ tiếng Việt từ `Chủ` đến `Thổ địa`.
- `datasets/Dataset_NhanDangTuRoiRac/train`: tập huấn luyện gồm 20 người nói từ `A` đến `T`, mỗi người đọc 52 từ rời rạc ở tần số lấy mẫu 16 kHz, tổng cộng 1040 file `.wav`.

## 4. Hướng dẫn chạy chương trình

Bước 1, chạy huấn luyện và đánh giá 5-fold GroupKFold theo người nói với `N_MFCC = 39` cố định trên các cấu hình `nStates` thuộc `{3, 4, 5, 6, 7, phon}` và `nMixes` thuộc `{1, 2, 3}`, sau đó re-train mô hình tối ưu trên toàn bộ 1040 mẫu của 20 người nói và lưu tại `models/bt4_best_model.pkl`:

```bash
python bt4_train_cv.py
```

Bước 2, chạy đánh giá và trực quan hóa Viterbi. Khi chưa truyền thư mục kiểm thử riêng, script tự động đánh giá trên Fold 0 độc lập người nói bằng mô hình huấn luyện trên 16 người nói còn lại:

```bash
python bt4_eval_viterbi.py
```

Khi có tập kiểm thử đầu buổi thi, truyền đường dẫn qua tham số `--test_dir` để đánh giá toàn bộ 52 mô hình đã re-train trên tập dữ liệu kiểm thử mới:

```bash
python bt4_eval_viterbi.py --test_dir duong_dan_thu_muc_test
```

## 5. Kết quả thực nghiệm

- Cấu hình tối ưu qua 5-fold Cross-Validation tách theo người nói: `N_MFCC = 39`, `nStates = phon` tỷ lệ theo cấu trúc âm vị từ 3 đến 7 trạng thái, `nMixes = 2` với ma trận hiệp phương sai đường chéo.
- Độ chính xác 5-fold Cross-Validation trung bình đạt 80.96%, độ lệch chuẩn 9.15% trên toàn bộ 1040 mẫu độc lập người nói.
- Đánh giá trên Fold 0 độc lập gồm 4 người nói với 208 mẫu đạt 88.46%, tương ứng 184 mẫu dự đoán đúng.
- Từ đạt độ chính xác Out-Of-Fold cao nhất là `52 Thổ địa` với 20 trên 20 mẫu đúng; từ có nhiều nhầm lẫn nhất là `15 Tăng` với 11 trên 20 mẫu đúng.
