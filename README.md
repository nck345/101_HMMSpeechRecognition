# Bài 2: Nhận dạng nguyên âm không phụ thuộc người nói dùng MFCC và K-Means

README hướng dẫn cài đặt, chuẩn bị dữ liệu, chạy chương trình và đọc kết quả của phiên bản `BT2_v2`. Pipeline nhận dạng 5 nguyên âm `/a/`, `/e/`, `/i/`, `/o/`, `/u/` bằng 13 hệ số MFCC và K-Means.

## 1. Cấu trúc thư mục

```text
project/
├── Dataset_vowels/
│   ├── NguyenAmHuanLuyen-16k/
│   │   └── <speaker>/
│   │       ├── a.wav
│   │       ├── e.wav
│   │       ├── i.wav
│   │       ├── o.wav
│   │       └── u.wav
│   └── NguyenAmKiemThu-16k/
│       └── <speaker>/
│           └── a.wav, e.wav, i.wav, o.wav, u.wav
└── BT2_v2/
    ├── README.md
    ├── mfcc_kmeans.py
    ├── segmentation.py
    ├── BT2_pipeline_va_thuyet_trinh_chi_tiet.md
    └── outputs/
        ├── accuracy_summary_K.csv
        ├── test_predictions_K*.csv
        ├── confusion_matrix_K*.csv
        └── các biểu đồ PNG
```

Mỗi thư mục tập dữ liệu chứa thư mục con theo người nói; tên file WAV là nhãn nguyên âm. Có thể đặt `Dataset_vowels` ở thư mục gốc như trên hoặc truyền đường dẫn khác bằng `--dataset-dir`.

## 2. Cài đặt môi trường

Chương trình đã được chạy trong môi trường Python 3.9. Trong `BT2_v2` hiện không có tệp `requirements.txt`; cài các thư viện trực tiếp nếu môi trường chưa có:

```bash
python -m pip install numpy scipy librosa matplotlib scikit-learn
```

## 3. Dữ liệu sử dụng

- Tập huấn luyện local hiện tại: **28 người nói, 140 file WAV** (5 nguyên âm/người).
- Tập kiểm thử local hiện tại: **14 người nói, 70 file WAV**; người nói ở tập test tách khỏi tập train.
- Tần số lấy mẫu: 16 kHz. Mỗi split có 28 file train hoặc 14 file test cho từng nguyên âm.
- Sau phân đoạn, tập train có tổng cộng **1.149 frame MFCC**: `/a/` 234, `/e/` 236, `/i/` 227, `/o/` 240 và `/u/` 212. Đây là số frame đặc trưng, không phải số file ghi âm.

**Lưu ý về phạm vi:** đề thi mô tả BT1–BT3 với 21 người nói, tương ứng 105 file train và 105 file test. Các kết quả trong README này được chạy trên dữ liệu local 140/70 file, không phải đủ 105 file test của đề. Nếu dùng bộ dữ liệu khác, cần chạy lại và cập nhật toàn bộ số liệu, ma trận nhầm lẫn và hình.

## 4. Hướng dẫn chạy chương trình

Từ thư mục gốc của dự án, chạy toàn bộ pipeline:

```bash
python BT2_v2/mfcc_kmeans.py
```

Hoặc chỉ định rõ vị trí tập dữ liệu và thư mục đầu ra:

```bash
python BT2_v2/mfcc_kmeans.py \
  --dataset-dir ./Dataset_vowels \
  --output-dir ./BT2_v2/outputs
```

Một lần chạy thực hiện lần lượt các bước:

1. Đọc WAV, tính STE với khung 25 ms và bước nhảy 10 ms; dùng ngưỡng tương đối 0,05, lấy chuỗi hoạt động dài nhất và chọn 1/3 ở giữa.
2. RMS-normalize vùng ổn định và trích 13 hệ số MFCC (`c0`–`c12`, `n_fft=512`, `win_length=25 ms`, `hop_length=10 ms`).
3. Với từng nguyên âm, fit K-Means độc lập trên pool frame MFCC train với `K=1,2,3,4,5`; cấu hình dùng `random_state=42`, `n_init=20`.
4. Biểu diễn mỗi file test bằng vector trung bình MFCC 13 chiều, so khoảng cách Euclidean với các tâm và ghi dự đoán.
5. Xuất bảng kết quả, dự đoán, ma trận nhầm lẫn và biểu đồ vào thư mục `outputs/`.

Chương trình gộp huấn luyện và đánh giá trong một lần chạy; hiện không lưu một tệp mô hình đã huấn luyện riêng.

## 5. Kết quả đầu ra trong `outputs/`

- `accuracy_summary_K.csv`: số lượng đúng và accuracy train/test theo K; có thêm các cột so sánh thay đổi dự đoán so với K=1.
- `kmeans_training_summary.csv`: số frame train, inertia, inertia/frame và số vòng lặp theo từng nguyên âm, K.
- `test_predictions_K1.csv` … `test_predictions_K5.csv`: nhãn thật, nhãn dự đoán, đúng/sai và khoảng cách cho từng file test.
- `test_predictions_all_K.csv`: kết quả của cả năm K đặt cạnh nhau theo cùng file test.
- `confusion_matrix_K1.csv` … `confusion_matrix_K5.csv` và `fig4_confusion_matrix_K1.png` … `fig4_confusion_matrix_K5.png`: ma trận nhầm lẫn cho từng K.
- `fig1_segmentation_stable_region.png`: minh họa STE, vùng hoạt động và vùng 1/3 giữa.
- `fig2_five_vowel_mfcc_vectors.png`: năm vector MFCC đại diện của các nguyên âm trên cùng hình.
- `fig2b_fft_vs_mfcc_same_frame.png`: FFT và MFCC trên cùng một frame để minh họa hai biểu diễn.
- `fig3_accuracy_vs_K_and_FFT.png`: accuracy MFCC theo K và baseline FFT GitHub để tham khảo.
- `fig5_pca_clusters_K1.png` … `fig5_pca_clusters_K5.png`: frame train và tâm K-Means được chiếu lên PCA.
- `fig5_pca_test_file_means_K1.png`, `fig5_pca_test_file_means_K3.png`: vector MFCC trung bình từng file test cùng các tâm train ở K=1 và K=3. Mỗi chấm là một file; màu là nhãn thật, không phải nhãn dự đoán.
- `fig6_kmeans_training_inertia.png`, `fig9_kmeans_convergence.png`: inertia theo K và mức giảm độ phân tán theo giới hạn vòng lặp.
- `fig7_train_test_comparison.png`, `fig8_train_test_by_vowel.png`: phân bố MFCC trung bình theo file của train/test, tổng hợp và tách theo từng nguyên âm.
- `fft_baseline_github.csv`: số liệu FFT baseline được dùng trong biểu đồ so sánh.

## 6. Kết quả thực nghiệm

Bảng dưới đây dùng tập test local gồm 70 file. K=1 được giữ làm mốc một tâm cho mỗi nguyên âm; các cấu hình K-Means nâng cao cần khảo sát là K=2, 3, 4 và 5.

| K | Số tâm tổng | Train đúng / 140 | Train (%) | Test đúng / 70 | Test (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 | 123 | 87,86 | 64 | **91,43** |
| 2 | 10 | 130 | 92,86 | 62 | 88,57 |
| 3 | 15 | 131 | 93,57 | 57 | 81,43 |
| 4 | 20 | 135 | 96,43 | 61 | 87,14 |
| 5 | 25 | 135 | 96,43 | 62 | 88,57 |

K=1 đạt accuracy cao nhất trong toàn bộ các cấu hình đã chạy. Trong nhóm K=2..5, K=2 và K=5 đồng hạng 62/70; chương trình chọn K=2 khi hòa vì chỉ dùng 10 tâm thay vì 25. Vì vậy cần phân biệt “cao nhất toàn bộ” (K=1) với “được chọn trong nhóm K=2..5” (K=2).

Với K=2, `/u/` được nhận dạng đúng 14/14; `/e/` có accuracy thấp nhất, 11/14. Các lỗi gồm `/e/` thành `/a/` một lần và thành `/o/` hai lần; `/a/` thành `/o/` hai lần; `/o/` thành `/a/` hai lần; `/i/` thành `/u/` một lần. Xem `confusion_matrix_K2.csv` và `fig4_confusion_matrix_K2.png` để biết đầy đủ.

Accuracy train ở đây là đánh giá lại trên những file đã dùng để xây dựng tâm, nên không phải phép đo độc lập. Inertia giảm khi K tăng phản ánh cụm train chặt hơn, không đồng nghĩa accuracy test tăng. Trên split hiện tại, test accuracy không tăng đều theo K; các nhận xét này chỉ áp dụng cho dữ liệu và pipeline đã chạy.

**Lưu ý phương pháp:** chương trình so sánh các K bằng accuracy trên tập test hiện có, vì vậy kết quả K tốt nhất trong nhóm là mô tả trên split này, không phải lựa chọn siêu tham số độc lập trên validation. Nếu cần đánh giá tổng quát hóa nghiêm ngặt, hãy chọn K bằng validation/CV tách theo người nói rồi chỉ đánh giá test sau khi đã chốt K.
