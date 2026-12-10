# Báo cáo giai đoạn 1 — BT4 nhận dạng từ đơn bằng MFCC và GMM-HMM

## 1. Mục đích báo cáo

Tài liệu này tổng hợp trạng thái hiện tại của BT4 để cả nhóm thống nhất về dữ liệu, pipeline, cách huấn luyện và cách diễn giải kết quả trước khi nhận tập test của giảng viên. Các kết quả định lượng dưới đây là **speaker-wise cross-validation trên tập train**, không phải kết quả test chính thức.

## 2. Bài toán và dữ liệu hiện có

BT4 nhận dạng một từ tiếng Việt được đọc riêng lẻ. Mỗi utterance được chấm điểm dưới 52 mô hình từ; nhãn có log-likelihood cao nhất là dự đoán.

- Tập train hiện có: **1.040 WAV**, gồm 20 người nói A–T, mỗi người có đủ 52 từ.
- Mã số ở cuối tên file (01–52) được ánh xạ sang từ qua [`word_labels.csv`](word_labels.csv), đối chiếu với `TextLabels.docx`.
- Thư mục test do giảng viên cung cấp **chưa có** trong workspace.
- Hệ quả: hiện có thể chọn siêu tham số bằng validation và phân tích lỗi out-of-fold; chưa thể báo cáo accuracy/confusion matrix test hoặc Viterbi của 5 mẫu test.

## 3. Pipeline tổng quan

![Pipeline BT4](outputs/fig_bt4_pipeline.png)

Sơ đồ đã được mở rộng để ghi hình dạng dữ liệu trong từng bước. Ký hiệu `[T,39]` nghĩa là `T` frame theo thời gian, mỗi frame có 39 chiều; `T` thay đổi theo độ dài phát âm.

```text
WAV có một từ và khoảng lặng
  → mono, resample 16 kHz
  → phát hiện vùng hoạt động và cắt khoảng lặng hai đầu
  → trích chuỗi đặc trưng MFCC 39 chiều theo frame
  → chuẩn hóa theo train của fold
  → huấn luyện 52 GMM-HMM trái-phải, mỗi mô hình ứng với một từ
  → chấm chuỗi test dưới cả 52 mô hình
  → dự đoán từ có log P(O | mô hình) lớn nhất
```

Nhận dạng từ và giải mã Viterbi là hai việc khác nhau:

- **Nhận dạng từ:** so sánh log-likelihood của chuỗi quan sát dưới 52 mô hình và chọn mô hình lớn nhất.
- **Viterbi:** sau khi đã chọn một mô hình từ, tìm chuỗi trạng thái ẩn có xác suất cao nhất bên trong mô hình đó. Đây là phần trực quan hóa đường đi state, không phải quy tắc chọn nhãn từ.

## 4. Tiền xử lý và trích đặc trưng

### 4.1 Chuẩn hóa tín hiệu và phân đoạn

1. Đọc WAV; nếu có nhiều kênh thì trộn thành mono, sau đó resample về **16 kHz**.
2. Tính RMS theo frame **25 ms**, bước nhảy **10 ms**.
3. Dùng ngưỡng hoạt động bằng **5% RMS lớn nhất** để tìm vùng có tiếng nói.
4. Giữ từ frame hoạt động đầu tiên đến frame hoạt động cuối cùng, thêm một frame đệm ở mỗi đầu. Cách cắt này nhằm bỏ hai khoảng lặng ngoài từ nhưng giữ lại các đoạn đóng/ngắt âm nằm bên trong từ.

Minh họa phân đoạn hiện có: [`fig_word_silence_trimming.png`](outputs/fig_word_silence_trimming.png).

### 4.2 MFCC 39 chiều

Ở mỗi frame, lấy **13 hệ số MFCC C0–C12** làm vector tĩnh. Tính thêm:

- Delta: thay đổi bậc một theo thời gian — 13 chiều.
- Delta-delta: thay đổi bậc hai — 13 chiều.

Vì vậy mỗi frame có `13 + 13 + 13 = 39` chiều. Hệ thống giữ nguyên chuỗi frame, không lấy một vector trung bình duy nhất cho cả từ, để HMM còn sử dụng thông tin biến đổi theo thời gian.

Trong mỗi utterance, code trừ trung bình theo thời gian của từng chiều. Sau đó `StandardScaler` được fit **chỉ trên các utterance thuộc phần train của fold**, rồi áp dụng cho validation fold. Khi huấn luyện mô hình cuối, scaler được fit lại trên toàn bộ train.

Hình [`fig_mfcc_2d_word_space.png`](outputs/fig_mfcc_2d_word_space.png) chỉ vẽ trung bình hai chiều MFCC tĩnh C0 và C1. Đây là hình minh họa, không phải đặc trưng đầy đủ mà HMM dùng: mô hình thực tế dùng chuỗi 39 chiều và thứ tự thời gian.

### 4.3 Hình dạng dữ liệu qua từng bước

Bảng dưới dùng một file thật `train/A/A01.wav` để minh họa. Với file này, sample rate ban đầu đã là 16 kHz nên số sample không đổi ở bước resample.

| Bước | Hình dạng/giá trị | Ý nghĩa |
|---|---|---|
| WAV gốc | `(27.640,)`, `int16`, 16 kHz | 27.640 sample âm thanh mono |
| Sau `load_audio` | `(27.640,)`, `float64` | Biên độ đã đổi sang số thực và trừ DC; resample nếu sample rate khác 16 kHz |
| RMS/VAD | `(171,)` | 171 giá trị RMS; mỗi frame 400 sample, bước nhảy 160 sample |
| Sau cắt khoảng lặng | `(5.840,)` sample | Giữ đoạn từ sample 10.560 đến 16.400, gồm khoảng đệm một frame |
| Đặc trưng tĩnh | MFCC C0–C12 `(37,13)` | 37 frame, 13 hệ số MFCC/frame |
| Delta và delta-delta | Mỗi ma trận `(37,13)` | Hai loại đặc trưng động, cùng 37 frame |
| Chuỗi đưa vào mô hình | `(37,39)` | Ghép 13 MFCC + 13 delta + 13 delta-delta |
| Sau chuẩn hóa | Vẫn `(37,39)` | Chuẩn hóa giá trị theo từng chiều, không đổi số frame/chiều |

Một số file khác có số sample và số frame khác; dạng tổng quát sau trích đặc trưng là `X_i: [T_i,39]`.

Khi train một fold, scaler nhìn thấy các frame train ghép thành `[ΣT_i,39]`. Sau đó, với **một từ cụ thể**, HMM nhận 16 chuỗi riêng `[T_1,39], …, [T_16,39]`; code ghép thành `[ΣT_i,39]` và truyền thêm `lengths=[T_1,…,T_16]` để giữ ranh giới utterance. Sau khi fit cấu hình cuối, mỗi từ có 20 chuỗi train.

Kết quả pipeline cũ (12 MFCC C1–C12 + log-RMS) được giữ ở `outputs_baseline_12mfcc_logrms/` để so sánh. Với cùng CV protocol, baseline đạt 805/1.040 = 77,40% ở 6/3; cách mới đạt 799/1.040 = 76,83%, thấp hơn 6 file (0,58 điểm phần trăm). Đây là chênh lệch quan sát được trên tập nhỏ, không đủ để kết luận C0 nói chung kém hơn log-RMS.

Với cấu hình đang chọn, mỗi HMM có `nStates=6`, `nMixes=3`: `startprob` có dạng `[6]`, ma trận chuyển tiếp `[6,6]`, trọng số mixture `[6,3]`, trung bình và diagonal covariance `[6,3,39]`. Khi chấm một file mới có `T` frame, hệ thống thu được 52 log-likelihood (`[52]`) rồi chọn nhãn lớn nhất. Viterbi của mô hình đã chọn trả về một state cho mỗi frame, tức chuỗi `[T]`.

## 5. Mô hình và huấn luyện

### 5.1 Một từ — một GMM-HMM

Hệ thống tạo **52 mô hình GMM-HMM**, mỗi mô hình học các utterance train của một từ. Topology là trái-phải:

- Bắt đầu tại state đầu.
- Trong mỗi frame, state có thể tự lặp hoặc chuyển sang state kế tiếp.
- Không chuyển ngược hoặc nhảy qua state; state cuối tự lặp.
- Mỗi state phát ra hỗn hợp 1, 2 hoặc 3 Gaussian.
- Dùng **diagonal covariance** để giảm số tham số; đây là giả định độc lập có điều kiện giữa các chiều đặc trưng trong một Gaussian, không phải khẳng định MFCC ngoài đời hoàn toàn độc lập.

### 5.2 Ước lượng tham số

Các tham số chuyển trạng thái và Gaussian emission được học bằng Baum–Welch/EM từ chuỗi MFCC có nhãn từ nhưng không có nhãn state theo frame. Nói ngắn gọn:

- **E-step:** ước lượng mức độ phù hợp của các state/mixture với từng frame.
- **M-step:** cập nhật xác suất chuyển state, trọng số mixture, trung bình và covariance để tăng likelihood của dữ liệu train.

Đã lưu lịch sử log-likelihood từng vòng của cả 52 mô hình tại [`em_log_likelihood_history_best.csv`](outputs/em_log_likelihood_history_best.csv), kèm hình tổng hợp [`fig_em_convergence_all_words.png`](outputs/fig_em_convergence_all_words.png). Hình một từ “Chủ” vẫn có tại [`fig_em_convergence_best_word.png`](outputs/fig_em_convergence_best_word.png) để phóng lớn khi giải thích.

Ở lần re-train cấu hình được chọn, **5/52 mô hình dừng trước giới hạn 30 vòng; 47/52 chạm giới hạn vòng lặp**. Vì vậy không nên nói chắc rằng cả 52 mô hình đều hội tụ hoàn toàn theo tolerance. Nên trình bày đồ thị cùng `training_diagnostics_best.csv`, và ghi rõ giới hạn vòng lặp.

### 5.3 Chọn siêu tham số

- `N_MFCC`: cố định 39 theo yêu cầu BT4.
- `nStates`: thử 3, 4, 5, 6, 7.
- `nMixes`: thử 1, 2, 3.
- Dùng **5-fold GroupKFold theo speaker**. Mỗi fold có 16 người nói để train và 4 người nói làm validation; cùng một speaker không xuất hiện ở cả hai phía trong cùng fold.
- Mỗi chuỗi validation được chấm dưới cả 52 mô hình được học ở fold train. Các dự đoán out-of-fold được gộp để tính accuracy và confusion matrix.

Cách chia theo speaker phù hợp hơn random split theo file cho bài toán không phụ thuộc người nói, vì tránh để giọng của cùng một người xuất hiện đồng thời ở train và validation.

## 6. Kết quả validation hiện tại

| nStates | nMixes = 1 | nMixes = 2 | nMixes = 3 |
|---:|---:|---:|---:|
| 3 | 58,75% | 69,42% | 74,52% |
| 4 | 61,83% | 72,02% | 74,81% |
| 5 | 66,54% | 71,44% | 76,25% |
| 6 | 67,69% | 74,52% | **76,83%** |
| 7 | 67,31% | 75,38% | 75,77% |

Cấu hình cao nhất trong grid hiện tại là **nStates=6, nMixes=3**, đúng **799/1.040 = 76,83%** out-of-fold. Đây là kết quả chọn cấu hình trên grid đã thử, không phải ước lượng test độc lập.

![Accuracy validation theo số state và mixture](outputs/fig_validation_accuracy_GMMHMM.png)

Kết quả đầy đủ nằm trong [`validation_accuracy_GMMHMM.csv`](outputs/validation_accuracy_GMMHMM.csv); cấu hình chọn được ghi ở [`best_params.json`](outputs/best_params.json).

### 6.1 Đọc confusion matrix

Trong confusion matrix validation:

- **Lui, Đúng, Thổ địa:** mỗi từ được nhận đúng 19/20 mẫu.
- **Tới:** đúng 11/20; **E** và **To:** mỗi từ đúng 12/20.
- Các cặp nhầm nhiều nhất gồm **E → A (5 file)**, **Sai → Xóa (4 file)** và **Tới → Tươi (4 file)**.

![Confusion matrix validation của cấu hình tốt nhất](outputs/fig_validation_confusion_matrix_best.png)

Ma trận này là **out-of-fold validation**, không phải confusion matrix test chính thức. Các cặp nhầm là dấu hiệu để nhóm nghe/xem lại những utterance cụ thể; chỉ từ con số này chưa thể kết luận nguyên nhân ngữ âm.

### 6.2 Diễn giải vì sao cấu hình 6 state, 3 mixtures đang tốt nhất

1. Tăng số state hoặc số mixture làm mô hình linh hoạt hơn, nhưng không đảm bảo accuracy luôn tăng. Ví dụ với 3 mixtures, accuracy đạt 76,83% ở 6 state rồi giảm còn 75,77% ở 7 state.
2. Có thể hiểu 6 state giúp mô tả các giai đoạn theo thời gian của từ tốt hơn các cấu hình ít state trong tập validation này; 3 mixtures giúp mô tả nhiều kiểu phân bố MFCC trong cùng state. Đây là **diễn giải phù hợp với kết quả**, không phải chứng minh state tương ứng trực tiếp với âm vị.
3. Mô hình phức tạp hơn cũng cần ước lượng nhiều tham số. Với số utterance mỗi từ còn hạn chế, một số state/mixture có thể nhận ít dữ liệu hữu ích; khởi tạo và biến thiên giữa speaker cũng ảnh hưởng kết quả.
4. Accuracy không tăng đều trên toàn bảng cho thấy không thể kết luận “càng nhiều state/mixture càng tốt”. Cấu hình 6/3 chỉ là lựa chọn tốt nhất **trong tập train, protocol CV và grid hiện tại**.

Không nên nói các điểm C0–C1 chứng minh nguyên nhân nhầm. Hình đó đã lược bỏ phần lớn chiều MFCC và toàn bộ thứ tự thời gian; muốn giải thích một cặp nhầm cụ thể cần xem waveform/MFCC và nghe các file liên quan.

## 7. Các artifact 52 mô hình

Sau khi chọn tham số, code re-train mỗi mô hình bằng **toàn bộ 20 utterance train của từ tương ứng**. Scaler chung được fit trên các frame của toàn bộ 1.040 utterance train. Các mô hình và scaler được lưu:

- [`outputs/models/`](outputs/models/): `VC001.pkl` đến `VC052.pkl`, mỗi file là một GMM-HMM cho một từ.
- `outputs/models/scaler.pkl`: scaler chung đã fit trên toàn train.
- `outputs/models/manifest.json`: ánh xạ model file với mã/tên từ và siêu tham số.

Đuôi **`.pkl`** là pickle phổ biến trong Python; `.pkt` không phải phần mở rộng cần thiết theo đề. Các pickle được tạo trong môi trường hiện tại, nên nên tải bằng phiên bản Python/hmmlearn tương thích và chỉ tải các file đáng tin cậy.

## 8. Những phần còn chờ test chính thức

Hiện chưa có thư mục test của giảng viên, vì vậy các file sau **chưa tồn tại và không thể tạo trung thực từ train/CV**:

- Dự đoán và Đúng/Sai cho từng file test: `test_predictions_HMM.csv`.
- Accuracy và confusion matrix trên test thật: `test_metrics.json`, `test_confusion_matrix.csv`, `fig_test_confusion_matrix.png`.
- Chuỗi Viterbi trên 5 mẫu test: `viterbi_test_samples.csv`, `viterbi_state_paths.csv`, `fig_viterbi_test_samples.png`.

Khi được cung cấp dữ liệu theo cấu trúc `test/<speaker>/<speaker><word-number>.wav`, chạy:

```bash
cd BT4
../.venv/bin/python hmm_word_recognition.py \
  --mode test --train-dir train --test-dir test
```

Chế độ này dùng siêu tham số đã chọn, re-train mỗi mô hình trên toàn bộ utterance train của từ đó rồi mới chấm điểm test và tạo dự đoán, confusion matrix, cùng 5 hình Viterbi. Nếu cấu trúc hoặc quy tắc tên file của test khác, cần xác nhận cách ánh xạ nhãn trước khi chạy.

## 9. Quy tắc phối hợp 3 thành viên và chọn kết quả

Để kết quả độc lập có thể so sánh công bằng, cả nhóm nên thống nhất trước:

1. Cùng dùng mapping trong `word_labels.csv`, cùng pipeline tiền xử lý/MFCC, cùng cách chia speaker-wise CV và cùng tiêu chí tính accuracy.
2. Mỗi thành viên có thể kiểm tra độc lập hoặc phụ trách một phần, nhưng cần ghi lại rõ thay đổi về feature, topology, khởi tạo, `nStates`, `nMixes` và số vòng EM; không gộp kết quả nếu protocol khác nhau.
3. Chọn mô hình theo validation/CV trước khi mở test. Với kết quả hiện tại, cấu hình tham chiếu chung là **39 chiều, 6 state, 3 mixtures**.
4. Khi test chính thức có sẵn, giữ cấu hình đã chốt và chạy test để báo cáo. Không thử nhiều cấu hình trên cùng test rồi chỉ chọn con số cao nhất để trình bày như một đánh giá độc lập — việc đó làm test bị dùng để tune mô hình.
5. Báo riêng kết quả CV hiện tại và kết quả test sau này; không gộp hai tập hoặc gọi CV là test.

Gợi ý chia phần kiểm chứng: **thành viên 1** xác minh dữ liệu/nhãn, phân đoạn và MFCC; **thành viên 2** kiểm tra GMM-HMM, EM và artifact mô hình; **thành viên 3** kiểm tra CV, confusion matrix và khi có test thì Viterbi/predictions. Cả ba dùng chung protocol và cùng rà lại kết quả trước khi báo cáo.

## 10. Các file cần mở khi họp nhóm

- Mã pipeline và chế độ validate/test: [`hmm_word_recognition.py`](hmm_word_recognition.py).
- Cấu hình được chọn: [`outputs/best_params.json`](outputs/best_params.json).
- Bảng so sánh siêu tham số: [`outputs/validation_accuracy_GMMHMM.csv`](outputs/validation_accuracy_GMMHMM.csv).
- Dự đoán/confusion out-of-fold: [`outputs/validation_predictions_best.csv`](outputs/validation_predictions_best.csv), [`outputs/validation_confusion_matrix_best.csv`](outputs/validation_confusion_matrix_best.csv).
- Hội tụ EM: [`outputs/fig_em_convergence_all_words.png`](outputs/fig_em_convergence_all_words.png), [`outputs/em_log_likelihood_history_best.csv`](outputs/em_log_likelihood_history_best.csv), [`outputs/training_diagnostics_best.csv`](outputs/training_diagnostics_best.csv).
- Danh sách 52 mô hình đã re-train: [`outputs/models/`](outputs/models/).

**Thông điệp ngắn để báo cáo nhóm:** “Hiện pipeline trích chuỗi 13 MFCC C0–C12 cùng delta và delta-delta thành 39 chiều, chọn cấu hình bằng 5-fold CV tách speaker và re-train 52 GMM-HMM. Cấu hình validation tốt nhất là 6 state/3 mixtures với 76,83% (799/1.040). Đây chưa phải accuracy test; cần chờ test của giảng viên để tạo kết quả test và 5 đường Viterbi.”
