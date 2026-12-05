# Bài 2 — Pipeline MFCC + K-Means và kịch bản thuyết trình

Tài liệu này là kịch bản nói và hướng dẫn giải thích hình cho phần chuyển tiếp từ Bài 1 (FFT) sang Bài 2 (MFCC + K-Means). Nội dung bám theo mã nguồn và kết quả hiện có trong `BT2_v2`; có thể dùng để soạn slide khoảng 9–10 phút.

> **Câu chuyện xuyên suốt:** Bài 1 dùng baseline FFT trong nhánh GitHub của bạn bạn. Bài 2 v2 giữ cách phân đoạn đó, thay vector FFT bằng 13 hệ số MFCC, rồi khảo sát baseline một prototype và K-Means nhiều prototype.

## Trước khi làm slide: thống nhất số liệu và cách gọi

- **Bài 1 lấy theo nhánh GitHub của bạn bạn**, không lấy kết quả FFT local làm kết quả chính. Baseline FFT được ghi trong [`step3_accuracy_summary.csv`](https://github.com/nck345/101_HMMSpeechRecognition/blob/bt1-fft/results/step3_accuracy_summary.csv): 58/70 ở NFFT=512, 59/70 ở NFFT=1024 và 2048.
- Nhánh GitHub có thêm kết quả tuned 90% trong `bt1_accuracy_summary.csv`; theo yêu cầu, **không dùng số tuned** trong bài thuyết trình so sánh này.
- **Bài 2 v2 chạy trên dataset local:** 28 người nói × 5 nguyên âm = **140 file train**; 14 người nói × 5 nguyên âm = **70 file test**. WAV được lấy mẫu ở 16 kHz.
- Pipeline baseline Bài 1 trên GitHub: chuyển stereo sang mono bằng trung bình kênh, khử DC, peak-normalize tín hiệu; STE khung 25 ms/bước 10 ms, chia STE cho cực đại, ngưỡng 0.05, chọn chuỗi frame hoạt động dài nhất và lấy 1/3 giữa; dùng cửa sổ Hamming, trung bình biên độ FFT một phía qua các frame, không L2-normalize; trung bình các vector train mỗi nguyên âm thành 5 template; dự đoán bằng khoảng cách Euclidean.
- Bài 2 v2 dùng cùng cách phân đoạn STE fixed-threshold: khung 25 ms, bước 10 ms, STE chia cho STE cực đại, ngưỡng 0.05, chọn chuỗi frame hoạt động liên tục dài nhất rồi lấy 1/3 giữa.
- MFCC: 13 hệ số (`c0`–`c12`), `n_fft=512`, `win_length=400` mẫu (25 ms ở 16 kHz), `hop_length=160` mẫu (10 ms), `center=False`; đoạn ổn định được RMS-normalize trước khi trích xuất.
- K=1 là **baseline MFCC một vector đại diện mỗi nguyên âm**, không phải kết quả K-Means nhiều tâm.
- Với K=2..5, K-Means được fit riêng cho từng nguyên âm trên tất cả frame MFCC vùng ổn định của tập train. Tổng số tâm của năm nguyên âm là `5 × K`.
- Mỗi file test được gộp thành **một vector MFCC trung bình 13 chiều**. Khi K≥2, vector này được so với từng tâm trong 5×K tâm; nhãn của tâm gần nhất là dự đoán.
- Đồ thị đối chiếu trong v2 dùng **baseline FFT chưa tuning được công bố trên GitHub**. CSV FFT local được đính kèm không phải nguồn kết quả Bài 1 của phần trình bày.

| Nhánh/kết quả | Cấu hình | Đúng / tổng | Accuracy | Dùng để nói gì |
|---|---|---:|---:|---|
| FFT GitHub baseline | NFFT=512 | 58/70 | 82.86% | Cột FFT tham chiếu trong biểu đồ v2 |
| FFT GitHub baseline | NFFT=1024 hoặc 2048 | 59/70 | 84.29% | Cột FFT tham chiếu trong biểu đồ v2 |
| MFCC v2 | K=1 | 64/70 | 91.43% | Cao nhất trong các cấu hình MFCC v2 |
| MFCC v2 | K=2 | 62/70 | 88.57% | K-Means, 10 tâm tổng cộng |
| MFCC v2 | K=3 | 57/70 | 81.43% | K-Means, 15 tâm tổng cộng |
| MFCC v2 | K=4 | 61/70 | 87.14% | K-Means, 20 tâm tổng cộng |
| MFCC v2 | K=5 | 62/70 | 88.57% | K-Means, 25 tâm tổng cộng |

Trong nhóm nâng cao K=2..5, **K=2 và K=5 đồng hạng 62/70 (88.57%)**. Code chọn K=2 khi hòa để dùng ít prototype hơn; confusion matrix vì thế thuộc K=2. K=1 vẫn là accuracy cao nhất toàn bảng (64/70), nhưng không thuộc bốn cấu hình K-Means mà đề chỉ định cho confusion matrix.

Một file trong test tương ứng khoảng **1.43 điểm phần trăm**. So sánh baseline FFT GitHub với MFCC chạy local là đối chiếu theo yêu cầu của bài. Dù quy tắc phân đoạn và kích thước test tương ứng, vẫn không nên gọi đây là thí nghiệm kiểm soát tuyệt đối: GitHub peak-normalize tín hiệu rồi trích FFT bằng Hamming, không L2-normalize vector; BT2 v2 chọn kênh đầu nếu WAV nhiều kênh, sau đó RMS-normalize đoạn ổn định và dùng Hann mặc định của librosa.

---

## Slide 1 — Từ phân tích FFT đến nhận dạng bằng MFCC

**Mục tiêu slide:** Nêu bài toán và nối câu chuyện từ Bài 1 trên GitHub sang Bài 2 local.

**Hình minh họa:** Hình cùng một frame và hai biểu diễn FFT/MFCC.

![Cùng frame nguyên âm được biểu diễn bằng FFT và MFCC](outputs/fig2b_fft_vs_mfcc_same_frame.png)

**Nội dung gợi ý trên slide**

- Nhận dạng 5 nguyên âm: `/a/`, `/e/`, `/i/`, `/o/`, `/u/`.
- Bài 1: baseline FFT của nhánh GitHub, dùng 5 template nguyên âm.
- Bài 2: mô tả frame bằng 13 hệ số MFCC, rồi phân loại bằng các prototype.

**Lời thuyết trình mẫu**

> “Ở Bài 1, nhóm sử dụng baseline FFT trong nhánh GitHub của bạn em: mỗi file được phân đoạn, chuyển thành vector FFT rồi so với năm template bằng khoảng cách Euclidean. Sang Bài 2, nhóm giữ mục tiêu nhận dạng năm nguyên âm nhưng thay biểu diễn phổ bằng 13 hệ số MFCC và khảo sát K-Means. Hình này lấy cùng một frame ổn định 25 ms: bên trái là độ lớn FFT, bên phải là MFCC. Hai trục tung khác nhau vì hai biểu diễn không cùng đơn vị hay số chiều.”

**Giải thích nếu thầy hỏi:** MFCC không phải là “một FFT khác”. MFCC là chuỗi xử lý bắt đầu từ phổ: lọc theo các dải Mel, lấy log năng lượng, rồi DCT để thu các hệ số cepstral.

---

## Slide 2 — Pipeline baseline FFT của Bài 1 trên GitHub

**Mục tiêu slide:** Nói rõ nguồn và các bước của nhánh FFT dùng làm baseline so sánh.

**Hình minh họa:** Hình STE trên đúng branch GitHub BT1.

![Minh họa STE của pipeline BT1 trên GitHub](https://raw.githubusercontent.com/nck345/101_HMMSpeechRecognition/bt1-fft/outputs/step2_ste_check_sample.png)

**Nội dung gợi ý trên slide**

- Mono (trung bình các kênh), khử DC, peak-normalize tín hiệu.
- STE 25 ms/10 ms → chuẩn hóa theo cực đại → ngưỡng 0.05 → chuỗi hoạt động dài nhất → lấy 1/3 giữa.
- Cửa sổ Hamming → FFT magnitude một phía → trung bình các frame ổn định.
- Tập train tạo 5 template; test chọn template gần nhất theo Euclidean.
- Baseline dùng NFFT 512/1024/2048; không trình bày kết quả tuned.
- FFT một phía lần lượt có 256/512/1024 bin; NFFT lớn làm lưới tần số dày hơn nhưng không tự đảm bảo accuracy tăng.

**Lời thuyết trình mẫu**

> “Để thống nhất, phần Bài 1 của nhóm lấy baseline trên GitHub, không lấy kết quả FFT local. Code BT1 trung bình các kênh để chuyển mono, khử DC rồi peak-normalize tín hiệu. Sau đó STE dùng frame 25 ms, bước 10 ms; năng lượng chia cho cực đại, ngưỡng 0.05, chọn đoạn hoạt động liên tục dài nhất rồi lấy 1/3 giữa. Từ các frame đó, code dùng Hamming, tính độ lớn FFT một phía và trung bình qua frame để tạo vector file. Các vector train được trung bình thành năm template, rồi test bằng khoảng cách Euclidean. Sang Bài 2, nhóm giữ phép phân đoạn này nhưng thay đặc trưng FFT bằng MFCC.”

**Điểm cần nói chính xác:** Đây là baseline, không phải kết quả tuned 90% trên cùng branch. NFFT tăng không mặc nhiên làm accuracy tốt hơn.

---

## Slide 3 — Chuẩn hóa dữ liệu và phân đoạn vùng nguyên âm

**Mục tiêu slide:** Cho thấy BT1 GitHub và BT2 v2 cùng giữ vùng hoạt động theo STE, thay vì trích đặc trưng trên toàn file lẫn silence.

**Hình minh họa:** Waveform, STE, vùng hoạt động và vùng 1/3 giữa của hai mẫu.

![Phân đoạn nguyên âm và vùng ổn định dùng trích MFCC trong BT2 v2](outputs/fig1_segmentation_stable_region.png)

**Nội dung gợi ý trên slide**

1. Trong BT2 v2, đọc WAV mono; nếu WAV nhiều kênh thì dùng kênh đầu.
2. Khử DC bằng cách trừ trung bình tín hiệu; chuẩn hóa STE độc lập theo cực đại của file.
3. Chia frame 25 ms, dịch 10 ms và tính STE.
4. Chuẩn hóa STE theo giá trị cực đại; đánh dấu hoạt động khi `STE >= 0.05`.
5. Lấy chuỗi hoạt động liên tục dài nhất; chỉ giữ 1/3 ở giữa.

**Lời thuyết trình mẫu**

> “Cách phân đoạn trong hình được kiểm tra theo baseline BT1 trên GitHub: STE frame 25 ms, bước 10 ms, chuẩn hóa theo cực đại, ngưỡng 0.05, chọn chuỗi hoạt động dài nhất rồi lấy một phần ba ở giữa. BT2 v2 dùng lại logic này để việc chuyển từ FFT sang MFCC không đồng thời đổi quy tắc chọn đoạn. Hàng cuối hình cho thấy chuỗi MFCC sau khi áp dụng phân đoạn đó.”

**Điều cần hiểu:** Đây là quy tắc phân đoạn của phiên bản v2 để đồng bộ với BT1 GitHub. Không gọi đây là ngưỡng thích nghi; ngưỡng của v2 là tỷ lệ cố định 0.05 sau chuẩn hóa STE.

**Phân biệt hai bước chuẩn hóa:** GitHub BT1 peak-normalize toàn bộ tín hiệu trước khi tính STE; BT2 v2 scale PCM/khử DC rồi RMS-normalize riêng vùng ổn định trước MFCC. Quy tắc STE và ngưỡng phân đoạn được kế thừa, nhưng tiền xử lý tín hiệu không hoàn toàn giống nhau.

---

## Slide 4 — Từ frame tín hiệu đến 13 hệ số MFCC

**Mục tiêu slide:** Giải thích pipeline MFCC thành các bước có thể kể lại.

**Hình minh họa:** So sánh FFT và MFCC trên đúng cùng một frame 25 ms.

![Đầu ra FFT và MFCC của cùng một frame ổn định](outputs/fig2b_fft_vs_mfcc_same_frame.png)

**Sơ đồ nên đặt cạnh hình**

```text
Frame tín hiệu
  → cửa sổ phân tích
  → phổ FFT
  → các bộ lọc Mel và năng lượng từng dải
  → log năng lượng
  → DCT
  → 13 hệ số MFCC (c0–c12)
```

**Lời thuyết trình mẫu**

> “Sau khi lấy vùng ổn định, mỗi frame dài 25 ms được RMS-normalize. Trong MFCC, frame được phân tích bằng cửa sổ Hann mặc định của librosa, phổ được đưa qua các bộ lọc Mel, lấy log năng lượng và biến đổi DCT. Chương trình giữ 13 hệ số, từ c0 đến c12. FFT ở hình là Hamming để minh họa nhánh FFT của Bài 1; MFCC dùng Hann mặc định của librosa. Vì vậy đây là so sánh hai đầu ra trên cùng frame, không phải tuyên bố mọi cài đặt cửa sổ đã giống hệt nhau.”

**Nếu thầy hỏi c0 là gì:** c0 là hệ số cepstral đầu tiên và thường phản ánh thành phần năng lượng tổng quát trong cách tính MFCC này. Các hệ số tiếp theo mô tả biến thiên của phổ Mel theo cách nén của DCT. Trong bài, chương trình giữ cả 13 hệ số, bao gồm c0.

**Nếu thầy hỏi tại sao 13:** Đây là cấu hình đang dùng trong chương trình; số hệ số là tham số thiết kế. Bài này chưa làm thí nghiệm tối ưu số MFCC, nên không kết luận 13 là tối ưu.

**Lưu ý khi chỉ vào hình:** FFT trong hình cùng-frame được RMS-normalize để trình bày cạnh MFCC; baseline GitHub peak-normalize waveform, không RMS-normalize từng đoạn. Dùng hình để giải thích hai dạng biểu diễn, không dùng nó làm hình so sánh accuracy hay chuẩn hóa tuyệt đối.

---

## Slide 5 — MFCC tạo vector đại diện cho năm nguyên âm

**Mục tiêu slide:** Nối các frame MFCC với mẫu đại diện dùng nhận dạng.

**Hình minh họa:** Năm vector trung bình MFCC K=1 của năm nguyên âm train.

![Năm vector MFCC trung bình theo nguyên âm](outputs/fig2_five_vowel_mfcc_vectors.png)

**Nội dung gợi ý trên slide**

- Mỗi frame: vector 13 chiều.
- Với mỗi file train: lấy trung bình các frame ổn định để có vector MFCC trung bình của file.
- Với mỗi nguyên âm: lấy trung bình vector của 28 người nói, tạo 1 prototype.
- K=1: 5 nguyên âm → 5 prototype.

**Lời thuyết trình mẫu**

> “Mỗi frame ổn định cho ra một vector 13 chiều. Ở baseline K=1, chương trình lấy trung bình các frame của một file để có một vector đại diện cho file đó. Với từng nguyên âm, lấy trung bình vector của 28 người nói trong tập train, tạo thành một prototype. Như vậy có năm prototype, một cho mỗi nguyên âm. Khi kiểm tra file mới, vector trung bình của file được so khoảng cách Euclidean với năm prototype và chọn nguyên âm có khoảng cách nhỏ nhất.”

**Cách đọc hình:** Trục ngang là chỉ số hệ số MFCC, trục dọc là giá trị trung bình. Đường khác nhau cho thấy vector trung bình của các nguyên âm không giống nhau; phần này minh họa biểu diễn chứ không chứng minh mọi mẫu của từng lớp tách biệt hoàn toàn.

---

## Slide 6 — K-Means tạo nhiều prototype cho mỗi nguyên âm

**Mục tiêu slide:** Giải thích K có ý nghĩa gì trong code và vì sao nhiều tâm có thể hữu ích nhưng không đảm bảo chính xác hơn.

**Hình minh họa:** PCA của các frame MFCC train và các tâm cụm với K=2 (cấu hình tốt nhất trong nhóm K-Means; K=5 đồng hạng accuracy).

![Phân bố frame MFCC và tâm cụm K-Means K=2 sau khi chiếu PCA](outputs/fig5_pca_clusters_K2.png)

**Sơ đồ nên đặt trên slide**

```text
Train /a/: các frame MFCC → K-Means K tâm
Train /e/: các frame MFCC → K-Means K tâm
Train /i/: các frame MFCC → K-Means K tâm
Train /o/: các frame MFCC → K-Means K tâm
Train /u/: các frame MFCC → K-Means K tâm
Tổng cộng: 5 × K prototype
```

**Phép so khớp đúng với code**

```text
x_test = trung bình các vector MFCC frame trong vùng ổn định của file test
d(v,k) = ||x_test - tâm_k_của_nguyên_âm_v||₂
dự đoán = nhãn nguyên âm của tâm có khoảng cách nhỏ nhất trong 5×K tâm
```

**Lời thuyết trình mẫu**

> “K từ 2 đến 5 có nghĩa là chương trình tạo K tâm cụm cho từng nguyên âm, không phải K tâm cho cả năm nguyên âm gộp chung. K=2 tạo tổng cộng 10 tâm, K=5 tạo 25 tâm. K-Means học các tâm từ frame MFCC vùng ổn định của tập train. Khi chấm một file test, chương trình lấy trung bình chuỗi MFCC của file thành một vector 13 chiều, tính khoảng cách Euclidean từ vector đó tới từng tâm trong 5×K tâm, rồi chọn tâm gần nhất và lấy nhãn nguyên âm của tâm đó.”

**Giải thích hình PCA:** Mỗi điểm được chiếu từ không gian MFCC 13 chiều xuống 2 chiều để xem phân bố; điểm/tâm trên hình không còn thể hiện đầy đủ mọi chiều. Vì vậy PCA chỉ hỗ trợ trực quan, không phải bằng chứng thay thế accuracy hay confusion matrix.

**Nếu thầy hỏi tại sao tăng K không tăng accuracy:** K-Means tối ưu độ gom cụm trên train, không tối ưu trực tiếp accuracy trên test. Thêm tâm có thể mô tả biến thiên train chi tiết hơn nhưng không đảm bảo khoảng cách giữa các lớp test tốt hơn. Test chỉ có 70 file nên một file đã làm accuracy đổi khoảng 1.43 điểm.

---

## Slide 7 — Kết quả accuracy của MFCC và đối chiếu FFT

**Mục tiêu slide:** Trình bày con số thực nghiệm và nêu đúng nguồn của nhánh FFT.

**Hình minh họa:** Accuracy MFCC theo K và các mức NFFT của GitHub baseline.

![Accuracy MFCC theo K và so sánh với FFT baseline GitHub](outputs/fig3_accuracy_vs_K_and_FFT.png)

**Kết quả cần chỉ vào biểu đồ**

| Cấu hình MFCC | Số đúng | Accuracy |
|---|---:|---:|
| K=1, trung bình | 64/70 | **91.43%** |
| K=2 | 62/70 | **88.57%** |
| K=3 | 57/70 | 81.43% |
| K=4 | 61/70 | 87.14% |
| K=5 | 62/70 | **88.57%** |

FFT baseline GitHub đạt 58/70 (82.86%) ở NFFT=512 và 59/70 (84.29%) ở NFFT=1024, 2048.

**Lời thuyết trình mẫu**

> “Trên 70 file test local, MFCC K=1 đạt 64 mẫu đúng, tức 91.43%, cao nhất toàn bộ các cấu hình. Trong nhóm K-Means, K=2 và K=5 cùng đạt 62/70, tức 88.57%; K=4 đạt 61/70; K=3 thấp nhất với 57/70. Vì K=2 và K=5 hòa, code chọn K=2 là mô hình đơn giản hơn để xuất confusion matrix. Biểu đồ cũng đặt cạnh baseline FFT chưa tuning của bạn em trên GitHub, đạt 82.86 đến 84.29%. Accuracy không tăng đều khi tăng K.”

Ở cùng mẫu số 70, K=2 cao hơn FFT GitHub tốt nhất 4.28 điểm phần trăm (88.57% so với 84.29%); đây là chênh lệch quan sát được giữa hai kết quả, không phải kết luận công bằng tuyệt đối do chuẩn hóa, cửa sổ và nguồn chạy khác nhau.

**Cảnh báo so sánh cần nói cùng slide hoặc ở phần ghi chú**

> “Đường FFT là baseline trên GitHub của bạn em, còn MFCC là kết quả chạy local. BT2 v2 giữ cùng quy tắc phân đoạn, nhưng cách chuẩn hóa waveform/đoạn, cách xử lý kênh và cửa sổ đặc trưng chưa hoàn toàn giống nhau. Vì vậy đây là đối chiếu baseline theo yêu cầu, không chứng minh MFCC luôn tốt hơn FFT.”

**Nguồn BT1:** [`step3_accuracy_summary.csv`](https://github.com/nck345/101_HMMSpeechRecognition/blob/bt1-fft/results/step3_accuracy_summary.csv) chứa baseline 58/70, 59/70, 59/70. Không lấy các giá trị tuned 90% trong `bt1_accuracy_summary.csv` cho đồ thị này. File FFT local đính kèm cũng không phải nguồn số liệu Bài 1 cần trình bày.

---

## Slide 8 — Phân tích lỗi bằng confusion matrix K=2

**Mục tiêu slide:** Đọc lỗi cụ thể thay vì chỉ nêu một con số accuracy.

**Hình minh họa:** Confusion matrix của MFCC K=2, được chọn làm đại diện cho mức accuracy cao nhất trong nhóm K=2..5 (đồng hạng với K=5).

![Confusion matrix MFCC K=2](outputs/fig4_confusion_matrix_K2.png)

**Cách đọc**

- Hàng: nguyên âm thật.
- Cột: nguyên âm dự đoán.
- Đường chéo: số mẫu nhận dạng đúng.
- Ngoài đường chéo: số mẫu bị nhầm sang lớp khác.

**Điểm chính trong kết quả hiện tại**

- `/a/`: đúng 12/14; nhầm 2 sang `/o/`.
- `/e/`: đúng 11/14; nhầm 1 sang `/a/`, 2 sang `/o/`.
- `/i/`: đúng 13/14; nhầm 1 sang `/u/`.
- `/o/`: đúng 12/14; nhầm 2 sang `/a/`.
- `/u/`: đúng 14/14 trong tập test này.
- Lỗi tập trung đáng chú ý ở `/a/`↔`/o/` và `/e/`→`/o/`; đây là hướng nhầm lẫn quan sát được trên tập test, không phải kết luận tổng quát về phát âm.

**Lời thuyết trình mẫu**

> “Ma trận cho thấy lỗi không phân bố đều. Với cấu hình K=2, `/e/` có 11 trên 14 mẫu đúng; một mẫu bị dự đoán thành `/a/` và hai mẫu thành `/o/`. `/u/` được nhận đúng 14 trên 14 mẫu trong tập test này. `/a/` và `/o/` cũng có nhầm lẫn qua lại. Đây là mô tả của đúng 70 file đang kiểm tra, không có nghĩa `/u/` luôn dễ hoặc `/e/` luôn khó với mọi người nói.”

**Ví dụ giải thích một dự đoán sai:** `36MAQ/o.wav` có nhãn thật `/o/` nhưng dự đoán `/a/`; khoảng cách tới prototype gần nhất của `/a/` là 70.81, còn khoảng cách gần nhất của `/o/` là 71.56. Chênh lệch chỉ 0.75, nên hai lớp khá sát nhau trong vector MFCC Euclidean của mẫu này. Khoảng cách không phải xác suất; chỉ dùng để giải thích mẫu được gán lớp nào và mức độ sát nhau tương đối.

**Giải thích thận trọng:** Không suy đoán nguyên nhân từng lỗi chỉ từ confusion matrix. Muốn giải thích một file cụ thể cần xem waveform, phân đoạn, đặc trưng và khoảng cách tới các prototype của file đó.

---

## Slide 9 — Kết luận, giới hạn và hướng tiếp theo

**Mục tiêu slide:** Chốt kết quả mà không khái quát quá mức.

**Hình minh họa:** Dùng lại biểu đồ accuracy, khoanh/nhấn mạnh K=1, K=2/K=5 và FFT baseline.

![Tóm tắt kết quả accuracy MFCC và FFT](outputs/fig3_accuracy_vs_K_and_FFT.png)

**Nội dung chốt**

1. Pipeline Bài 2: WAV → STE segmentation → vùng 1/3 giữa → 13 MFCC → prototype/K-Means → khoảng cách → nhãn nguyên âm.
2. K=1 đạt 64/70 (91.43%), cao nhất trong lần chạy v2; hơn cấu hình K-Means tốt nhất 2 file (2.86 điểm phần trăm).
3. Trong nhóm K-Means, K=2 và K=5 đồng hạng 62/70 (88.57%); code dùng K=2 để lập confusion matrix theo tie-break ít tâm hơn.
4. Mỗi file test tương ứng khoảng 1.43 điểm phần trăm; kết quả còn phụ thuộc tập test.
5. So sánh FFT sử dụng baseline GitHub, nên không kết luận đây là phép thử tuyệt đối công bằng giữa mọi chi tiết pipeline.

**Lời kết mẫu**

> “Tóm lại, K=1 đạt cao nhất toàn bảng với 64 trên 70 file. Trong phần nâng cao, K=2 và K=5 cùng đạt 62 trên 70; K=2 được chọn để xuất confusion matrix vì ít tâm hơn. Kết quả cho thấy accuracy không tăng đều theo K và chưa đủ để kết luận MFCC luôn vượt FFT. Bộ dữ liệu local có 70 file test; cần kiểm tra trên split lớn hơn và giữ rõ các khác biệt tiền xử lý khi so sánh.”

---

## Các câu hỏi thầy có thể hỏi

### “MFCC có còn dùng FFT không?”

Có. Trong pipeline MFCC, FFT vẫn được dùng để có phổ của frame. MFCC tiếp tục xử lý phổ đó qua các dải Mel, log năng lượng và DCT để tạo vector hệ số.

### “Một frame MFCC có bao nhiêu giá trị?”

13 giá trị, từ c0 đến c12. Với WAV 16 kHz, cửa sổ 25 ms tương ứng 400 mẫu; bước 10 ms tương ứng 160 mẫu. NFFT của nhánh MFCC là 512.

### “K-Means có phân loại trực tiếp nguyên âm không?”

K-Means không nhận nhãn nguyên âm như một classifier phân biệt có giám sát. Trong code, dữ liệu train đã được chia theo nhãn nguyên âm; K-Means được chạy riêng trên các frame của từng nguyên âm để tạo codebook. Khi test, chương trình so khoảng cách tới codebook của từng nguyên âm rồi chọn nguyên âm có khoảng cách nhỏ nhất.

### “Vì sao K=1 còn tốt hơn K-Means?”

K=1 trung bình các vector MFCC đại diện của người nói thành một prototype cho mỗi nguyên âm. Nhiều tâm có thể mô tả biến thiên phong phú hơn, nhưng cũng không đảm bảo tâm cụm hữu ích cho phân loại mẫu mới. K-Means tối ưu cụm train, còn mục tiêu ta báo cáo là accuracy test.

Trong kết quả mới, K=2 và K=5 cùng đạt 88.57%; K=2 được chọn khi hòa vì có ít tâm hơn. K=1 vẫn cao nhất toàn bảng với 91.43%, nhưng K=1 không thuộc nhóm K=2..5 dùng để chọn confusion matrix theo đề.

### “Code chấm K≥2 như thế nào?”

Code lấy trung bình các frame MFCC ổn định của file test thành một vector 13 chiều, sau đó tính 5×K khoảng cách Euclidean đến các tâm K-Means và chọn tâm có khoảng cách nhỏ nhất. Nhãn của tâm gần nhất là dự đoán.

### “Kết quả có khớp chính xác quy mô dữ liệu ghi trong đề không?”

Local hiện có 28 người nói/140 file train và 14 người nói/70 file test. Khi báo cáo cần nói số thực tế đã chạy, không thay bằng con số khác trong đề. Nếu đề yêu cầu cứng một split khác, cần xác nhận với giảng viên.

### “Baseline FFT của Bài 1 lấy ở đâu? Có lấy kết quả tuned không?”

Lấy số baseline chưa tuning từ [`step3_accuracy_summary.csv`](https://github.com/nck345/101_HMMSpeechRecognition/blob/bt1-fft/results/step3_accuracy_summary.csv) trên branch `bt1-fft`: 58/70 ở NFFT=512 và 59/70 ở NFFT=1024, 2048. Branch có kết quả tuned 90% riêng, nhưng không dùng trong phần so sánh này theo yêu cầu. CSV FFT local đính kèm không phải kết quả Bài 1 đang trình bày.

## Checklist trước khi thuyết trình

- [ ] Mở thử tất cả hình nhúng trong file Markdown.
- [ ] Trên slide kết quả, ghi rõ `64/70 = 91.43%` cho MFCC K=1; K=2 và K=5 cùng `62/70 = 88.57%`.
- [ ] Ghi rõ K=1 là baseline MFCC; K=2..5 mới là K-Means nhiều tâm.
- [ ] Ghi rõ confusion matrix xuất cho K=2: K=2/K=5 đồng hạng accuracy nhưng K=2 ít tâm hơn.
- [ ] Ghi rõ FFT trên biểu đồ so sánh là baseline chưa tuning từ branch GitHub `bt1-fft`.
- [ ] Không lấy kết quả tuned 90% của branch GitHub hoặc kết quả FFT local thay cho baseline.
- [ ] Không nói K-Means càng nhiều cụm càng tốt, và không dùng PCA làm bằng chứng accuracy.
- [ ] Nêu giới hạn: 70 file test, mỗi file tương đương khoảng 1.43 điểm phần trăm; local split khác số lượng mô tả trong đề.
