# Bài 2 — Pipeline MFCC + K-Means và kịch bản thuyết trình

Tài liệu này là kịch bản nói và hướng dẫn giải thích hình cho phần chuyển tiếp từ Bài 1 (FFT) sang Bài 2 (MFCC + K-Means). Nội dung bám theo mã nguồn và kết quả hiện có trong `BT2_v2`; có thể dùng để soạn slide khoảng 9–10 phút.

> **Câu chuyện xuyên suốt:** Bài 1 dùng baseline FFT trong nhánh GitHub của bạn bạn. Bài 2 v2 giữ cách phân đoạn đó, thay vector FFT bằng 13 hệ số MFCC, rồi dùng K-Means với K=1..5 tâm/nguyên âm.

Tài liệu giải thích lý thuyết sâu hơn về MFCC/Mel, cùng hình phân tích từ mẫu train thật: [MFCC_Mel_ly_thuyet_va_giai_thich.md](MFCC_Mel_ly_thuyet_va_giai_thich.md).

## Trước khi làm slide: thống nhất số liệu và cách gọi

- **Bài 1 lấy theo nhánh GitHub của bạn bạn**, không lấy kết quả FFT local làm kết quả chính. Baseline FFT được ghi trong [`step3_accuracy_summary.csv`](https://github.com/nck345/101_HMMSpeechRecognition/blob/bt1-fft/results/step3_accuracy_summary.csv): 58/70 ở NFFT=512, 59/70 ở NFFT=1024 và 2048.
- Nhánh GitHub có thêm kết quả tuned 90% trong `bt1_accuracy_summary.csv`; theo yêu cầu, **không dùng số tuned** trong bài thuyết trình so sánh này.
- **Bài 2 v2 chạy trên dataset local:** 28 người nói × 5 nguyên âm = **140 file train**; 14 người nói × 5 nguyên âm = **70 file test**. WAV được lấy mẫu ở 16 kHz.
- Pipeline baseline Bài 1 trên GitHub: chuyển stereo sang mono bằng trung bình kênh, khử DC, peak-normalize tín hiệu; STE khung 25 ms/bước 10 ms, chia STE cho cực đại, ngưỡng 0.05, chọn chuỗi frame hoạt động dài nhất và lấy 1/3 giữa; dùng cửa sổ Hamming, trung bình biên độ FFT một phía qua các frame, không L2-normalize; trung bình các vector train mỗi nguyên âm thành 5 template; dự đoán bằng khoảng cách Euclidean.
- Bài 2 v2 dùng cùng cách phân đoạn STE fixed-threshold: khung 25 ms, bước 10 ms, STE chia cho STE cực đại, ngưỡng 0.05, chọn chuỗi frame hoạt động liên tục dài nhất rồi lấy 1/3 giữa.
- MFCC: 13 hệ số (`c0`–`c12`), `n_fft=512`, `win_length=400` mẫu (25 ms ở 16 kHz), `hop_length=160` mẫu (10 ms), `center=False`; đoạn ổn định được RMS-normalize trước khi trích xuất.
- Với từng nguyên âm, ghép toàn bộ frame MFCC ổn định của tập train thành một pool cố định; fit K-Means độc lập trên cùng pool này ở K=1,2,3,4,5. K=1 cũng là K-Means, tạo một centroid/nguyên âm từ frame pool.
- Mỗi file test được gộp thành **một vector MFCC trung bình 13 chiều** ở tất cả K; so với `5 × K` centroid bằng Euclidean và gán nhãn của tâm gần nhất.
- So sánh K nhất quán ở nguồn frame train và vector test; số centroid là biến khảo sát. Lưu ý K-Means fit độc lập theo từng K nên các tâm ở hai K khác nhau không nhất thiết lồng nhau.
- Pool theo frame khiến file có vùng ổn định dài hơn đóng góp nhiều frame hơn; trọng số file/người nói chưa được cân bằng riêng.
- Đồ thị đối chiếu trong v2 dùng **baseline FFT chưa tuning được công bố trên GitHub**. CSV FFT local được đính kèm không phải nguồn kết quả Bài 1 của phần trình bày.

| Nhánh/kết quả | Cấu hình | Đúng / tổng | Accuracy | Dùng để nói gì |
|---|---|---:|---:|---|
| FFT GitHub baseline | NFFT=512 | 58/70 | 82.86% | Cột FFT tham chiếu trong biểu đồ v2 |
| FFT GitHub baseline | NFFT=1024 hoặc 2048 | 59/70 | 84.29% | Cột FFT tham chiếu trong biểu đồ v2 |
| MFCC v2 | K=1 | 64/70 | 91.43% | K-Means một tâm/nguyên âm; cao nhất toàn bảng |
| MFCC v2 | K=2 | 62/70 | 88.57% | K-Means, 10 tâm tổng cộng |
| MFCC v2 | K=3 | 57/70 | 81.43% | K-Means, 15 tâm tổng cộng |
| MFCC v2 | K=4 | 61/70 | 87.14% | K-Means, 20 tâm tổng cộng |
| MFCC v2 | K=5 | 62/70 | 88.57% | K-Means, 25 tâm tổng cộng |

Trong nhóm K=2..5, **K=2 và K=5 đồng hạng 62/70 (88.57%)**. Code chọn K=2 khi hòa để dùng ít prototype hơn. Hiện tại output có confusion matrix và dự đoán riêng cho cả năm K; K=2 vẫn là ma trận của cấu hình tốt nhất trong nhóm K=2..5 theo yêu cầu đề. K=1 dùng cùng K-Means và pool frame, chỉ có một tâm cho mỗi nguyên âm.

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

**Hình minh họa:** Năm centroid MFCC K=1 của năm nguyên âm train.

![Năm vector MFCC trung bình theo nguyên âm](outputs/fig2_five_vowel_mfcc_vectors.png)

**Nội dung gợi ý trên slide**

- Mỗi frame: vector 13 chiều.
- Với mỗi file train: lấy trung bình các frame ổn định để có vector MFCC trung bình của file.
- Với mỗi nguyên âm: K-Means K=1 lấy một centroid từ toàn bộ frame train ổn định của nguyên âm đó.
- K=1: 5 nguyên âm → 5 centroid.

**Lời thuyết trình mẫu**

> “Mỗi frame ổn định cho ra một vector 13 chiều. Với mỗi nguyên âm, chương trình ghép tất cả frame train của 28 người rồi chạy K-Means với K=1 để tạo một centroid. Như vậy có năm centroid, một cho mỗi nguyên âm. File test được lấy trung bình MFCC theo frame thành vector 13 chiều rồi so khoảng cách Euclidean với năm tâm để chọn nhãn gần nhất.”

**Cách đọc hình:** Trục ngang là chỉ số hệ số MFCC, trục dọc là giá trị trung bình. Đường khác nhau cho thấy vector trung bình của các nguyên âm không giống nhau; phần này minh họa biểu diễn chứ không chứng minh mọi mẫu của từng lớp tách biệt hoàn toàn.

---

## Slide 6 — K-Means tạo nhiều prototype cho mỗi nguyên âm

**Mục tiêu slide:** Giải thích K có ý nghĩa gì trong code và quan sát các centroid thay đổi thế nào trên PCA khi tăng K.

**Hình minh họa:** PCA của cùng các frame MFCC train và các tâm cụm K=2 (cấu hình tốt nhất trong nhóm K=2..5; K=5 đồng hạng accuracy).

![Phân bố frame MFCC và tâm cụm K-Means K=2 sau khi chiếu PCA](outputs/fig5_pca_clusters_K2.png)

Chương trình cũng xuất cùng kiểu hình cho [K=1](outputs/fig5_pca_clusters_K1.png), [K=3](outputs/fig5_pca_clusters_K3.png), [K=4](outputs/fig5_pca_clusters_K4.png) và [K=5](outputs/fig5_pca_clusters_K5.png). Mỗi hình dùng cùng frame train làm nền; chỉ bộ centroid theo K thay đổi.

**Sơ đồ nên đặt trên slide**

```text
Train /a/: cùng pool frame MFCC → K-Means K tâm
Train /e/: cùng pool frame MFCC → K-Means K tâm
Train /i/: cùng pool frame MFCC → K-Means K tâm
Train /o/: cùng pool frame MFCC → K-Means K tâm
Train /u/: cùng pool frame MFCC → K-Means K tâm
Thử K=1,2,3,4,5 riêng biệt; mỗi mô hình có 5 × K prototype
```

**Phép so khớp đúng với code**

```text
x_test = trung bình các vector MFCC frame trong vùng ổn định của file test
d(v,k) = ||x_test - tâm_k_của_nguyên_âm_v||₂
dự đoán = nhãn nguyên âm của tâm có khoảng cách nhỏ nhất trong 5×K tâm
```

**Lời thuyết trình mẫu**

> “Với từng K, chương trình tạo K tâm cho mỗi nguyên âm, không phải K tâm cho cả năm nguyên âm gộp chung. K=1 tạo 5 tâm, K=2 tạo 10, K=5 tạo 25. Điểm so sánh là mọi K dùng cùng các frame MFCC train theo nguyên âm và cùng cách lấy trung bình vector test. K-Means được fit riêng ở mỗi K; vector test trung bình được so với tất cả 5×K tâm, rồi lấy nhãn của tâm gần nhất.”

**Giải thích hình PCA:** Mỗi điểm được chiếu từ không gian MFCC 13 chiều xuống 2 chiều để xem phân bố; điểm/tâm trên hình không còn thể hiện đầy đủ mọi chiều. Năm hình dùng cùng một tập frame, cùng cách fit PCA và cùng cách lấy mẫu điểm nền, nên có thể đối chiếu vị trí tâm giữa các K. PCA chỉ hỗ trợ trực quan, không phải bằng chứng thay thế accuracy hay confusion matrix.

**Kết quả huấn luyện được in và lưu:** Mỗi lần fit, console và `outputs/kmeans_training_summary.csv` ghi số frame train, inertia cuối, inertia/frame và số vòng lặp K-Means của từng nguyên âm. Biểu đồ `outputs/fig6_kmeans_training_inertia.png` vẽ inertia tổng và inertia/frame theo từng nguyên âm khi tăng K. Inertia là tổng bình phương khoảng cách frame-train đến tâm cụm; nó thường giảm khi K tăng, nhưng **không phải accuracy** và không chứng minh mô hình nhận dạng tốt hơn trên dữ liệu mới. Đọc biểu đồ này cùng hình PCA để xem cụm train được gom ra sao.

**Minh họa quá trình K-Means:** `outputs/fig9_kmeans_convergence.png` vẽ độ phân tán trung bình theo nguyên âm khi tăng số vòng lặp tối đa. Mỗi mốc chạy lại từ đầu với 20 lần khởi tạo và giữ kết quả tốt nhất theo tổng bình phương khoảng cách; đây là phép so sánh theo giới hạn vòng lặp, không phải quỹ đạo duy nhất của một lần khởi tạo.

**So sánh train và test:** `outputs/fig7_train_test_comparison.png` vẽ mỗi file thành một vector MFCC trung bình trên cùng PCA 2D; PCA và bước chuẩn hóa chỉ được fit bằng file train rồi áp dụng cho test. Màu chỉ nguyên âm, hình tròn/tam giác chỉ tập train/test, đường đứt nối tâm hai tập của cùng nguyên âm. Biểu đồ bên phải đặt accuracy train (đánh giá lại trên dữ liệu đã học, không độc lập) cạnh accuracy test cho K=1..5. Dùng hình này để quan sát sự khác nhau, không kết luận PCA 2D tự nó chứng minh nguyên nhân accuracy chênh lệch.

**Xem riêng từng nguyên âm:** `outputs/fig8_train_test_by_vowel.png` tách phân bố thành năm ô, mỗi ô cho một nguyên âm. Tất cả ô dùng chung phép chuẩn hóa, phép chiếu PCA và giới hạn trục. Hình tròn là file huấn luyện, tam giác là file kiểm thử; tâm và đường đứt cho thấy hướng dịch chuyển giữa hai tập. Chỉ diễn giải như minh họa hai chiều, không xem là kiểm định thống kê.

**Tập trung vào vector trung bình của từng file test:** `outputs/fig5_pca_test_file_means_K1.png` và `outputs/fig5_pca_test_file_means_K3.png` vẽ cùng 70 file test thành các chấm (trung bình 13 hệ số MFCC qua các frame), tô màu theo nhãn thật. Các ngôi sao là tâm K-Means train: một tâm/nguyên âm ở K=1 và ba tâm/nguyên âm ở K=3. Cả hai hình dùng PCA đã fit trên frame MFCC train như `fig5_pca_clusters_K1.png`, nên có thể so sánh vị trí test trên cùng hệ trục. Đây là hình phân bố, không mã hóa kết quả dự đoán đúng/sai.

**Nếu thầy hỏi vì sao K=1 tốt nhất:** “K=1 cũng là K-Means, chỉ tạo một centroid cho mỗi nguyên âm từ cùng pool frame train. K=1 đúng 64/70, cao hơn K=2/K=5 hai file và K=3 bảy file. K-Means tối ưu độ gom cụm trong train chứ không tối ưu accuracy test; thêm tâm có thể mô tả biến thiên train nhưng không làm ranh giới nguyên âm tốt hơn. Thấy rõ ở K=3: 6 mẫu `/e/` bị dự đoán thành `/a/`.”

---

## Slide 7 — Kết quả accuracy của MFCC và đối chiếu FFT

**Mục tiêu slide:** Trình bày con số thực nghiệm và nêu đúng nguồn của nhánh FFT.

**Hình minh họa:** Accuracy MFCC theo K và các mức NFFT của GitHub baseline.

![Accuracy MFCC theo K và so sánh với FFT baseline GitHub](outputs/fig3_accuracy_vs_K_and_FFT.png)

**Kết quả cần chỉ vào biểu đồ**

| Cấu hình MFCC | Số đúng | Accuracy |
|---|---:|---:|
| K=1, K-Means một tâm/nguyên âm | 64/70 | **91.43%** |
| K=2 | 62/70 | **88.57%** |
| K=3 | 57/70 | 81.43% |
| K=4 | 61/70 | 87.14% |
| K=5 | 62/70 | **88.57%** |

FFT baseline GitHub đạt 58/70 (82.86%) ở NFFT=512 và 59/70 (84.29%) ở NFFT=1024, 2048.

**Lời thuyết trình mẫu**

> “Trên 70 file test local, K-Means một tâm mỗi nguyên âm (K=1) đạt 64 mẫu đúng, tức 91.43%, cao nhất toàn bộ các cấu hình. Trong nhóm K=2..5, K=2 và K=5 cùng đạt 62/70, tức 88.57%; K=4 đạt 61/70; K=3 thấp nhất với 57/70. Vì K=2 và K=5 hòa, code chọn K=2 là cấu hình tốt nhất trong nhóm theo tie-break ít tâm hơn. Chương trình vẫn xuất ma trận cho cả năm K. Biểu đồ cũng đặt cạnh baseline FFT chưa tuning của bạn em trên GitHub, đạt 82.86 đến 84.29%. Accuracy không tăng đều khi tăng K.”

Ở cùng mẫu số 70, K=2 cao hơn FFT GitHub tốt nhất 4.28 điểm phần trăm (88.57% so với 84.29%); đây là chênh lệch quan sát được giữa hai kết quả, không phải kết luận công bằng tuyệt đối do chuẩn hóa, cửa sổ và nguồn chạy khác nhau.

**Cảnh báo so sánh cần nói cùng slide hoặc ở phần ghi chú**

> “Đường FFT là baseline trên GitHub của bạn em, còn MFCC là kết quả chạy local. BT2 v2 giữ cùng quy tắc phân đoạn, nhưng cách chuẩn hóa waveform/đoạn, cách xử lý kênh và cửa sổ đặc trưng chưa hoàn toàn giống nhau. Vì vậy đây là đối chiếu baseline theo yêu cầu, không chứng minh MFCC luôn tốt hơn FFT.”

**Nguồn BT1:** [`step3_accuracy_summary.csv`](https://github.com/nck345/101_HMMSpeechRecognition/blob/bt1-fft/results/step3_accuracy_summary.csv) chứa baseline 58/70, 59/70, 59/70. Không lấy các giá trị tuned 90% trong `bt1_accuracy_summary.csv` cho đồ thị này. File FFT local đính kèm cũng không phải nguồn số liệu Bài 1 cần trình bày.

---

## Slide 8 — Phân tích lỗi bằng các confusion matrix

**Mục tiêu slide:** Đọc lỗi cụ thể thay vì chỉ nêu một con số accuracy.

**Hình minh họa:** Confusion matrix của MFCC K=2, được chọn làm ma trận đại diện cho mức accuracy cao nhất trong nhóm K=2..5 (đồng hạng với K=5). Chương trình đã lưu riêng cả năm ma trận để so sánh.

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

**Đối chiếu nhanh độ đúng theo lớp qua mọi K**

| K | `/a/` | `/e/` | `/i/` | `/o/` | `/u/` | Lỗi nổi bật |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 14/14 | 13/14 | 14/14 | 11/14 | 12/14 | 3 mẫu `/o/`→`/a/` |
| 2 | 12/14 | 11/14 | 13/14 | 12/14 | 14/14 | `/e/` sai 3 mẫu |
| 3 | 12/14 | 7/14 | 13/14 | 11/14 | 14/14 | 6 mẫu `/e/`→`/a/` |
| 4 | 13/14 | 10/14 | 13/14 | 11/14 | 14/14 | `/e/` sai 4 mẫu |
| 5 | 12/14 | 11/14 | 13/14 | 12/14 | 14/14 | 3 mẫu `/e/`→`/a/` |

Ma trận CSV: [`K=1`](outputs/confusion_matrix_K1.csv), [`K=2`](outputs/confusion_matrix_K2.csv), [`K=3`](outputs/confusion_matrix_K3.csv), [`K=4`](outputs/confusion_matrix_K4.csv), [`K=5`](outputs/confusion_matrix_K5.csv). Hình tương ứng có tên `fig4_confusion_matrix_K1.png` đến `fig4_confusion_matrix_K5.png`.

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
2. K=1 (K-Means một tâm/nguyên âm) đạt 64/70 (91.43%), cao nhất trong lần chạy v2; hơn K=2/K=5 hai file.
3. Trong nhóm K=2..5, K=2 và K=5 đồng hạng 62/70 (88.57%); K=2 được chọn làm mô hình đại diện theo tie-break ít tâm hơn, nhưng output có đủ năm ma trận.
4. Mỗi file test tương ứng khoảng 1.43 điểm phần trăm; kết quả còn phụ thuộc tập test.
5. So sánh FFT sử dụng baseline GitHub, nên không kết luận đây là phép thử tuyệt đối công bằng giữa mọi chi tiết pipeline.

**Lời kết mẫu**

> “Tóm lại, K-Means với một tâm cho mỗi nguyên âm đạt cao nhất toàn bảng với 64 trên 70 file. Trong nhóm K=2..5, K=2 và K=5 cùng đạt 62 trên 70; K=2 là mô hình gọn hơn khi cần chọn một cấu hình đại diện. Nhóm lưu đủ dự đoán và ma trận cho năm K nên có thể kiểm tra cụ thể lớp nào thay đổi. Kết quả cho thấy accuracy không tăng đều theo K và chưa đủ để kết luận MFCC luôn vượt FFT.”

---

## Các câu hỏi thầy có thể hỏi

### “MFCC có còn dùng FFT không?”

Có. Trong pipeline MFCC, FFT vẫn được dùng để có phổ của frame. MFCC tiếp tục xử lý phổ đó qua các dải Mel, log năng lượng và DCT để tạo vector hệ số.

### “Một frame MFCC có bao nhiêu giá trị?”

13 giá trị, từ c0 đến c12. Với WAV 16 kHz, cửa sổ 25 ms tương ứng 400 mẫu; bước 10 ms tương ứng 160 mẫu. NFFT của nhánh MFCC là 512.

### “K-Means có phân loại trực tiếp nguyên âm không?”

K-Means không nhận nhãn nguyên âm như một classifier phân biệt có giám sát. Trong code, dữ liệu train đã được chia theo nhãn nguyên âm; K-Means được chạy riêng trên các frame của từng nguyên âm để tạo codebook. Khi test, chương trình so khoảng cách tới codebook của từng nguyên âm rồi chọn nguyên âm có khoảng cách nhỏ nhất.

### “Vì sao K=1 còn tốt hơn K=2..5?”

“K=1 cũng là K-Means, nhưng chỉ có một tâm cho mỗi nguyên âm. Nó đúng 64/70, còn K=2 và K=5 đúng 62/70. So với K=1, K=2 sửa 3 file nhưng đồng thời làm sai 5 file vốn đúng; K=3 sửa 2 nhưng làm sai thêm 9. Ma trận chỉ ra lỗi cụ thể: K=3 dự đoán 6 mẫu `/e/` thành `/a/`.”

“Với dữ liệu này, centroid K=1 đã đủ gần các vector test đúng. Khi chia pool frame train thành nhiều cụm, các tâm phụ mô tả chi tiết hơn biến thiên train nhưng không đảm bảo tăng phân biệt lớp trên test. K-Means tối ưu độ chụm trong cụm, không tối ưu trực tiếp accuracy. Vì vậy, **trên split 70 file này, K=1 là cấu hình có accuracy cao nhất**; đây không phải quy luật cho split khác.”

**Cách kiểm tra mẫu cụ thể:** mở [`test_predictions_all_K.csv`](outputs/test_predictions_all_K.csv) để xem cùng một file được dự đoán ra sao ở K=1..5; các file dự đoán riêng có tên `test_predictions_K1.csv` đến `test_predictions_K5.csv`.

K=2 và K=5 cùng đạt 88.57%; K=2 được chọn khi hòa vì có ít tâm hơn trong nhóm K=2..5. K=1 cao nhất toàn bảng với 91.43%, và ma trận K=1 cũng được xuất riêng.

### “Code chấm K≥2 như thế nào?”

Code lấy trung bình các frame MFCC ổn định của file test thành một vector 13 chiều, sau đó tính 5×K khoảng cách Euclidean đến các tâm K-Means và chọn tâm có khoảng cách nhỏ nhất. Nhãn của tâm gần nhất là dự đoán.

### “Kết quả có khớp chính xác quy mô dữ liệu ghi trong đề không?”

Local hiện có 28 người nói/140 file train và 14 người nói/70 file test. Khi báo cáo cần nói số thực tế đã chạy, không thay bằng con số khác trong đề. Nếu đề yêu cầu cứng một split khác, cần xác nhận với giảng viên.

### “Baseline FFT của Bài 1 lấy ở đâu? Có lấy kết quả tuned không?”

Lấy số baseline chưa tuning từ [`step3_accuracy_summary.csv`](https://github.com/nck345/101_HMMSpeechRecognition/blob/bt1-fft/results/step3_accuracy_summary.csv) trên branch `bt1-fft`: 58/70 ở NFFT=512 và 59/70 ở NFFT=1024, 2048. Branch có kết quả tuned 90% riêng, nhưng không dùng trong phần so sánh này theo yêu cầu. CSV FFT local đính kèm không phải kết quả Bài 1 đang trình bày.

## Checklist trước khi thuyết trình

- [ ] Mở thử tất cả hình nhúng trong file Markdown.
- [ ] Trên slide kết quả, ghi rõ `64/70 = 91.43%` cho K-Means K=1; K=2 và K=5 cùng `62/70 = 88.57%`.
- [ ] Ghi rõ mọi K dùng K-Means trên cùng pool frame train; K=1 tạo một tâm/nguyên âm.
- [ ] Nêu K=2 được chọn làm đại diện nhóm K=2..5 khi hòa với K=5; chương trình vẫn xuất ma trận và dự đoán cho mọi K.
- [ ] Ghi rõ FFT trên biểu đồ so sánh là baseline chưa tuning từ branch GitHub `bt1-fft`.
- [ ] Không lấy kết quả tuned 90% của branch GitHub hoặc kết quả FFT local thay cho baseline.
- [ ] Không nói K-Means càng nhiều cụm càng tốt, và không dùng PCA làm bằng chứng accuracy.
- [ ] Nêu giới hạn: 70 file test, mỗi file tương đương khoảng 1.43 điểm phần trăm; local split khác số lượng mô tả trong đề.
