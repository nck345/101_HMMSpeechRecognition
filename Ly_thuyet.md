# MFCC và Mel — giải thích từ cơ sở đến kết quả Bài 2

Tài liệu này giải thích **vì sao** pipeline MFCC hoạt động, cách đọc hình từ dữ liệu BT2 thật, và cách trả lời câu hỏi thường gặp. Phần lý thuyết trong tài liệu tham khảo CMU tập trung vào phổ, bao phổ, cepstrum và phân tích Mel; phần triển khai bên dưới đối chiếu trực tiếp với code `BT2_v2`.

## 1. Bức tranh tổng quát

MFCC không phải một phép biến đổi trực tiếp từ waveform thành nhãn. Với mỗi frame tiếng nói, pipeline lần lượt:

```text
waveform → cửa sổ → phổ công suất → bộ lọc Mel → log → DCT → 13 MFCC
```

Sau đó BT2 lấy các frame thuộc vùng nguyên âm ổn định, trung bình chúng thành vector của file, rồi so vector đó với các vector đại diện đã học từ train. Mỗi MFCC là một mô tả số gọn của **hình dạng phổ** trong một frame; bản thân nó không phải tên nguyên âm, không phải tần số formant, và cũng không phải một band Mel riêng lẻ.

## 2. Vì sao phổ có thông tin về nguyên âm?

Khi phát âm nguyên âm hữu thanh, dây thanh tạo nguồn âm có các thành phần hài. Âm thanh đi qua đường thanh âm; hình dạng và kích thước đường thanh âm làm một số vùng tần số được cộng hưởng mạnh hơn. Các cộng hưởng này thường được quan sát thành những đỉnh bao phổ gọi là **formant**.

Vì vậy có thể hình dung phổ tiếng nói gồm:

- **Cấu trúc mịn:** các hài và chi tiết phụ thuộc nguồn âm, cao độ, cách phát âm và phép ghi âm.
- **Bao phổ trơn:** hình dạng cộng hưởng của đường thanh âm, mang thông tin hữu ích để phân biệt nguyên âm.

Formant là đặc tính âm học có ý nghĩa, nhưng MFCC không đo trực tiếp F1, F2, F3. MFCC nén hình dạng phổ thành một dãy hệ số; thông tin của bao phổ có thể được giữ lại gián tiếp trong các hệ số đó.

## 3. Cepstrum: trực giác về phổ mịn và chi tiết nhanh

Một mô hình đơn giản của phát âm là nguồn âm đi qua bộ lọc đường thanh âm:

\[
s[n]=e[n]*h[n]
\]

Trong miền tần số, phép chập trở thành phép nhân:

\[
S(f)=E(f)H(f)
\]

Lấy log độ lớn biến phép nhân thành phép cộng:

\[
\log |S(f)|=\log |E(f)|+\log |H(f)|
\]

Nếu biến đổi ngược log-phổ về một trục giả thời gian, ta có **cepstrum**; trục này thường gọi là *quefrency*. Trực giác là thành phần biến thiên chậm theo tần số (bao phổ) tập trung về vùng quefrency thấp hơn, còn cấu trúc tuần hoàn nhanh như khoảng cách giữa các hài có thể tạo thành phần ở quefrency cao hơn. Đây là cách nhìn để hiểu vì sao biến đổi cepstral có thể giúp tách bao phổ khỏi chi tiết hài; không nên hiểu rằng mỗi hệ số luôn tương ứng chính xác với một bộ phận vật lý riêng.

**Phân biệt quan trọng:** bài giảng CMU dùng cepstrum/biến đổi Fourier ngược của log-phổ để giải thích ý tưởng. MFCC thực tế trong BT2 không tính IFFT trên log-phổ FFT. Code gom phổ qua các bộ lọc Mel, lấy log năng lượng của các dải đó, rồi dùng **DCT-II**. Đây là biểu diễn cepstral theo thang Mel, không phải phép tính y hệt real cepstrum cổ điển.

## 4. Mel filterbank làm gì?

Tai người không cảm nhận khoảng cách tần số theo cùng một độ phân giải ở mọi nơi. Một mô tả gần đúng là ta nhạy hơn với thay đổi nhỏ ở vùng tần số thấp; ở vùng cao có thể dùng các dải rộng hơn. Thang Mel và các filterbank mô phỏng ý tưởng phân giải không đồng đều đó.

Một công thức thường gặp để minh họa phép đổi từ Hz sang Mel là:

\[
m=2595\log_{10}\left(1+\frac{f}{700}\right)
\]

Đây là công thức kiểu HTK thường được dùng để giảng giải; **BT2 không dùng đúng công thức HTK này**. `librosa` trong code chạy với `htk=False`, tức thang Mel Slaney. Với trục Hz tuyến tính, các tâm filter không cách đều như các bin FFT: ở vùng cao, khoảng cách Hz giữa các tâm tăng lên. Filter tam giác lân cận chồng lấp và mỗi filter cộng có trọng số năng lượng của một vùng phổ:

\[
E_r=\sum_k H_r[k]\,|X[k]|^2
\]

Trong đó \(X[k]\) là FFT của frame, \(H_r[k]\) là filter Mel thứ \(r\), và \(E_r\) là năng lượng của dải đó. Đây là bước **gộp và làm trơn** phổ: thay vì giữ mọi bin tuyến tính, ta giữ năng lượng theo một số dải cảm nhận. Vì đã gộp thông tin, không thể khôi phục chính xác phổ FFT ban đầu chỉ từ các MFCC.

## 5. Từ log-Mel đến MFCC

### 5.1 Lấy log

Năng lượng sau filterbank có độ lớn chênh lệch đáng kể. Log nén dải động và làm phép biến đổi phù hợp hơn với mô hình cộng của các thành phần phổ:

\[
L_r=10\log_{10}(E_r)
\]

Trong code, `librosa.power_to_db` dùng mức tham chiếu 1, sàn số học và giới hạn động 80 dB. Vì vậy hình log-Mel thể hiện mức tương đối theo cấu hình này, không phải phép đo dB SPL đã hiệu chuẩn bằng micro.

### 5.2 DCT-II

DCT biểu diễn dãy log năng lượng Mel bằng tổng các dạng cosin có độ biến thiên khác nhau theo chỉ số dải:

\[
c_j=\alpha_j\sum_{r=0}^{R-1} L_r
\cos\left[\frac{\pi j(r+\frac12)}{R}\right]
\]

Trong đó \(R\) là số dải Mel và \(\alpha_j\) là hệ số chuẩn hóa trực giao. BT2 dùng DCT type II, `norm="ortho"`, rồi giữ 13 hệ số \(c_0,\ldots,c_{12}\).

- \(c_0\) gần với mức trung bình của log năng lượng qua các dải Mel, nhưng **không đồng nhất với RMS waveform**.
- Các hệ số bậc thấp thường mô tả biến thiên rộng của bao phổ.
- Các hệ số bậc cao hơn mô tả thay đổi nhanh hơn dọc theo trục dải Mel.
- Một hệ số không đại diện cho một tần số, một formant, hay một dải Mel cụ thể.

Chỉ giữ 13/128 hệ số tạo vector gọn, nhưng cũng bỏ bớt chi tiết. Các giá trị c0–c12 được dùng chung như một vector đặc trưng để tính khoảng cách Euclidean.

## 6. Cấu hình MFCC thật trong BT2_v2

| Tham số | Giá trị triển khai |
|---|---|
| Tần số lấy mẫu | 16 kHz |
| Frame / hop | 25 ms / 10 ms, tương ứng 400 / 160 mẫu |
| FFT | `n_fft=512`; lưới cách nhau 31.25 Hz, nhưng độ phân giải vật lý vẫn bị giới hạn bởi frame 25 ms và cửa sổ |
| Cửa sổ | Hann mặc định của librosa |
| Căn frame | `center=False` khi đoạn ổn định đủ dài |
| Phổ | Công suất, tương ứng bình phương độ lớn FFT |
| Filterbank | 128 dải, 0–8 kHz, thang Slaney (`htk=False`), chuẩn hóa Slaney |
| Log và DCT | log-power theo `librosa`; DCT-II, chuẩn hóa trực giao |
| Đầu ra | 13 hệ số, có cả \(c_0\); không thêm pre-emphasis hoặc delta |
| Trước khi trích | Lấy 1/3 giữa của vùng hoạt động rồi RMS-normalize đoạn đó |

Ở 16 kHz, frame 25 ms có 400 mẫu. `n_fft=512` đệm thêm số 0 để tính FFT; việc này làm lưới tần số dày hơn so với FFT 400 điểm nhưng không kéo dài dữ liệu quan sát và không tự tạo thêm thông tin.

Mỗi file trở thành ma trận \(M\times13\), với \(M\) frame. Trong BT2_v2, vector test là trung bình MFCC của các frame trong file. Để so sánh K nhất quán, với mỗi nguyên âm chương trình dùng cùng pool tất cả frame train để fit K-Means cho từng K=1..5; vector test trung bình được so với các tâm tương ứng.

## 7. Hình minh họa lấy từ dữ liệu BT2 thật

### 7.1 Theo dấu từng bước của một mẫu `/a/`

Hình dưới được tạo từ file train `01MDA/a.wav`, không phải hình vẽ giả lập. Nó lần lượt chỉ ra đoạn ổn định, phổ công suất một frame, một phần filterbank Mel, năng lượng log-Mel, spectrogram log-Mel và 13 MFCC của các frame. Script tái dựng log-Mel/DCT và kiểm tra các hệ số khớp với đầu ra MFCC của pipeline BT2_v2.

![Pipeline MFCC trên mẫu thật 01MDA/a.wav](outputs/fig_mfcc_mel_pipeline_real_sample.png)

**Cách đọc khi thuyết trình:**

1. Vùng cam là một frame 25 ms được chọn để lần theo pipeline; các frame liên tiếp dịch 10 ms.
2. Phổ công suất giữ nhiều đỉnh nhỏ theo tần số; đây là đầu vào trước Mel.
3. Panel filterbank chỉ vẽ 12/128 filter, phóng to 0–2 kHz. Mỗi filter được chia cho đỉnh riêng **chỉ để nhìn hình tam giác**; trọng số feature thật trong code vẫn là filter Slaney, không phải các đường đã chuẩn hóa ở panel này.
4. Panel log-Mel cho biết năng lượng frame sau khi gom theo dải và đổi log.
5. Spectrogram cho thấy dãy log-Mel thay đổi qua thời gian ở đoạn ổn định.
6. Heatmap cuối là 13 hệ số MFCC theo từng frame; mẫu này có 5 frame, nên ma trận minh họa có dạng \(5\times13\).

Không gọi các đỉnh trên log-Mel là “formant F1/F2 đo được”. Đây là năng lượng theo các filter Mel, không phải phép ước lượng formant.

### 7.2 Năm vector đại diện cho năm nguyên âm

Hình sau vẽ centroid K=1 của mỗi nguyên âm, được K-Means học từ toàn bộ frame train của 28 người nói. Vùng tô ở đồ thị bên phải biểu diễn ±0.5 độ lệch chuẩn của các vector MFCC trung bình theo file; đó không phải khoảng tin cậy. Đây là hình minh họa centroid và mức dao động giữa các file, không phải ranh giới phân loại.

![Năm vector MFCC trên dữ liệu train 28 người](outputs/fig2_five_vowel_mfcc_vectors.png)

Có thể chỉ vào hình để nói rằng các nguyên âm có mẫu hình vector khác nhau trên nhiều hệ số. Một vài hệ số có giá trị trung bình gần nhau hoặc vùng dao động chồng lấp; vì vậy không nên nói “chỉ nhìn một hệ số là tách chắc chắn được nguyên âm”. Bộ phân loại dùng cả vector 13 chiều.

### 7.3 So sánh FFT và MFCC trên cùng frame

Hình dưới giữ cùng một frame 25 ms, nhưng hai nhánh có cửa sổ và đầu ra khác nhau: FFT vẽ biên độ theo tần số; MFCC vẽ 13 hệ số sau Mel, log và DCT. Hai trục tung không cùng đơn vị, nên so sánh bằng hình dạng và số chiều, không so sánh trực tiếp độ cao cột.

![FFT và MFCC của cùng frame thật](outputs/fig2b_fft_vs_mfcc_same_frame.png)

## 8. Liên hệ với kết quả nhận dạng của BT2

Trên split local hiện tại có 70 file test, các accuracy đã đo là:

| K | Đúng / 70 | Accuracy |
|---:|---:|---:|
| 1 | 64 | 91.43% |
| 2 | 62 | 88.57% |
| 3 | 57 | 81.43% |
| 4 | 61 | 87.14% |
| 5 | 62 | 88.57% |

K=1 tốt nhất **trên split và pipeline này**; điều đó không chứng minh K=1 luôn tốt hơn. K=1 là một centroid/nguyên âm, lấy từ toàn bộ frame train của nguyên âm đó. Khi tăng K, K-Means chia cùng pool frame thành nhiều cụm; inertia train giảm, nhưng không tối ưu trực tiếp tỷ lệ phân loại đúng trên test. Các tâm phụ có thể mô tả biến thiên người nói/frame mà không làm lớp dễ phân biệt hơn. K=2 sửa được một số mẫu sai của K=1 nhưng làm sai thêm một số mẫu trước đó đúng; K=3 có thêm nhiều lỗi `/e/` bị dự đoán thành `/a/`.

Với 70 file test, một file tương ứng khoảng 1.43 điểm phần trăm. Vì vậy hãy trình bày số liệu cụ thể, đồng thời giới hạn kết luận vào tập test này. Xem thêm [README BT2_v2](README.md) để biết nguồn dữ liệu, output và cách chạy.

## 9. Kịch bản nói ngắn gọn

> “MFCC bắt đầu từ phổ của từng frame, nhưng thay vì giữ mọi bin FFT tuyến tính, nhóm gom công suất qua 128 filter Mel. Thang Mel phân bổ các filter không đều trên trục Hz để mô tả phổ gọn hơn theo độ phân giải thính giác. Sau đó nhóm lấy log năng lượng và DCT-II để thu 13 hệ số c0 đến c12. Các hệ số này mô tả hình dạng phổ ở dạng nén, không phải formant đo trực tiếp. Hình bên trái lần theo pipeline từ chính mẫu `/a/` trong tập train; heatmap cuối là 5 frame, mỗi frame 13 hệ số. Hình năm nguyên âm cho thấy các prototype MFCC khác nhau nhưng vẫn có dao động giữa người nói. Trên 70 file test, K-Means một tâm (K=1) đạt 91.43%, cao hơn K=2 đến 5 trong lần chạy này; K-Means giảm độ phân tán train chứ không trực tiếp tối ưu accuracy test.”

## 10. Câu hỏi giảng viên có thể hỏi

**MFCC có phải formant không?**  
Không. Formant là cộng hưởng của đường thanh âm, thường được ước lượng thành các tần số F1/F2/F3. MFCC là hệ số của log năng lượng Mel; nó có thể giữ thông tin về bao phổ nhưng không phải danh sách formant.

**Tại sao lấy log?**  
Log nén chênh lệch năng lượng lớn và đổi quan hệ nhân của các thành phần phổ thành quan hệ cộng ở mức log. Trong chương trình, log còn có sàn và giới hạn động số để xử lý giá trị rất nhỏ.

**DCT dùng để làm gì?**  
DCT biểu diễn 128 log năng lượng Mel bằng các hệ số cô đọng theo mức độ biến thiên dọc trục dải. BT2 chỉ giữ 13 hệ số đầu làm vector đặc trưng.

**\(c_0\) có phải năng lượng/RMS không?**  
Không đồng nhất. \(c_0\) chịu ảnh hưởng của mức log năng lượng Mel tổng quát, còn RMS đo biên độ trung bình bình phương của waveform. RMS-normalize giúp giảm khác biệt âm lượng nhưng không biến \(c_0\) thành hằng số.

**MFCC có luôn tốt hơn FFT không?**  
Không có bảo đảm tổng quát. MFCC nén và làm trơn thông tin phổ; việc có lợi hay không phụ thuộc dữ liệu, phân đoạn, chuẩn hóa, số chiều và bộ phân loại. Kết quả hiện tại cho thấy MFCC K=1 đạt cao hơn baseline FFT trong so sánh đã chạy, nhưng không phải định luật cho bộ dữ liệu khác.

**Vì sao K-Means tăng K mà accuracy giảm?**  
K-Means tối ưu độ gom cụm trong train, không tối ưu trực tiếp độ chính xác phân lớp trên test. Thêm tâm có thể mô tả chi tiết hơn biến thiên train mà không giúp ranh giới nguyên âm tổng quát tốt hơn.

## 11. Tài liệu tham khảo

- CMU, [Spectrogram, Cepstrum and Mel-Frequency Analysis](<../Tai lieu tham khao/Spectrogram-Cepstrum-and Mel-Frequency Analysis_CMU.pdf>), đặc biệt các slide/trang 17–21 về phổ, formant và cepstrum; 41–49 về Mel filterbank và MFCC.
- Mã triển khai: [`mfcc_kmeans.py`](mfcc_kmeans.py), hàm `extract_mfcc_frames_and_mean`.
- Script tái tạo hình và kiểm tra MFCC: [`plot_mfcc_mel_explanation.py`](plot_mfcc_mel_explanation.py).
