# BT4 — Pipeline và kịch bản thuyết trình

> **Phân biệt kết quả:** thư mục hiện có tập train A–T, chưa có tập test GV cung cấp. Các số trong `validation_accuracy_GMMHMM.csv` và confusion matrix validation là dự đoán out-of-fold theo speaker, không được gọi là kết quả test. Khi chạy `--mode test`, các file `test_*` và hình Viterbi được tạo từ test thật.

## Slide 1 — Mục tiêu bài toán

**Hình:** `outputs/fig_bt4_pipeline.png`

**Nội dung trên slide**

- Nhận dạng 1 từ tiếng Việt đọc rời rạc, không phụ thuộc người nói.
- 52 từ; đầu vào một WAV; đầu ra một nhãn từ.
- MFCC 39 chiều + một GMM-HMM cho từng từ.

**Lời nói**

“BT4 mở rộng bài toán HMM từ nguyên âm sang từ đơn. Mỗi file chứa một từ cùng khoảng lặng ở hai đầu. Ta không ghép các từ thành câu; với một chuỗi đặc trưng đầu vào, hệ thống tính mức phù hợp với từng mô hình từ rồi chọn mô hình có log-likelihood cao nhất.”

“Các ô trên pipeline ghi kích thước dữ liệu trung gian. Ví dụ thật `A/A01.wav`: 27.640 sample ban đầu, sau cắt còn 5.840 sample; trích ra ma trận 37 frame × 39 chiều. Số frame T thay đổi theo độ dài từ, còn số chiều 39 giữ cố định.”

**Chuyển ý:** “Trước khi xây dựng mô hình, cần phân biệt chính xác dữ liệu train, validation và test.”

## Slide 2 — Dữ liệu và gán nhãn

**Hình:** `outputs/fig_word_silence_trimming.png`

**Nội dung trên slide**

- Train hiện có 20 speakers A–T × 52 từ = 1.040 WAV.
- Số ở cuối tên file ánh xạ sang VC001–VC052 trong `word_labels.csv`.
- Test của GV chưa có trong workspace.

**Lời nói**

“Các file trong cùng thư mục speaker không được chia ngẫu nhiên ra train và validation. Nếu cùng một người xuất hiện ở cả hai phía, hệ thống có thể học đặc điểm giọng của người đó và làm kết quả lạc quan giả. Vì vậy validation được chia theo speaker: một speaker chỉ nằm trong một fold.”

**Điểm cần nói rõ:** “Chưa có test GV nên hiện tại em chỉ báo cáo cross-validation. Em không dùng validation thay tên thành test.”

## Slide 3 — Bỏ khoảng lặng nhưng giữ toàn bộ từ

**Hình:** `outputs/fig_word_silence_trimming.png`

**Nội dung trên slide**

- RMS khung 25 ms, bước 10 ms.
- Ngưỡng hoạt động bằng 5% RMS cực đại.
- Giữ từ từ frame hoạt động đầu đến frame hoạt động cuối và thêm đệm 1 frame.

**Lời nói**

“Năng lượng ngắn hạn giúp xác định vùng có tiếng nói. Vì đây là từ đơn, em giữ toàn bộ khoảng giữa onset và offset, không lấy một phần ba ở giữa như với nguyên âm ổn định. Nhờ vậy các phụ âm và khoảng đóng ngắn bên trong từ không bị cắt. Phần lặng trước và sau từ được loại bỏ.”

## Slide 4 — Từ waveform thành chuỗi MFCC 39 chiều

**Hình:** `outputs/fig_bt4_pipeline.png`

**Nội dung trên slide**

- Mỗi frame: 13 hệ số MFCC C0–C12.
- Thêm delta và delta-delta: 13 + 13 + 13 = 39.
- Frame cách nhau 10 ms nên mỗi file trở thành một chuỗi vector, không phải một vector trung bình duy nhất.

**Lời nói**

“MFCC biểu diễn bao phổ trên thang Mel. Ta lấy 13 hệ số C0–C12; delta và delta-delta bổ sung thông tin thay đổi theo thời gian. HMM cần chuỗi quan sát để mô tả các phần đầu–giữa–cuối của từ; nếu chỉ lấy trung bình cả file thì sẽ vứt bỏ thứ tự phát âm.”

“Sau khi trừ trung bình từng chiều trong một utterance, bộ chuẩn hóa theo chiều được fit chỉ trên phần train của fold. Khi chấm validation, chỉ dùng đúng bộ chuẩn hóa ấy để tránh rò rỉ.”

## Slide 5 — Mỗi từ có một HMM trái-phải

**Hình:** `outputs/fig_hmm_topology_best.png`

**Nội dung trên slide**

- 52 từ → 52 mô hình riêng.
- Re-train sau khi chọn tham số sẽ lưu `outputs/models/VC001.pkl` … `VC052.pkl`, kèm scaler và manifest.
- Start ở state đầu; được lặp tại state hiện tại hoặc chuyển sang state kế tiếp.
- Mỗi state phát ra một hỗn hợp 1–3 Gaussian diagonal; prior variance nhỏ ngăn covariance suy biến.

**Lời nói**

“Mỗi trạng thái đại diện một giai đoạn âm học tương đối trong từ. Topology trái-phải phù hợp vì tiếng nói diễn ra theo thời gian từ đầu đến cuối. Không cho phép nhảy lùi hoặc nhảy qua state. Các tham số chuyển trạng thái và tham số Gaussian được ước lượng từ những chuỗi train của đúng từ đó.”

**Giải thích diagonal covariance:** “Trong mỗi state/mixture, covariance diagonal giả sử các chiều đặc trưng độc lập có điều kiện. Cách này giảm số tham số so với covariance đầy đủ, phù hợp khi lượng mẫu cho mỗi từ còn hạn chế. Đây là giả định của mô hình emission, không có nghĩa MFCC thực tế hoàn toàn độc lập.”

## Slide 6 — EM/Baum–Welch học tham số

**Hình:** `outputs/fig_em_convergence_all_words.png` (đủ 52 từ); phóng lớn một ô hoặc dùng `outputs/fig_em_convergence_best_word.png` để giải thích chi tiết.

**Nội dung trên slide**

- E-step: ước lượng state/mixture nào có khả năng sinh từng frame.
- M-step: cập nhật xác suất chuyển trạng thái, trọng số, trung bình và variance.
- Đồ thị tổng hợp thể hiện log-likelihood theo vòng EM của cả 52 mô hình; số liệu đầy đủ ở `em_log_likelihood_history_best.csv`. Hình riêng “Chủ” dùng để giải thích một đường cụ thể.

**Lời nói**

“Ban đầu state là ẩn, nên ta không có nhãn state cho từng frame. EM lặp giữa ước lượng xác suất gán frame cho state và cập nhật tham số để tăng khả năng sinh chuỗi quan sát. Khi log-likelihood thay đổi rất ít hoặc đạt số vòng tối đa thì dừng. Hình tổng hợp cho phép xem tất cả 52 đường; em dùng ô của từ Chủ để giải thích chi tiết.”

“Ở lần fit lại cấu hình tốt nhất, 5/52 mô hình dừng trước giới hạn 30 vòng, còn 47/52 chạm giới hạn. Em không kết luận cả 52 mô hình đã hội tụ theo tolerance; diagnostics có delta cuối để kiểm tra từng mô hình.”

**Nếu đồ thị không tăng đều:** “EM có thể nhạy với khởi tạo và số mẫu hữu hạn; em kiểm tra likelihood hữu hạn, covariance dương và ma trận chuyển tiếp hợp lệ, không kết luận chỉ dựa vào hình.”

## Slide 7 — Chọn nStates và nMixes bằng speaker-wise CV

**Hình:** `outputs/fig_validation_accuracy_GMMHMM.png`

**Nội dung trên slide**

- N_MFCC cố định 39.
- nStates = 3, 4, 5, 6, 7; nMixes = 1, 2, 3.
- 5-fold GroupKFold theo speaker; cùng số người nói ở mỗi lớp.
- Cấu hình tốt nhất: nStates=6, nMixes=3; 799/1.040 = **76,83%** out-of-fold.

| nStates | nMixes=1 | nMixes=2 | nMixes=3 |
|---:|---:|---:|---:|
| 3 | 58,75% | 69,42% | 74,52% |
| 4 | 61,83% | 72,02% | 74,81% |
| 5 | 66,54% | 71,44% | 76,25% |
| 6 | 67,69% | 74,52% | **76,83%** |
| 7 | 67,31% | 75,38% | 75,77% |

**Lời nói**

“Trong mỗi fold, 16 speaker được dùng để train và 4 speaker làm validation. Mỗi file validation được chấm bởi 52 mô hình và lấy nhãn có log-likelihood cao nhất. Tổng cộng đúng 799 trên 1.040 file, tức 76,83%. Accuracy cao nhất trong grid là cấu hình 6 state, 3 mixture. Accuracy không tăng đều theo số state; tăng độ phức tạp không đảm bảo tăng chất lượng.”

“Đây là CV dùng để lựa chọn tham số trên cùng grid, nên không gọi là ước lượng test độc lập. Sau khi chốt tham số, em sẽ báo riêng test của giảng viên.”

**Khi có test:** “Không chỉnh tham số theo test. Sau khi chốt tham số bằng train/CV, fit lại 52 mô hình trên toàn bộ train rồi mới chạy test GV một lần.”

## Slide 8 — Confusion matrix 52 từ

**Hình hiện có:** `outputs/fig_validation_confusion_matrix_best.png`  
**Sau khi có test:** `outputs/fig_test_confusion_matrix.png`

**Nội dung trên slide**

- Hàng: từ thật; cột: từ dự đoán.
- Đường chéo: đúng; ngoài đường chéo: nhầm giữa hai từ.
- CSV có toàn bộ số liệu để tra từng cặp, hình đánh dấu ô đúng nhiều nhất và nhầm lẫn lớn nhất.

**Lời nói**

“Accuracy tổng hợp cho biết tỷ lệ đúng toàn cục, còn confusion matrix chỉ ra những từ cụ thể nào bị nhầm. Trong 20 mẫu mỗi từ của validation, Lui, Đúng và Thổ địa đúng 19 mẫu; Tới đúng 11 mẫu, E và To đúng 12 mẫu. Cặp nhầm lớn nhất là E thành A với 5 file; Sai thành Xóa và Tới thành Tươi mỗi cặp 4 file. Đây là số liệu của tập hiện tại, chưa đủ để kết luận nguyên nhân ngữ âm tổng quát.”

## Slide 9 — Trực quan từ trên hai chiều MFCC

**Hình:** `outputs/fig_mfcc_2d_word_space.png`

**Nội dung trên slide**

- Mỗi chấm là một utterance train; màu biểu diễn word index.
- Trục là trung bình C0 và C1 tĩnh của utterance.
- Mapping word index → VC code/từ ở `word_labels.csv`.

**Lời nói**

“Đây là cách trực quan 2D theo gợi ý mới của thầy: lấy hai chiều MFCC để xem các từ phân bố thế nào. Hình chỉ dùng trung bình C0/C1 tĩnh theo thời gian để vẽ, còn HMM dùng chuỗi đầy đủ 39 chiều. Vì vậy các cụm chồng lấn trên hình không chứng minh mô hình thất bại; ngược lại, hai chiều này cũng không đủ để chứng minh mô hình nhận dạng tốt. Kết luận định lượng phải dựa trên CV/test và confusion matrix.”

“Ở dữ liệu hiện tại, nhiều màu chồng lấn khá rõ. Điều đó cho thấy không nên kỳ vọng chỉ nhìn C0–C1 là phân loại hết 52 từ; HMM còn dùng 37 chiều còn lại và sự biến đổi theo thời gian.”

## Slide 10 — Viterbi giải thích đường đi qua state

**Hình sau khi có test:** `outputs/fig_viterbi_test_samples.png`  
**Dữ liệu theo từng frame:** `outputs/viterbi_state_paths.csv`

**Nội dung trên slide**

- 5 file test được lấy ngẫu nhiên với seed cố định.
- HMM dự đoán từ bằng log-likelihood cao nhất.
- Viterbi tìm chuỗi state có xác suất lớn nhất bên trong mô hình từ được chọn.

**Lời nói**

“Hai câu hỏi khác nhau thường bị nhầm: nhận dạng từ là chọn mô hình có likelihood cao nhất; Viterbi là tìm state path tốt nhất khi đã xét một mô hình. Hình ghép waveform đoạn từ với state theo từng frame, cho thấy mô hình gán các phần thời gian của utterance vào các state. Đường này không phải nhãn âm vị được giám sát, vì dữ liệu không có căn chỉnh phoneme.”

**Trạng thái hiện tại:** “Chưa có test GV nên hình Viterbi 5 mẫu test chưa thể tạo. Khi nhận test, chạy chế độ `--mode test`; chương trình sẽ tạo hình và CSV.”

## Câu hỏi thầy có thể hỏi

**Vì sao không dùng random split theo file?**  
Vì cùng speaker sẽ có mặt trong cả hai phía, làm CV không còn phản ánh speaker-independent. GroupKFold giữ toàn bộ file của speaker trong đúng một fold.

**Vì sao một mô hình cho mỗi từ?**  
Đây là nhận dạng từ rời rạc, mỗi nhãn từ có chuỗi train riêng; khi nhận dạng, đánh giá chuỗi đầu vào dưới cả 52 mô hình rồi chọn likelihood lớn nhất.

**nStates có phải số phoneme chính xác của từ không?**  
Không. Đây là số state HMM được thử như siêu tham số. Các state là phân đoạn âm học ẩn, không được gán trực tiếp phoneme trong bộ nhãn hiện tại.

**nMixes tăng có luôn làm accuracy tăng không?**  
Không. Mô hình nhiều mixture linh hoạt hơn nhưng có nhiều tham số, dễ thiếu dữ liệu/overfit. Chọn theo speaker-wise CV, không theo test.

**Diagonal covariance nói gì?**  
Mỗi Gaussian dùng variance riêng từng chiều, không mô hình hóa tương quan chéo trong cùng state/mixture. Đây là xấp xỉ để giảm tham số; không khẳng định các MFCC độc lập trong dữ liệu gốc.

**Log-likelihood cao có phải xác suất hậu nghiệm của từ không?**  
Không. Đây là log P(O|λ) cho từng mô hình, không phải xác suất đã chuẩn hóa trên 52 nhãn. Chọn lớn nhất để nhận dạng; không diễn giải như phần trăm tự tin.

**Nếu test thật khác CV thì sao?**  
Đó là lý do phải giữ test độc lập và chỉ dùng một lần sau khi chọn tham số. Báo riêng kết quả CV và kết quả test, kèm số file đúng/tổng.

## Tài liệu đối chiếu

- Hòa et al., “Xây Dựng Mô-đun Điều Khiển Bằng Giọng Nói Trong Ứng Dụng Đọc Báo Điện Tử Cho Người Khiếm Thị”, CITA, 2017, bản PDF trong `BT4/`.
- `Tai lieu tham khao/Chapter6_SPEECH SIGNAL PROCESSING_NKDuy.pdf`.
- Mã tham khảo: [tunghia1890/101_HMMSpeechRecognition](https://github.com/tunghia1890/101_HMMSpeechRecognition).
