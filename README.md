# Xử lý tiếng nói – Bài tập lớn cuối kỳ

## 1. Thông tin học phần

- **Học phần:** Xử lý tiếng nói
- **Lớp học phần:**  23Nh14
- **Đề tài:** Nhận dạng tín hiệu nguyên âm và tiếng nói
- **Nội dung thực hiện:** Xử lý đặc trưng tín hiệu bằng FFT, MFCC và nhận dạng tiếng nói bằng mô hình Markov ẩn (HMM).

## 2. Thành viên và phân công

| STT | Họ và tên | GitHub | Phân công chính |
|---:|---|---|---|
| 1 | Phan Công Tuấn Anh | [@OrcaPhan](https://github.com/OrcaPhan) | Bài 1; tham gia Bài 4 |
| 2 | Nguyễn Thị Thùy Linh | [@Linh1505][(https://github.com/Linh1505](https://github.com/)) | Bài 2; tham gia Bài 4 |
| 3 | Nguyễn Chánh Khiêm | [@nck345](https://github.com/nck345) | Bài 3; tham gia Bài 4 |

## 3. Cấu trúc các nhánh

Mỗi bài tập được phát triển trên một nhánh riêng để theo dõi mã nguồn và lịch sử đóng góp.

| Bài tập | Nhánh | Người phụ trách | Nội dung |
|---|---|---|---|
| Bài 1 | [`bt1-fft`](https://github.com/nck345/101_HMMSpeechRecognition/tree/bt1-fft) | Phan Công Tuấn Anh | Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ FFT |
| Bài 2 | [`bt2-mfcc`](https://github.com/nck345/101_HMMSpeechRecognition/tree/bt2-mfcc) | Nguyễn Thị Thùy Linh | Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ MFCC |
| Bài 3 | [`bt3`](https://github.com/nck345/101_HMMSpeechRecognition/tree/bt3) | Nguyễn Chánh Khiêm | Nhận dạng nguyên âm không phụ thuộc người nói dùng đặc trưng phổ MFCC và mô hình Markov ẩn |
| Bài 4 – bản cá nhân | [`bt4_linh`](https://github.com/nck345/101_HMMSpeechRecognition/tree/bt4_linh), [`bt4_khiem`](https://github.com/nck345/101_HMMSpeechRecognition/tree/bt4_khiem), `bt4_tuananh` (dự kiến tạo) | Cả 3 thành viên | Nhận dạng tiếng nói rời rạc không phụ thuộc người nói dùng đặc trưng phổ MFCC và mô hình Markov ẩn |

## 4. Hướng dẫn xem bài làm

- Chọn nhánh tương ứng trong bảng **Cấu trúc các nhánh** để xem mã nguồn của từng bài.
- Mỗi nhánh bài tập nên có README riêng, nêu môi trường, thư viện phụ thuộc, cách chạy chương trình, dữ liệu đầu vào và kết quả đầu ra.
- Lịch sử commit trên từng nhánh được sử dụng để theo dõi quá trình thực hiện và đóng góp của thành viên.

> **Lưu ý:** Nhánh `main` dùng làm trang giới thiệu và điều hướng đến các nhánh bài tập. Mã nguồn, dữ liệu và kết quả thực nghiệm được lưu tại các nhánh tương ứng.
