# Chuẩn bị dữ liệu và đánh giá

## 1. CREMA-D từ tệp gốc

Tải dữ liệu theo điều khoản của [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D). Đảm bảo các tệp là media thật, tránh dùng tệp trỏ Git LFS. Cài FFmpeg và thêm vào PATH nếu dùng bước extract. Từ thư mục gốc của gói, thay đường dẫn trong dấu ngoặc kép.

```bash
ffmpeg -version
python extract.py "CREMA-D/AudioWAV" "CREMA-D/VideoFlash" features.npz
python crema.py features.npz data42.npz 42
python run.py --data data42.npz --k 8 --cal 8 --out runs/crema42
python compare.py runs/crema42 WorstMask MaskMix --metric harm
```

extract.py ghép tên gốc của WAV với FLV/AVI/MP4. Audio mono 16 kHz dùng cửa sổ 400 điểm, bước 160, FFT 512, log năng lượng 32 dải, trung bình và độ lệch chuẩn. Video dùng 6 khung hình/giây, ảnh xám 16×16, độ lệch chuẩn và sai khác tuyệt đối liên khung theo pixel. Đây là baseline CPU để thử luồng dữ liệu, không định vị khuôn mặt và có thể bị ảnh hưởng bởi nền. Thử nghiệm FFmpeg kèm theo chỉ dùng clip tổng hợp. Chưa chạy toàn bộ CREMA-D.

Nếu đã có embedding, bỏ qua extract. Ví dụ bên dưới giả sử names, A và V đã nằm trong bộ nhớ, cùng thứ tự clip và A, V là hai ma trận N × D.

```python
import numpy as np
np.savez_compressed("features.npz", names=np.asarray(names,dtype=str),audio=A,video=V)
```

Tên mẫu dạng 1001_DFA_ANG_XX.wav. crema.py dùng nhãn cảm xúc diễn xuất ANG, DIS, FEA, HAP, NEU, SAD, không suy diễn trạng thái nội tâm. Mỗi diễn viên là một client. Bộ chuyển đổi yêu cầu đủ 12 mã câu, chia chung 6/3/3 câu cho support, calibration, query. Dành khoảng 25% diễn viên cho test. Tạo lại data với seed mới ở bước crema.py để đổi diễn viên test và tập câu. Nếu giữ data42.npz cố định, --seeds chỉ đổi vai trò train/prior trong nhóm nguồn và mẫu nhiễu. Không tính đó là nhiều quần thể test độc lập.

## 2. Dataset khác và ba kênh

Tạo file NPZ bằng NumPy như sau, thay các biến bằng mảng thật. Các embedding phải được căn theo cùng clip. Không đưa ID người hoặc nhãn vào embedding.

```python
np.savez_compressed("three.npz",x0=audio,x1=video,x2=text,
    y=np.asarray(labels,dtype=np.int64),client=np.asarray(speakers,dtype=str),
    split=np.asarray(split),heldout=np.asarray(heldout))
```

- x0 đến x3 là 2–4 ma trận hữu hạn N × D_m, mỗi hàng chuẩn hóa L2 trong chương trình. Không có padding kênh thiếu bằng NaN.
- y là nhãn nguyên liên tiếp bắt đầu từ 0. Mọi lớp phải có mặt ở tập huấn luyện FedAvg.
- client, split và heldout là vector N. split bằng 0 cho support, 1 cho calibration, 2 cho query. heldout là 0 cho nguồn, 1 cho test, cố định theo người. Khi thiếu heldout, mã tự chia theo seed.
- Cần ít nhất ba người nguồn và một người test. Mỗi người prior/test cần tối thiểu 1 support, 2 calibration, 1 query. Các mức này chỉ để chạy mã. Với dữ liệu ít người, covariance có thể suy biến. Phải chia đúng theo hội thoại hoặc phiên, kiểm tra trùng clip và xử lý người xuất hiện trong nhiều phiên trước khi đóng gói.
- Với dữ liệu ba kênh chạy python run.py --data three.npz --out runs/three. Tham số --mods chỉ dành cho mô phỏng.

## 3. Ngân sách và phân hoạch

Bộ sinh tạo 32 người, 4 lớp, 112 mẫu/người, mỗi kênh 12 chiều. Dữ liệu = tâm lớp + lệch cá nhân + nhiễu Gaussian theo người và kênh. 18 người train FedAvg, 6 người prior, 8 người test. Mỗi người chia 48/32/32. FedAvg dùng tất cả support nhóm train, cập nhật hai bước full-batch/vòng, lấy trung bình theo số mẫu. Nhóm prior và test không tham gia bước này.

Các client mới cập nhật từ global với phạt proximal. --k 8 và --cal 8 lấy tối đa 8 mẫu đầu từng tập theo thứ tự file, tổng tối đa 16 nhãn, không phải 8 mẫu/lớp. --k 0 hoặc --cal 0 lấy tất cả tập tương ứng. Chú ý các client có ít nhãn hơn mức yêu cầu. Xem số thực tế trong detail.csv. LocalFT chỉ dùng support. FullFT dùng cả support và calibration. Proto chỉ cần support. Nhánh EB và MetaGate còn nhận thống kê từ nhóm prior. Query của client test chỉ dùng tính điểm, còn split 2 nhóm prior làm nhãn huấn luyện MetaGate.

## 4. Quy trình trước công bố

1. Tạo tập phát triển riêng theo người, không đưa người test cuối vào tập này. Dùng tập phát triển như một file độc lập để chọn siêu tham số. Mã không tự tạo vòng validation lồng nhau.
2. Khóa cấu hình, chỉ số chính và mức đánh đổi Brier chấp nhận được trước khi đọc test. Chạy cùng phân hoạch cho mọi phương pháp. Thêm baseline được phép huấn luyện trên toàn bộ nhóm nguồn với ngân sách nhãn tương đương.
3. Thử tổng ngân sách nhãn 8, 16, 32, ví dụ chia đôi support/calibration. Báo thêm tỷ lệ lớp vắng, Brier và macro-F1 theo người, phân vị xấu nhất và theo từng mask. Cân nhắc tần suất mask thực tế thay vì coi mọi mask đồng xác suất.
4. Noise và drift trong gói thêm nhiễu Gaussian vào embedding kênh 0 rồi chuẩn hóa lại. Đây chưa phải nhiễu âm thanh vật lý. Thử thêm nhiễu trước encoder, mất kênh có hệ thống và dữ liệu thực từ tập thứ hai.
5. Khi một người xuất hiện ở nhiều lần chia, gộp kết quả theo ID người trước khi bootstrap hoặc dùng mô hình phân cấp. Khoảng theo seed mặc định chỉ đo biến thiên phép chạy. Dùng điều chỉnh Holm nếu thực hiện nhiều kiểm định xác nhận. Giữ lại cả kết quả âm.
6. Simulator truy cập được dữ liệu của tất cả client. Chưa có secure aggregation hoặc DP. roles.csv và detail.csv chứa ID nên cần ẩn danh trước khi chia sẻ.
