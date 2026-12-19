# Chọn kênh và chọn bên gửi trong pFL

## Kết luận sử dụng được

Có tín hiệu để nghiên cứu chọn kênh theo người trên CREMA-D. Chọn bên gửi audio tùy tình trạng video cho lợi ích nhỏ về chất lượng xác suất khi mất video. Chưa thấy lợi ích nhất quán về accuracy hay trên HAR. Tất cả so sánh dưới đây là thăm dò, không có tuyên bố SOTA, không tái hiện BMSFed, FedMSplit hay Yin et al.

## Dữ liệu, mô hình và phân hoạch

- CREMA-D. 390 tệp VideoFlash thực từ diễn viên 1001–1012, ba nhãn diễn xuất ANG, HAP, SAD, 11 câu có hậu tố XX. Thiếu WSI của 1008 và MTI của 1009 trong khung lấy mẫu. Chọn theo ID để chạy thử, chưa đại diện toàn bộ 91 người và 6 lớp. Đặc trưng audio 48 chiều từ log phổ và biến thiên theo thời gian. Video 48 chiều đo biến thiên sáng tại lưới giữa khung hình. Không có nhận diện mặt, encoder pretrained hoặc suy luận cảm xúc nội tâm. Ba fold giữ riêng từng nhóm 4 người nhận, 8 người nguồn. Mỗi người nhận dùng 12 clip từ DFA, IOM, ITH, IWW để chọn, 18 hoặc 21 clip câu khác để chấm. Nguồn dùng toàn bộ câu của người nguồn, vì thế đây là thử nghiệm người mới, không phải câu chưa từng có trên toàn hệ thống.
- UCI HAR. Phân hoạch chính thức 21 người train, 9 người test, 6 hoạt động, 7.352 cửa sổ train. Dùng 80 cột tBodyAcc và tGravityAcc, 40 cột tBodyGyro. Mỗi người nhận lấy 2 cửa sổ mỗi lớp làm support, loại cửa sổ liền kề support vì chồng lấn 50%, còn tổng 2.686 cửa sổ query. Giả định support cân bằng lớp có sẵn, không mô phỏng hoàn toàn luồng tới theo thời gian.
- Từng đầu là linear classifier không bias, cộng logits rồi softmax. Chuẩn hóa từ train, chặn ở ±4. SGD lr 0,035, batch 32, 2 epoch local, 20 vòng, seed 0–4. Khởi tạo 0, mỗi lượt train xác suất 15% bỏ kênh đầu, 15% bỏ kênh sau và 70% giữ cả hai. Cả hai kênh có sẵn trong dữ liệu gốc.
- Partial dùng join_ratio 0,75 và client_drop_rate 0,15. PFLlib lấy phần nguyên nên CREMA-D chọn 6/8, nhận 5/6, HAR chọn 15/21, nhận 12/15. Full nhận tất cả. Dropout ở đây mô phỏng mất upload sau train. Tổng 30 lần train CREMA-D và 10 HAR, 800 vòng, 630 dòng người–seed–trạng thái. Không xem 630 dòng là các quan sát độc lập.
- Trạng thái both giữ hai kênh, missing bỏ hoàn toàn logits kênh 2, noise thay đặc trưng chuẩn hóa kênh 2 bằng 0,5x + √0,75 ε với ε Gaussian chuẩn độc lập. Đây là nhiễu mô phỏng ở đặc trưng. Chưa phải mất khung, thay đổi camera hay nhiễu cảm biến vật lý.

## Thử nghiệm 1. Chọn kênh cho người mới

Trước vòng 20, dùng Brier trên 12 nhãn để chọn giữ hai kênh hoặc chỉ kênh đầu (gate). Trên CREMA-D thử thêm soft chọn hệ số nhân logits video trong 0, 0,25, 0,5, 0,75, 1. Quyết định cho từng người và trạng thái, không chọn lại từng clip. Không thử video-only. Base là checkpoint vòng 19, fedavg là sau vòng 20.

| CREMA-D partial, video nguyên | Brier ↓ | Accuracy ↑ |
|---|---:|---:|
| Audio | 0,41902 | 66,08% |
| Audio + video ngang nhau | 0,43229 | 67,74% |
| Hệ số video cố định 0,5 | 0,41021 | 68,08% |
| Chọn bỏ hoặc giữ video | 0,38797 | 70,85% |
| Chọn hệ số video theo người | 0,38375 | 72,20% |

Gate trừ base là −0,04433 Brier, khoảng bootstrap 95% [−0,11410, −0,00443]. Riêng một người (1008) ảnh hưởng mạnh. Loại người này khỏi trung bình chênh lệch còn khoảng −0,0114. Khoảng cho thay đổi accuracy gate so với base chứa 0. Soft so với gate có khoảng Brier [−0,00963, +0,00008], chưa rõ cần 5 mức thay vì 2. Trên HAR hai kênh nguyên, gate làm Brier tăng từ 0,16378 lên 0,17337. Không thể tuyên bố nên luôn loại kênh. Chưa kiểm tra phục dựng so với bỏ kênh.

## Thử nghiệm 2. Đảo hạng bên gửi

Giữ checkpoint vòng 19, thử thay riêng đầu audio hoặc gia tốc bằng từng đầu từ nhóm upload vòng 20. Cùng người nhận và cùng bên gửi, thay đổi kênh thứ hai. changed là top-1 theo Brier query thay đổi so với both. tau là Kendall tau-b trên tất cả donor. Hai chỉ số này loại phương án không nhận. oracle chọn sau khi biết nhãn query, chỉ dùng để chẩn đoán.

| Partial | Đổi top-1 | Tau | Đổi top-1 khi chia đôi query trong cùng trạng thái |
|---|---:|---:|---:|
| MER, nhiễu video | 30,0% | 0,793 | 63,3% |
| MER, mất video | 40,0% | 0,640 | 51,7% |
| HAR, nhiễu con quay | 26,7% | 0,902 | 48,9% |
| HAR, mất con quay | 35,6% | 0,859 | 48,9% |

Chia đôi làm giảm cỡ mẫu. Đây là cảnh báo về độ ổn định, không phải kiểm định null tương đương. half_gain chọn ứng viên theo nửa query thứ nhất rồi so trên nửa còn lại, không dùng để ra quyết định thực tế. Do cùng người lặp qua seed và các cửa sổ HAR có liên hệ thời gian, không diễn giải tỷ lệ đổi hạng như xác suất tổng thể.

## Thử nghiệm 3. Chọn trước trên support

Context chọn ứng viên bằng loss trong đúng trạng thái. Pooled chọn cố định bằng Brier trung bình qua ba phiên bản của cùng 12 clip. Static chỉ chọn theo phiên bản sạch. Cả ba cho phép giữ checkpoint nếu không ứng viên nào tốt hơn. Pooled cần từng quan sát đủ hai kênh để mô phỏng thiếu, nên câu hỏi ở đây là thay đổi sau giai đoạn hiệu chỉnh. Biết trạng thái là giả định thuận lợi, chưa có bộ tự phát hiện nhiễu. Chỉ xét một lần chuyển giao cuối cùng, chưa học đồ thị trong các vòng train.

| Partial | Brier pooled | Brier context | Δ và khoảng bootstrap 95% |
|---|---:|---:|---|
| MER, sạch | 0,40543 | 0,40376 | −0,00167 [−0,00904, +0,00417] |
| MER, nhiễu | 0,39495 | 0,39442 | −0,00054 [−0,00342, +0,00147] |
| MER, thiếu | 0,39520 | 0,38992 | −0,00527 [−0,01056, −0,00071] |
| HAR, sạch | 0,15394 | 0,15190 | −0,00204 [−0,00589, +0,00069] |
| HAR, nhiễu | 0,19165 | 0,19340 | +0,00176 [−0,00133, +0,00490] |
| HAR, thiếu | 0,19766 | 0,19785 | +0,00019 [−0,00150, +0,00231] |

Khi mất video, context và pooled thực sự chọn khác nhau trong 30% lượt MER. Theo Brier trung bình qua seed, 7 người tốt hơn, 4 hòa, 1 kém hơn. Accuracy 67,95% xuống 67,70%. Full cho Δ Brier −0,00537. Chỉ dùng 6 nhãn từ DFA và IOM cho partial, Δ còn −0,00248 [−0,00943, +0,00422]. Đó là phân tích độ nhạy bổ sung. Không khẳng định hiệu quả trong điều kiện rất ít nhãn.

## Giới hạn và quyết định nghiên cứu

Brier là tổng sai số bình phương trên các lớp, trung bình theo mẫu. Mọi dòng được gộp trung bình qua seed theo từng người rồi bootstrap ghép cặp 10.000 lượt trên ID người nhận. Khoảng mô tả có điều kiện trên các lần huấn luyện này. Không hiệu chỉnh nhiều so sánh, các fold dùng lại người nguồn, không phải kiểm định xác nhận. Không so mức Brier tuyệt đối giữa hai bài toán số lớp khác nhau. Cột harm tính trên lượt người–seed có Brier context cao hơn pooled. Cột lower, tie, higher trong contrasts.csv tính theo người sau khi trung bình seed.

Bước hợp lý là tái lập trên đủ 6 lớp và nhóm người khác, so với trọng số video cố định tối ưu trên tập phát triển, lặp checkpoint và dùng encoder mạnh. Chỉ đầu tư đồ thị động nếu lợi ích giữ được khi chưa biết trạng thái, khi giảm số nhãn và khi tính chi phí tải các đầu ứng viên. Đây là mô phỏng đồng bộ một tiến trình, chưa có mạng vật lý, SLA, giả lập latency, secure aggregation hay differential privacy.
