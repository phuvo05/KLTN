# 8 hướng thí nghiệm

## Khung toán chung

Ký hiệu S là tập kênh hiện có, g và l là trung bình xác suất của các đầu global và local trên S. y là nhãn one-hot, d = l − g. Với p = g + t d và t thuộc [0,1], mức giảm Brier trên calibration bằng 2Bt − At², trong đó A = mean(||d||²), B = mean((y−g)·d). Giá trị dương có lợi. Nếu A gần 0, hai dự đoán gần trùng nhau. Mã chặn mẫu số ở 1e−12. Mỗi thí nghiệm bên dưới chạy cùng cả 13 phương pháp để dùng chung phân hoạch và dữ liệu nhiễu. Lệnh so sánh trả về phương pháp trái trừ phải.

## E01 • MaskMix — Cá nhân hóa riêng cho từng tổ hợp kênh

**Giả thuyết.** Một người có thể cần mô hình local cho giọng nói nhưng cần mô hình chung cho hình ảnh. So sánh t_S = clip(B_S/A_S) với SharedMix dùng một t duy nhất, tính từ trung bình A và B trên mọi S.

```bash
python run.py --seeds 10 --mods 3 --cal 8 --out runs/e01
python compare.py runs/e01 MaskMix SharedMix --metric brier
```

Lặp với cal 2, 4, 16 và 32. Vẽ chênh lệch Brier theo số nhãn. Kiểm tra riêng mask 0, 1 và 0+1. Nếu khác biệt chỉ có ở số nhãn lớn, giới hạn kết luận ở chế độ đủ dữ liệu. Nếu dùng 3 kênh, kiểm tra cả 7 mask.

## E02 • JointEB — Ước lượng đồng thời lợi ích của nhiều mask

**Giả thuyết.** Các mask được tạo từ cùng clip có sai số liên quan. Dùng vector lợi ích u = 2B − A. Trên nhóm prior, ước lượng trung bình μ và T bằng covariance giữa người trừ covariance nhiễu trung bình, chiếu lên ma trận bán xác định dương. Trên người mới, R là covariance của các lợi ích từng clip chia số clip.

Ước lượng sau hiệu chỉnh là μ + T(T+R+εI)⁻¹(u−μ). Dùng B mới bằng (u đã hiệu chỉnh + A)/2. EB là đối chứng đường chéo. Phép tính giữ A ở ước lượng mẫu, chưa mô hình hóa bất định của A.

```bash
python run.py --mods 3 --cal 4 --seeds 10 --out runs/e02
python compare.py runs/e02 JointEB EB
```

Lặp với cal 16. Kiểm tra phổ riêng của T khi số người prior nhỏ. Nếu JointEB không cải thiện EB, thử shrinkage covariance hoặc mô hình hạng thấp trên tập phát triển trước khi tăng độ phức tạp.

## E03 • WorstMask — Bảo vệ trường hợp bất lợi nhất

**Giả thuyết.** Tối đa hóa mức giảm Brier nhỏ nhất qua mọi S giúp giảm số trường hợp cá nhân hóa gây hại. Duyệt t từ 0 đến 1, bước 0,01. Vì có t = 0, nghiệm có lợi ích tối thiểu không âm trên calibration. Điều đó chưa cho bảo đảm trên query.

```bash
python run.py --seeds 10 --scenario noise --out runs/e03
python compare.py runs/e03 WorstMask MaskMix --metric harm
python compare.py runs/e03 WorstMask MaskMix --metric brier
```

Đếm tỷ lệ alpha = 0 trong detail.csv. Nếu phần lớn client quay về global, so với hệ số cố định cùng mức cá nhân hóa trung bình do tập validation xác định. Báo cả phân vị 90% của delta. Tránh kết luận từ harm riêng lẻ vì FedAvg luôn có harm bằng 0.

## E04 • SafeBayes — Giảm mức cá nhân hóa khi bất định cao

**Giả thuyết.** Trừ một khoản theo độ lệch chuẩn hậu nghiệm có thể giảm harm của JointEB. Cho C = T − T(T+R+εI)⁻¹T. Thay lợi ích đã hiệu chỉnh bằng giá trị đó trừ λ√C_ss cho từng mask. Đây là quy tắc phạt thực nghiệm. Chưa có bảo đảm độ bao phủ hay kiểm soát rủi ro hữu hạn mẫu.

```bash
python run.py --risk 1 --seeds 10 --out runs/e04
python compare.py runs/e04 SafeBayes JointEB --metric harm
python compare.py runs/e04 SafeBayes WorstMask --metric brier
```

Quét λ trong 0, 0.5, 1, 2 trên validation. λ = 0 phải trùng JointEB. Chỉ theo tiếp nếu có điểm đánh đổi tốt hơn cả MaskMix và WorstMask. Phiên bản này chưa kết hợp ràng buộc minimax của E03.

## E05 • MetaGate — Học hệ số cho người chưa từng tham gia

**Giả thuyết.** Có thể dự đoán t từ số kênh, Brier, độ tự tin, A, B và độ phân tán lợi ích trên calibration. Với mỗi người prior, lấy t tối ưu từ split 2 của chính người đó làm nhãn hồi quy. Chuẩn hóa biến và fit ridge, hệ số phạt 5. Chặn đầu ra về [0,1]. Người test không góp mẫu vào ridge.

```bash
python run.py --k 4 --cal 4 --seeds 10 --out runs/e05
python compare.py runs/e05 MetaGate MaskMix --metric accuracy
python compare.py runs/e05 MetaGate FullFT --metric brier
```

Đây là cổng tuyến tính few-shot. Cần so với một hệ số cố định học trên cùng nhóm prior trước khi thử hypernetwork. Nếu kết quả phụ thuộc vài người prior, tăng số nhóm và lặp phân hoạch. MetaGate có thêm nhãn nguồn từ split 2 nên phải cân đối ngân sách khi công bố.

## E06 • Quality — Trọng số độ tin cậy của từng kênh

**Giả thuyết.** Kênh có lỗi thấp trên calibration nên đóng góp nhiều hơn. Tính softmax của −6 nhân Brier từng đầu global, rồi dùng trọng số đó thay trung bình đều trong MaskMix. Các mask chỉ có một kênh phải cho cùng kết quả với MaskMix.

```bash
python run.py --seeds 10 --scenario clean --out runs/e06
python compare.py runs/e06 Quality MaskMix --mask 0+1
```

Lặp với noise. Nếu Quality thắng khi sạch nhưng thua khi nhiễu thì độ tin cậy lịch sử thiếu ổn định. Thử hệ số 0, 2, 6, 12 trong reliability của src/core.py. Giá trị 0 phải khôi phục MaskMix cho nhánh tĩnh.

## E07 • Proto — Prototype cá nhân cho lớp hiếm

**Giả thuyết.** Một vài mẫu có thể điều chỉnh hướng phân loại mà không cần gradient local. Với mỗi lớp và kênh, cộng tổng embedding support của lớp vào 3 lần vector trọng số global đã chuẩn hóa, chuẩn hóa lại, nhân logit cosine với 4 rồi cộng bias global. Trộn đều dự đoán này với global. Lớp vắng ở support giữ hướng global.

```bash
python run.py --k 4 --cal 4 --seeds 10 --out runs/e07
python compare.py runs/e07 Proto FullFT
python compare.py runs/e07 Proto LocalFT --metric macro_f1
```

Thử hệ số prior 1, 3, 10 và nhiệt độ logit 1, 4, 8 trong prototype. Thêm đối chứng global chỉ thay nhiệt độ. Bộ sinh dữ liệu giả tạo điểm quanh tâm lớp, do vậy dễ ưu ái prototype. Cần kiểm chứng trên embedding thật trước khi chọn làm đóng góp chính.

## E08 • Drift — Thích nghi khi chất lượng kênh đổi giữa phiên

**Giả thuyết.** Điểm tin cậy tĩnh giảm hiệu quả sau khi nhiễu xuất hiện. Khởi tạo trạng thái bằng trung bình xác suất cực đại trên calibration. Mỗi bước cộng 10 lần chênh lệch trạng thái so với lúc đầu vào log trọng số của Quality. Sau khi tính trọng số, cập nhật trạng thái bằng 0,7 lần trạng thái cũ cộng 0,3 lần độ tự tin hiện tại. Không dùng nhãn query.

```bash
python run.py --scenario drift --noise 3 --seeds 10 --out runs/e08
python compare.py runs/e08 Drift Quality --metric late_brier --mask 0+1
```

Đo nửa sau, đồng thời chạy clean để phát hiện báo động giả. Lặp noise 1, 3, 5. Khi mô hình tự tin nhưng sai, độ tự tin có thể làm tăng trọng số nhầm kênh. Thứ tự CREMA-D từ bộ chuyển đổi là ngẫu nhiên, nên bài này chỉ đo dịch chuyển giả lập. Muốn nghiên cứu continual learning cần thứ tự thời gian thật và cơ chế cập nhật mô hình.
