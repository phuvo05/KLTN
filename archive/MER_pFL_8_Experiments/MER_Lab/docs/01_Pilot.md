# Chọn hướng từ kết quả mô phỏng

**Ưu tiên E03 nếu câu hỏi chính là cá nhân hóa có thể gây hại cho ai.** Chạy E01 làm đối chứng. E04 là nhánh tiếp theo nếu dữ liệu thật cho thấy bất định cao. Nếu muốn tập trung vào chất lượng tín hiệu thay đổi theo thời gian, chọn E06 và E08. Dùng E07 làm đối chứng mạnh vì bộ sinh dữ liệu dựa trên tâm lớp.

## Tóm tắt bốn kịch bản

Brier càng thấp càng tốt. Mỗi dòng lấy trung bình đều các cặp người–mask rồi qua seed. Cột cuối ghi phương pháp có Brier trung bình thấp nhất trong 13 phương pháp, không phải tuyên bố vượt trội thống kê.

| Kịch bản | Seed | FedAvg | FullFT | WorstMask | Tốt nhất theo Brier |
|---|---:|---:|---:|---:|---|
| 2 kênh sạch | 0–9 | 0,35395 | 0,33997 | 0,34508 | Proto 0,31623 |
| 2 kênh, kênh 0 nhiễu suốt query | 0–9 | 0,51585 | 0,51091 | 0,51106 | Drift 0,49510 |
| 2 kênh, kênh 0 nhiễu từ giữa query | 0–9 | 0,43439 | 0,42513 | 0,42848 | Proto 0,40729 |
| 3 kênh sạch | 0–4 | 0,32038 | 0,31457 | 0,32277 | Proto 0,28154 |

## Tám phép so sánh có thể tái tạo

Mỗi hàng là A trừ B. Khoảng 95% từ bootstrap 5.000 lần theo 10 seed ghép cặp. Mặc định 2 kênh sạch, mọi mask. Đơn vị đpt là điểm phần trăm. Những so sánh này mang tính khám phá, chưa hiệu chỉnh kiểm định nhiều giả thuyết.

| Hướng | A − B | Thước đo | Chênh lệch [khoảng 95%] |
|---|---|---|---|
| E01 | MaskMix − SharedMix | Brier | −0,00065 [−0,00131, +0,00007] |
| E02 | JointEB − EB | Brier | +0,00039 [−0,00176, +0,00232] |
| E03 | WorstMask − MaskMix | Harm | −6,67 đpt [−9,17, −4,17] |
| E04 | SafeBayes − JointEB | Harm | −4,17 đpt [−6,25, −2,08] |
| E05 | MetaGate − MaskMix | Accuracy | +0,56 đpt [−0,29, +1,63] |
| E06 | Quality − MaskMix | Brier, 0+1 | −0,01192 [−0,01954, −0,00510] |
| E07 | Proto − FullFT | Brier | −0,02374 [−0,03004, −0,01752] |
| E08 | Drift − Quality | Brier nửa sau, 0+1, kịch bản drift | −0,03195 [−0,04473, −0,01687] |

Trong kịch bản sạch, WorstMask giảm harm từ 17,92% xuống 11,25% so với MaskMix nhưng Brier tăng từ 0,34440 lên 0,34508. Đừng tối ưu riêng harm. Phương án luôn chọn global có harm bằng 0 theo định nghĩa. Với JointEB, khoảng so sánh chứa 0 nên chưa có tín hiệu rõ để đầu tư vào covariance phức tạp hơn.

## Tái tạo một hàng

```bash
python compare.py results/clean WorstMask MaskMix --metric harm
python compare.py results/drift Drift Quality --metric late_brier --mask 0+1
```

Các số liệu trên chỉ mô tả bộ sinh tổng hợp. Seed thay đổi cả quần thể và phép chia. Không sử dụng những con số này như kết quả CREMA-D hoặc bằng chứng đủ để nộp Q1/A*.
