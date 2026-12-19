# Bản đồ mã nguồn

| Tệp | Nơi sửa |
|---|---|
| src/core.py | synthetic tạo dữ liệu, fit và fedavg cập nhật trọng số, prior và policies cho E01–04, context và meta_fit cho E05, reliability cho E06/E08, prototype cho E07 |
| src/experiment.py | prepare tách vai trò, evaluate sinh mask, tạo nhiễu, trộn dự đoán, tính điểm |
| run.py | options quy định tham số mặc định, summarize bootstrap, main ghi CSV và cấu hình |
| suite.py | Chạy bốn kịch bản tái lập |
| compare.py | So sánh ghép cặp hai phương pháp trong một lần chạy |
| extract.py và crema.py | Đọc media, ghép clip, chia người và câu |
| tests/test_lab.py | Kiểm tra vai trò, alpha, ảnh hưởng nhiễu, thứ tự thời gian, định dạng CREMA-D và FFmpeg |

## Tham số

Chạy python run.py --help để xem danh sách. --seed là seed đầu, --seeds là số lượt liên tiếp. --rounds 25, --lr 0.8, --steps 8 và --prox 0.05 là cấu hình thử. --risk là độ phạt của SafeBayes. --noise là cường độ nhiễu sau khi chia cho căn bậc hai số chiều. --scenario nhận clean, noise hoặc drift. --data trỏ tới NPZ. --out xác định thư mục kết quả.

## Các cột

- config.json lưu tham số, phiên bản Python/NumPy và SHA-256 của NPZ khi dùng dữ liệu ngoài. roles.csv lưu vai trò của mỗi người.
- detail.csv có một dòng cho mỗi seed × client test × mask × phương pháp. 0+1 biểu thị cả hai kênh. alpha bỏ trống nếu phương pháp không có một hệ số nội suy global/local duy nhất.
- brier là trung bình tổng bình phương sai lệch xác suất qua lớp. delta bằng brier trừ Brier FedAvg cùng cặp. harm bằng 1 nếu delta lớn hơn 1e−10. late_brier chỉ đo nửa sau query. accuracy là tỷ lệ đúng. macro_f1 bỏ lớp không xuất hiện cả trong nhãn lẫn dự đoán của từng người–mask.
- summary.csv lấy trung bình đều trên các dòng của từng phương pháp. delta_lo, delta_hi dùng 2.000 lần bootstrap theo seed nếu có nhiều seed, theo người nếu chỉ có một seed. compare.py dùng 5.000 lần để so sánh A−B. Một người test duy nhất không đủ để ước lượng biến thiên giữa người.

## Tài liệu tham khảo và đối chứng nên bổ sung

- [FedMultimodal, KDD 2023](https://github.com/usc-sail/fed-multimodal) cho benchmark và cách xử lý dữ liệu.
- [PFLlib](https://github.com/TsingZ0/PFLlib) cho Ditto, FedRep và các đối chứng cá nhân hóa. Cần xác định cách thích nghi với người mới.
- [PmcmFL](https://github.com/Noirebao/Multimodal_Federated) cho học liên kết khi thiếu kênh. E07 chỉ là đối chứng centroid tự xây dựng.
- [P3MER](https://doi.org/10.1038/s41598-026-69233-8) để đối chiếu cá nhân hóa trong MER.
- [Personalized Federated Learning via Variance-Aware Nonparametric Empirical Bayes](https://arxiv.org/abs/2608.09074) để đối chiếu với ước lượng lợi ích theo mask.

Các liên kết là tài liệu ngoài. Gói không tích hợp hay tái hiện kết quả của các repo này. Việc sàng lọc novelty cần thực hiện riêng trước khi viết bài.
