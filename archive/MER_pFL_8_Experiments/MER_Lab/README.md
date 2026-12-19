# MER Lab | 8 thí nghiệm cá nhân hóa khi thiếu kênh

Bộ mã nghiên cứu cho nhận diện cảm xúc đa phương thức (MER) trong học liên kết cá nhân hóa (pFL). Mục tiêu là đo xem mô hình cá nhân có giúp một người mới khi chỉ có ít nhãn và một số kênh biến mất hay suy giảm chất lượng. Chạy CPU trên Windows, Linux hoặc Colab. Python 3.10 trở lên. NumPy là thư viện bắt buộc duy nhất.

## Chạy từ thư mục chứa README.md

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --seeds 3 --out runs/first
python compare.py runs/first WorstMask MaskMix --metric harm
```

Chạy một lần sẽ cho kết quả của **8 phương pháp và 5 đối chứng**. Để tái tạo toàn bộ kết quả mô phỏng kèm theo, chạy `python suite.py`. Lệnh này ghi lại các tệp trong results. Chọn --out khác cho mỗi cấu hình tự chạy. Trên Windows có thể dùng py thay cho python. Kiểm thử video sẽ tự bỏ qua nếu thiếu FFmpeg.

## Đọc theo thứ tự

1. [Kết quả mô phỏng và hướng ưu tiên](docs/01_Pilot.md) để chọn câu hỏi.
2. [Tám thí nghiệm](docs/02_Experiments.md) có công thức, đối chứng, lệnh và tiêu chí dừng.
3. [Dữ liệu thật và thiết kế đánh giá](docs/03_Protocol.md) trước khi chuyển sang CREMA-D.
4. [Mã nguồn và tài liệu tham khảo](docs/04_Code.md) để sửa hoặc bổ sung thuật toán.

## Phạm vi

Mã mô phỏng FedAvg trên một tiến trình và thích nghi sau huấn luyện với client mới. Mỗi kênh có đầu phân loại softmax tuyến tính. Tất cả mẫu huấn luyện có đủ kênh. Việc thiếu kênh được mô phỏng khi hiệu chỉnh và suy luận. Chưa có bảo mật truyền thông, differential privacy, hoặc thử nghiệm trên người thật. Không kèm dữ liệu CREMA-D, trọng số pretrained hay kết quả từ bài báo. Tên các phương pháp là nhãn thí nghiệm nội bộ. Chưa xác lập tính mới.

Thư mục results chứa 35 lượt chạy cấu hình–seed, không phải 35 bộ dữ liệu độc lập. Kết quả khác bộ MER_pFL trước đây vì mặc định chỉ lấy 8 nhãn support và 8 nhãn calibration, đồng thời thay đổi cách xáo trộn nhóm prior. Để dùng toàn bộ hai tập, đặt --k 0 --cal 0.
