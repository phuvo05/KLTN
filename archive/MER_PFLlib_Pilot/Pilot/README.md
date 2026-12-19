# Ai nên gửi cập nhật audio khi video bị mất?

Thí nghiệm thăm dò trên dữ liệu thật, mô phỏng học liên kết đồng bộ trên một máy CPU. Đọc REPORT.md trước. Xem biểu đồ tại results/pilot.png, bảng kết quả tại results/summary.csv và results/contrasts.csv. Không cần tải lại media để chạy từ các đặc trưng trong gói.

## Chạy lại
Chạy trong thư mục Pilot, dùng Python 3.12, môi trường ảo sạch. Đã thử trên Linux, PyTorch 2.6.0+cpu. Trên Windows thay lệnh kích hoạt bằng .venv\\Scripts\\activate.bat trong CMD.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements.txt
    python run.py crema
    python run.py har
    python analyze.py
    python check.py

Hai lệnh cuối có thể chạy riêng trên các CSV có sẵn khi đã cài requirements.txt. Chạy lại sẽ ghi đè tệp kết quả tương ứng, nên giải nén thêm một bản để đối chiếu. run.py nhận --rounds và --seeds. check.py kiểm tra số dòng theo cấu hình mặc định 20 vòng và 5 seed. Khi thay cấu hình, sửa các kiểm tra số dòng. Không tải dữ liệu hoặc gửi thông tin khi chạy run.py.

## Tổ chức

- vendor/ chứa năm tệp Python nguyên bản cần cho clientAVG và Server, bản quyền và nguồn trong ORIGIN.txt và LICENSE. Tham chiếu https://github.com/TsingZ0/PFLlib/tree/0169ba7e412c9856a08bb3faefab1e35f538a3c1/system/flcore . Không gọi main.py của repo.
- run.py dùng lớp User kế thừa clientAVG, thay bộ nạp dữ liệu và giữ batch cuối. Client dùng chính train của PFLlib. Server gọi select_clients, send_models, receive_models, aggregate_parameters. Vòng lặp riêng để giữ checkpoint ngay trước vòng cuối và từng bản cập nhật thật gửi thành công. Thay riêng đầu thứ nhất, giữ nguyên đầu thứ hai.
- analyze.py tạo bảng tổng hợp, so sánh chọn kênh và hình. check.py kiểm tra phân tách ID, tính duy nhất, số lượng lượt, lựa chọn bằng support và chênh lệch ghép cặp. Đây là kiểm tra tính nhất quán kết quả, không thay cho đánh giá độc lập.
- results/{crema,har}/rounds.csv ghi ID được chọn, ID upload và dung lượng lý thuyết của tensor FP32. Theo PFLlib, gửi xuống tất cả client nguồn. Không tính giao thức, tải bổ sung các đầu ứng viên về người nhận hay chi phí bảo mật.
- donors.csv ghi loss trên support (cal) và query cho từng donor, 0 là giữ nguyên checkpoint. utility = Brier gốc trừ Brier khi thay đầu thứ nhất. scores.csv ghi từng người × seed × trạng thái. combined.csv thêm phép chọn kênh. Tên cột ở REPORT.md.
- Ở CREMA-D, mỗi người chỉ là người nhận trong một fold. Họ có thể là nguồn khi chạy lại từ đầu ở fold khác. Không dùng nhãn query để quyết định chính sách. Các đặc trưng được chuẩn hóa theo nhóm nguồn trong từng fold. Đây là chuẩn hóa tập trung trong giả lập. Hệ thống thật cần thống kê tổng hợp hoặc một chuẩn cố định đã được kiểm định.

## Tùy chọn dựng lại đặc trưng

Cần curl, FFmpeg và kết nối Internet. Gói đã có sẵn các NPZ. Không có video hay âm thanh thô. Giữ thư mục raw sạch, chỉ chứa 390 tệp đúng manifest. Bước fetch kiểm tra SHA-256 tệp tải về.

    python fetch.py
    python prepare.py crema
    curl -fL https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip -o har.zip
    python prepare.py har har.zip

SHA-256 của har.zip đã dùng là c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031. Dọn cache/ khi thay extract. prepare.py có thể ghi NPZ chưa nén, đặc trưng không thay đổi nếu môi trường giải mã giữ nguyên. Nguồn và điều kiện sử dụng ở DATA.md.
