# KLTN: chọn kênh và chọn bên gửi trong pFL đa phương thức (MER)

| Thư mục | Nội dung |
|---|---|
| `MER_PFLlib_Pilot/Pilot` | Pilot (thí nghiệm 1–3): 12 diễn viên CREMA-D, UCI HAR, PFLlib |
| `MER_pFL_8_Experiments/MER_Lab` | Bộ thí nghiệm thăm dò ban đầu |
| `MER_Full` | Full CREMA-D (E04–E09), MELD (E10), early stopping + trộn Local (E11), CEB transfer utility (E12/E12b) |

Báo cáo tổng hợp: [`MER_Full/REPORT_ALL.md`](MER_Full/REPORT_ALL.md). Lệnh chạy lại từng E ở mục "Chạy lại" của báo cáo.

Không có trong repo (xem `.gitignore`): dữ liệu (`data/`, CREMA-D, MELD), paper (`docs/`), đặc trưng `.npz`, dự đoán `.pkl`, log và các bảng chi tiết theo vòng/donor; tất cả tạo lại được bằng các pipeline.
