# KLTN: chọn kênh và chọn bên gửi trong pFL đa phương thức (MER)

## Cấu trúc thư mục

| Thư mục | Nội dung |
|---|---|
| `MER_Full/` | Code chính: Full CREMA-D (E04–E09), MELD (E10), E11–E16 (`experiments/`, `core/`, `tests/`), pipeline Colab G00/G02 (`colab/`), kết quả `results_*` và báo cáo `REPORT_*.md` |
| `docs/` | Kế hoạch và trạng thái: `EXPERIMENT_PLAN.md`, `EXPERIMENT_PLAN_E14.md`, `COLAB_GPU_PLAN.md`, `COLAB_STATUS.md`. Paper tham khảo ở `docs/papers/` (không đưa lên git) |
| `data/` | Dữ liệu cục bộ, không đưa lên git: CREMA-D, MELD, `meld_emb.npz`, `iemocap_hf/`, `g02_handoff/`, bản sao `.npz` để upload Colab (`colab_upload/`) |
| `archive/` | Bản cũ, chỉ để tham khảo: `MER_PFLlib_Pilot/Pilot` (pilot thí nghiệm 1–3: 12 diễn viên CREMA-D, UCI HAR, PFLlib), `MER_pFL_8_Experiments/MER_Lab` (bộ thí nghiệm thăm dò ban đầu), `colab_v1/` (notebook Colab cũ cho các E), `KLTN_raw_ns_patch/` (bản vá raw_ns, không đưa lên git) |

Chạy code từ `MER_Full/`; mặc định `KLTN_DATA=../data`. Báo cáo tổng hợp: [`MER_Full/REPORT_ALL.md`](MER_Full/REPORT_ALL.md). Lệnh chạy lại từng E ở mục "Chạy lại" của báo cáo.

Không có trong repo (xem `.gitignore`): dữ liệu (`data/`, CREMA-D, MELD), paper (`docs/papers/`), đặc trưng `.npz`, dự đoán `.pkl`, log và các bảng chi tiết theo vòng/donor; tất cả tạo lại được bằng các pipeline.
