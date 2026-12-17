# E04 và E05: full CREMA-D, 91 người, 6 lớp

Thí nghiệm thăm dò. Không có tuyên bố SOTA. Mọi khoảng tin cậy là bootstrap 95% theo người nhận (10.000 lượt), p là kiểm định hoán vị dấu hai phía trên chênh lệch theo người sau khi trung bình 5 seed. Có 78 phép so sánh mỗi chế độ và không hiệu chỉnh nhiều so sánh, nên p quanh 0,01–0,05 chỉ là gợi ý.

## Kết luận

1. **Lợi ích lớn và ổn định đến từ cá nhân hóa, không đến từ việc biết trạng thái kênh.** Chọn một bản cập nhật local của người nguồn bằng support của người nhận giảm Brier so với checkpoint chung khoảng 0,018–0,019 (E04) và 0,035–0,045 (E05). Kết quả này có ở cả ba trạng thái, mọi p ≤ 0,0001, 64–76/91 người tốt hơn. Accuracy tăng khoảng 1,8 điểm (E04) và 2,6–3,1 điểm (E05). Chọn cố định (pooled) đạt gần như cùng mức.
2. **Chọn bên gửi theo trạng thái (context so với pooled) gần như không thêm gì.** Ở mọi trạng thái, |Δ| ≤ 0,0066 và kết quả không nhất quán giữa E04/E05, giữa 24 và 12 nhãn, giữa partial và full. Kết luận "lợi ích nhỏ khi mất video" của pilot **không tái lập** với support 24 nhãn: E04 −0,0009 (p 0,11), E05 −0,0033 (p 0,14). Chỉ bản 12 nhãn còn âm. Đây không phải bằng chứng đủ để đầu tư vào đồ thị động theo trạng thái.
3. **Đảo hạng bên gửi chủ yếu là nhiễu lấy mẫu.** Với khoảng 45 ứng viên, top-1 đã đổi 85–91% khi chỉ chia đôi query ở trạng thái sạch (flip_null). Khi so trên cùng hai nửa, tỷ lệ đổi do trạng thái (flip_cross) chỉ cao hơn nhiễu 0–6 điểm. Chỉ trường hợp mất kênh có khoảng không chứa 0: E04 partial +3,1 điểm, E05 full +5,7 điểm. Tỷ lệ "changed" 30–64% không nên đọc như bằng chứng đảo hạng.
4. **Chọn kênh có ý nghĩa với embedding pretrained, và chỉ một phần là do hiệu chỉnh.** E05 khi video nguyên: gate giảm Brier 0,035 so với base (accuracy +2,1 điểm), temperature scaling giảm 0,023. Hệ số video theo người (soft) tốt hơn temperature 0,017 [0,005; 0,029], p 0,011, và lặp lại ở chế độ full (p 0,007). Gate so với temperature thì chưa rõ (p 0,06). Với đặc trưng thủ công (E04), mọi cách chọn kênh và temperature đều ≈ 0. Khi mất video ở E05, temperature còn giúp thêm 0,010, nghĩa là mô hình chỉ có audio bị quá tự tin.

## Thiết lập

- Dữ liệu: 7.440/7.442 clip VideoFlash, đã kiểm SHA-256 từng tệp. Loại 2 clip hỏng: `1076_MTI_NEU_XX` gần như rỗng, `1076_MTI_SAD_XX` có audio im lặng. 6 lớp ANG, DIS, FEA, HAP, NEU, SAD, đủ 4 mức cường độ.
- 5 fold theo một hoán vị cố định (seed 2026). Mỗi fold có khoảng 18 người nhận và khoảng 73 người nguồn. Partial: chọn 54, nhận 45 bản cập nhật mỗi vòng.
- Support: 24 nhãn mỗi người nhận (câu DFA, IOM, ITH, IWW, 4 nhãn mỗi lớp). Bản 12 nhãn chỉ dùng DFA, IOM. Query gồm mọi clip còn lại của người đó, khoảng 57 clip.
- Huấn luyện giữ nguyên pilot: PFLlib clientAVG và Server, đầu tuyến tính cho mỗi kênh, modality dropout 15/15/70, SGD lr 0,035, 2 epoch, 20 vòng, 5 seed, partial và full.
- E04: đặc trưng thủ công của pilot (48 + 48).
- E05: wav2vec2-base, lấy trung bình 12 tầng (chọn trước khi xem kết quả), 768 chiều. ResNet-18 ImageNet, trung bình khung hình 5 fps, 512 chiều. Encoder đóng băng.
- Hai kiểm soát mới thêm sau review của pilot:
  - Temperature scaling theo người chọn trên support (T trong [0,5; 4]).
  - flip_null / flip_cross trên cùng hai nửa query.

## Số liệu chính (partial, Brier ↓, trung bình theo người)

| | E04 both | E04 missing | E04 noise | E05 both | E05 missing | E05 noise |
|---|---:|---:|---:|---:|---:|---:|
| base (checkpoint chung) | 0,6946 | 0,7175 | 0,7054 | 0,4754 | 0,4995 | 0,4692 |
| fedavg (sau vòng 20) | 0,6933 | 0,7168 | 0,7045 | 0,4733 | 0,4977 | 0,4674 |
| temperature | 0,6968 | 0,7178 | 0,7081 | 0,4529 | 0,4898 | 0,4588 |
| gate kênh | 0,6939 | 0,7175 | 0,7070 | 0,4405 | 0,4995 | 0,4630 |
| soft kênh | 0,6939 | 0,7175 | 0,7067 | 0,4362 | 0,4995 | 0,4608 |
| pooled (chọn cố định) | 0,6757 | 0,6999 | 0,6873 | 0,4358 | 0,4679 | 0,4310 |
| context (theo trạng thái) | 0,6757 | 0,6991 | 0,6875 | 0,4303 | 0,4646 | 0,4317 |
| accuracy base | 42,2% | 37,4% | 40,2% | 67,0% | 64,1% | 66,7% |
| accuracy context | 44,0% | 39,2% | 42,0% | 70,1% | 66,7% | 69,5% |
| flip_null / flip_cross | 91 / 91% | 91 / 95% | 91 / 91% | 85 / 85% | 85 / 86% | 85 / 85% |

Mức ngẫu nhiên của 6 lớp là 16,7% accuracy. Chi tiết trong `results/summary.csv` và `results/contrasts.csv` (cột `delta`, `lo`, `hi`, `p_perm`, `lower`/`tie`/`higher`).

## Giới hạn

- Head tuyến tính trên encoder đóng băng, chưa fine-tune. Embedding video lấy từ toàn khung hình đã cắt giữa, chưa có phát hiện mặt. Siêu tham số giữ nguyên pilot, chưa tối ưu cho 768/512 chiều.
- Biết trạng thái là giả định thuận lợi. Nhiễu là nhiễu mô phỏng ở đặc trưng.
- Partial và full dùng cùng người và cùng seed, nên không phải hai lần lặp độc lập.
- Mô phỏng đồng bộ trên một tiến trình, không có mạng, bảo mật hay DP.

## Gợi ý cho E06–E10

- Baseline mạnh nhất cần đánh bại là **pooled personalization** (chọn donor theo support, không cần trạng thái) cộng **soft hệ số kênh**. Mọi phương pháp mới (E07 Conditional Empirical Bayes, E08) nên báo cáo Δ so với baseline này, không so với FedAvg.
- E09 (reconstruction so với selective fusion) nên dùng E05 làm nền, vì E04 quá yếu để thấy khác biệt giữa các cách xử lý kênh.

## Chạy lại

Trong WSL Ubuntu, venv `~/kltn-venv` (Python 3.12, PyTorch 2.6.0+cu124):

    python fetch_full.py ../data/crema_full_manifest.txt ../data/crema_raw
    bash pipeline.sh          # prepare hand, emb -> run_full hand, emb -> analyze_full

Trên GTX 1650 Super tổng thời gian khoảng 20 phút. `diagnose.py` liệt kê clip hỏng.
