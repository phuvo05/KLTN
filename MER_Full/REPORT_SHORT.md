# Báo cáo rút gọn: chọn kênh và chọn bên gửi trong pFL đa phương thức

Bản rút gọn của [`REPORT_ALL.md`](REPORT_ALL.md) (pilot, E04–E17). Đây là các thí nghiệm thăm dò, không đặt mục tiêu SOTA.

Quy ước số liệu:
- Thước đo là Brier (càng thấp càng tốt). Δ âm nghĩa là phương pháp đứng trước tốt hơn.
- Khoảng tin cậy là bootstrap theo client.
- p là kiểm định hoán vị dấu. Đến E12c, p chưa được hiệu chỉnh cho nhiều phép so sánh. Từ E12d trở đi, p được hiệu chỉnh bằng Holm và gom cụm theo nhân vật ở MELD; vì MELD chỉ có 6 cụm nên ở đó chỉ đọc độ lớn hiệu ứng. Từ E14, khi có ≤ 12 cụm thì dùng sign-flip chính xác (p nhỏ nhất ở MELD là 2/64 = 0,03125); tính lại E12d–E13 bằng p chính xác không đổi kết luận nào.

## 1. Tóm tắt

- **Cá nhân hóa là nguồn lợi ích lớn và bền nhất.** Điều này đúng ở mọi bộ dữ liệu và mọi giao thức đã thử.
- **Thứ hạng phương pháp phụ thuộc lượng dữ liệu riêng của mỗi client:**
  - Trên CREMA-D, mỗi người có khoảng 58 clip train; Local và FedMSplit tốt nhất.
  - Trên MELD, mỗi client có khoảng 30–150 câu cho 7 lớp; Local quá khớp, còn Yin et al. và cách chọn donor của chúng tôi tốt nhất.
- **Trộn mô hình federated với Local** theo trọng số α chọn trên validation, rồi co α về mức chung theo kiểu Empirical Bayes, là cách duy nhất đứng gần phương pháp tốt nhất ở cả hai bộ dữ liệu.
- **Đề xuất CEB transfer utility:**
  - Phần đo utility theo từng khối kênh và từng ngữ cảnh kênh có lợi thật, rõ nhất khi mất text trên MELD.
  - Bước co Empirical Bayes trên utility từng cặp donor thì không giúp.
- **Chọn bên gửi theo trạng thái kênh chỉ có lợi ở trạng thái mất kênh,** và lợi ích này nhỏ.
- **Gate nhận/từ chối cập nhật từ donor (E14) không giúp.** Sau khi trộn Local, mọi gate chỉ ngang "nhận luôn" ở CREMA và kém hơn 0,04–0,19 Brier ở MELD. Theo luật đăng ký trước, không gate nào được giữ.
- **Nhiệt độ thích ứng theo entropy mục tiêu (E15) được giữ, nhưng lợi ích nhỏ.** CREMA giảm 0,002–0,008 Brier (chỉ S2 có ý nghĩa sau Holm), MELD giữ T cũ. Lợi ích chỉ có sau khi trộn Local.
- **Khi ít nhãn (E16), liên kết giúp nhiều hơn ở CREMA, không ở MELD.** Với 5 nhãn mỗi client, phương pháp đã khoá tốt hơn Local 0,17–0,46 Brier ở CREMA, chủ yếu vì Local khi đó kém hơn cả dự đoán đều. Ở MELD lợi ích gần như không đổi theo budget. Yin tốt hơn phương pháp đã khoá khi ít nhãn.
- **Khi nhãn lệch giữa các client (E17), chọn bên gửi theo ngữ cảnh kênh kém đi.** Với khoảng 20 nhãn mỗi client, tắt ngữ cảnh đã tốt hơn bật ngữ cảnh ở trạng thái mất kênh, và khoảng cách tăng 0,007–0,019 Brier khi lệch nhiều hơn ở CREMA. Lợi ích liên kết so với Local tăng khi lệch theo Dirichlet ở CREMA (+0,08), nhưng không tăng đều theo số lớp mỗi actor và giảm ở MELD F. Yin vẫn tốt hơn phương pháp đã khoá.

## 2. Thiết lập

| | CREMA-D | MELD |
|---|---|---|
| Dữ liệu | 7.440 clip, 91 diễn viên, 6 lớp | 13.669 câu (Friends), 7 lớp, neutral 47% |
| Kênh | audio (wav2vec2-base, 768 chiều), video (ResNet-18, 512 chiều) | thêm text (RoBERTa-base, 768 chiều) |
| Client | 91 diễn viên | 50 cặp (nhân vật chính, mùa phim) |
| Kịch bản | S1 đủ kênh; S2 = 1/3 đủ kênh, 1/3 chỉ audio, 1/3 chỉ video; S3 = S2 + mỗi client chỉ có 3 lớp | F đủ kênh; I mỗi kênh có với xác suất 0,5 |

Mô hình chung cho mọi thí nghiệm:
- Encoder đóng băng, mỗi kênh một head tuyến tính, logits của các kênh được cộng lại.
- SGD lr 0,035, 2 epoch mỗi vòng, 50 vòng, 5 seed.
- Từ E11 trở đi: mỗi client tách 20% dữ liệu train làm validation, và dừng sớm theo từng client.

## 3. Kết quả chính (E11, E12b; Brier test, trạng thái own)

| | CREMA S1 | CREMA S2 | CREMA S3 | MELD F | MELD I | trung bình | cách xa nhất |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local | 0,313 | 0,405 | 0,284 | 0,755 | 0,779 | 0,507 | 0,202 |
| FedMSplit | **0,278** | **0,378** | **0,276** | 0,723 | 0,769 | 0,485 | 0,170 |
| Yin et al. | 0,431 | 0,543 | 0,534 | 0,576 | 0,671 | 0,551 | 0,258 |
| Ours (top-5 donor + EMA) | 0,377 | 0,494 | 0,461 | 0,584 | 0,660 | 0,515 | 0,185 |
| Utility theo khối kênh (`raw`) | 0,385 | 0,480 | 0,402 | **0,553** | **0,654** | 0,495 | 0,126 |
| CEB (đề xuất gốc) | 0,386 | 0,480 | 0,401 | **0,553** | 0,682 | 0,500 | 0,125 |
| Ours + Local (α co) | 0,317 | 0,388 | 0,279 | 0,592 | 0,666 | 0,448 | 0,039 |
| Yin + Local (α co) | 0,315 | 0,390 | 0,282 | 0,578 | 0,661 | **0,445** | **0,037** |
| `raw` + Local (α co) | 0,332 | 0,399 | 0,278 | 0,564 | 0,658 | 0,446 | 0,054 |

"Cách xa nhất" là khoảng cách lớn nhất tới phương pháp tốt nhất của từng kịch bản.

Khi mất text trên MELD (F / I): `raw` + Local 0,721 / 0,738; Ours + Local 0,738 / 0,763; Yin + Local 0,767 / 0,767.

**Đọc bảng:**
1. **Không phương pháp đơn lẻ nào tốt ở cả hai bộ dữ liệu.** FedMSplit tốt trên CREMA-D nhưng kém trên MELD (0,72–0,77). Yin tốt trên MELD nhưng kém trên CREMA-D (0,43–0,54).
2. **Trộn với Local theo α co về mức chung giải quyết được vấn đề này.**
   - Cả ba bản có trộn Local đều đạt trung bình 0,445–0,448 và không cách phương pháp tốt nhất quá 0,04–0,05.
   - Co α về mức chung tốt hơn chọn α riêng cho từng client ở cả 16/16 ô.
   - α học được dễ diễn giải: MELD F khoảng 0,2, CREMA S3 0,67–0,78; client chỉ có video trên CREMA-D 0,91.
3. **Utility theo khối kênh** tốt hơn Ours ở 13/16 ô và cho Brier tốt nhất trên MELD F trong mọi E (accuracy khoảng 59,3%, Yin 58,1%). Lợi ích lớn nhất khi mất text: `raw` + Local tốt hơn Yin + Local 0,028–0,046 (p ≤ 0,001).
4. **Co utility từng cặp donor không giúp.**
   - Prior chung làm MELD I kém đi 0,029–0,053.
   - Prior theo donor sửa được một phần nhưng vẫn kém bản không co 0,018–0,035.
5. **Điều kiện theo ngữ cảnh kênh** tốt hơn dùng chung trọng số ở 9/11 ô mất kênh, nhưng chỉ chênh 0,003–0,025.
6. **Trên CREMA-D, chọn một donor (T → 0) là đủ.** Trên MELD thì cần cộng nhiều donor (T 0,01–0,03).

## 4. Từng thí nghiệm, một dòng

| E | Câu hỏi | Kết quả |
|---|---|---|
| Pilot 1–3 | Chọn kênh, đảo hạng donor, context so với pooled (12 người, 3 lớp) | Có tín hiệu, mẫu nhỏ; gate −0,044 nhưng phụ thuộc một người |
| E04 | Full CREMA-D, đặc trưng thủ công | Cá nhân hóa −0,019; chọn kênh ≈ 0 |
| E05 | Encoder pretrained | Cá nhân hóa −0,035 đến −0,045; giảm trọng số video theo người có lợi thật (−0,017 so với chỉnh temperature) |
| E06 | Tái lập FedMSplit, Yin et al. | Local ≈ FedMSplit là tốt nhất; FedMSplit tốt hơn khi mất video (−0,024 đến −0,029); η̂ = 0,01 của paper biến Yin thành FedAvg |
| E07 | Conditional Empirical Bayes (định nghĩa của chúng tôi) | Học đúng mức tin vào thông tin theo trạng thái (B 0,92 / 0,69 / ≈ 0) nhưng không vượt cách tốt nhất |
| E08 | Cộng dồn donor qua 100 vòng | Top-5 + EMA tốt hơn global 0,034–0,061; theo trạng thái có lợi khi đủ kênh hoặc mất kênh, có hại khi nhiễu |
| E09 | Tái tạo kênh so với giảm trọng số | Video nhiễu: không nên tái tạo (+0,023 đến +0,029); mất video: lợi nhỏ (−0,010); R² tái tạo chỉ 0–5% |
| E10 | MELD 3 kênh | Yin ≈ Ours > FedAvg > FedMSplit > Local; text quyết định; Ours thắng khi mất text |
| E11 | Dừng sớm + trộn Local theo α | Gần phương pháp tốt nhất ở cả hai bộ dữ liệu; α co tốt hơn α riêng ở 16/16 ô |
| E12 | CEB transfer utility | Trọng số theo khối kênh tốt hơn Ours; co EB không giúp và hại ở MELD I |
| E12b | Prior theo donor, chọn một donor, co α khi trộn Local | Bỏ co utility; giữ co ở α; CREMA-D chỉ cần một donor |
| E12c | raw so với raw_ns | Theo ngữ cảnh tốt hơn ở 9/11 ô mất kênh |
| E12d | T từ Top1 tới Uniform | CREMA: T ≈ 0 (N_eff ≈ 1,1); MELD: T = 0,03 (N_eff 12–28). Chọn donor tốt hơn Uniform rất nhiều khi chưa trộn Local (−0,11 đến −0,19 ở CREMA), nhưng sau khi trộn Local thì gần như ngang |
| E12e | Thiết kế 2⁴: self / pool / weighting / context | Context bật luôn có lợi khi mất kênh (CREMA −0,008 đến −0,031, p_holm < 0,01); full pool kém hơn block; thêm chính client vào pool = trộn Local ngầm (giúp CREMA, hại MELD). Giữ cấu hình `raw` |
| E12f | Estimator utility | U tính in-sample lệch âm (MELD: 1% dương), nhưng top-5 donor trùng 68–88% với cross-fit nên kết quả cuối ngang nhau (|Δ| ≤ 0,004). Chọn trên validation lại chọn holdout, estimator kém nhất trên test |
| E13 | Protocol v2 + trộn ridge | v2 đổi Brier ≤ 0,004. Ridge không tốt hơn α_s (CREMA +0,002 đến +0,012; MELD −0,002); α riêng theo trạng thái kém hơn có ý nghĩa (+0,015 đến +0,041) |
| E14 | Gate nhận/từ chối cập nhật donor (U train, cross-fit, aggregate, LCB, hiệu chỉnh bias) | Kết quả âm. Utility train ở MELD lệch gần như thuần hằng số (share 0,99), nên thứ hạng donor vẫn đúng. Mọi gate sau trộn Local: CREMA ngang `always` (|Δ| ≤ 0,004, Harm giảm), MELD kém hơn 0,04–0,19 vì gate đóng dần trên chính quỹ đạo của nó. Không gate nào đạt luật đăng ký trước; giữ Raw + sample_shrink |
| E15 | Nhiệt độ thích ứng: T cố định chọn lại, theo độ bất định, theo entropy mục tiêu, theo kênh, theo ngữ cảnh (chọn cross-client 2-fold) | Chỉ family entropy (ent) đạt luật đăng ký trước: CREMA S1/S2/S3 −0,003/−0,008/−0,002 (S2 Holm 0,046), mất video −0,011 đến −0,018; MELD chọn lại T0 (Δ = 0). Trước trộn, ent làm CREMA S2/S3 kém đi +0,024/+0,031. Giữ ent, `always` vẫn là đối chứng |
| E16 | Khan hiếm nhãn: budget 5/10/20/40/full nhãn mỗi client (E16a) và quần thể trộn budget (E16b) | CREMA: gain sel_ent − Local ở 5 nhãn −0,46/−0,31/−0,17 so với +0,02/−0,01/−0,01 ở full (H1 Holm 0,001), nhưng Local ở 5–10 nhãn kém hơn dự đoán đều. MELD: gain phẳng theo budget (F khoảng −0,18; I nhỏ đi khi ít nhãn). ent hơn T0 tới −0,15 khi ít nhãn ở CREMA, nhưng kém +0,046 ở MELD F 5 nhãn. Yin tốt hơn sel_ent khi ít nhãn. E16b: client đủ nhãn ở CREMA S1 bị hại +0,047 |
| E17 | Lệch nhãn có kiểm soát: giữ 6→2 lớp mỗi actor (E17a, CREMA) và Dirichlet δ 10→0,1 (E17b, CREMA và MELD), khoảng 20 nhãn mỗi client ở CREMA, 40 ở MELD | H1 bác theo chiều ngược: ctx_gain (raw_ns − base, dương là ngữ cảnh giúp) đã âm ở mức ít lệch và giảm thêm −0,018/−0,019 ở CREMA S1, −0,015 ở S2 Dirichlet (Holm ≤ 0,023). fed_gain (Local − sel_ent) tăng +0,084/+0,075 theo Dirichlet ở CREMA (Holm 0,0006), không đơn điệu theo K (cao nhất ở K4), giảm −0,027 ở MELD F. Lock E15 thất bại ở MELD F δ ≤ 1 (tới +0,012). Yin tốt hơn sel_ent ở mọi mức |

## 5. Thuật toán đề xuất (sau E12b)

1. Mỗi vòng, client đo utility của khối kênh m từ từng donor j, theo từng ngữ cảnh kênh s, trên dữ liệu của chính mình. Utility là mức giảm Brier khi thay khối m của mình bằng khối m của donor.
2. Không co utility. Trọng số donor = softmax(Û/T), với T chọn trên validation.
3. Mỗi ngữ cảnh kênh có một mô hình cá nhân riêng, cập nhật bằng EMA (β = 0,7).
4. Khi dự đoán: p = α·p_Local + (1 − α)·p_fed. α của từng client chọn trên validation rồi co về α chung: α_s = (n_val·α_c + 20·α_g) / (n_val + 20).

**Điểm mạnh:** ổn định trên cả hai bộ dữ liệu; tốt nhất khi mất text.
**Điểm yếu:** trên CREMA S1/S2, kém Yin + Local và Ours + Local khoảng 0,01–0,03.

E14 thử thêm một gate trước bước 3 (chỉ nhận cập nhật khi utility ước lượng > 0). Gate này không cải thiện Brier ở đâu, nên thuật toán giữ nguyên.

E15 thay T cố định ở bước 2 bằng T sao cho entropy chuẩn hoá của trọng số donor bằng h (h chọn cross-client 2-fold; CREMA chọn h = 0,25–0,5, tức khoảng 2–5 donor hiệu dụng; MELD giữ T0).

## 6. Giới hạn và việc đang làm

**Giới hạn:**
- Head tuyến tính trên encoder đóng băng, chưa fine-tune. Siêu tham số lấy từ pilot.
- Trạng thái kênh được giả định là biết trước. Nhiễu là nhiễu mô phỏng ở mức đặc trưng.
- FedMSplit và Yin et al. được tái lập trên head tuyến tính, không có bandit hay lập lịch truyền không dây.
- Validation mỗi client rất nhỏ (CREMA-D khoảng 12 clip, MELD 6–60 câu), và được dùng chung cho dừng sớm, chọn α và chọn T. Vì vậy số liệu của các biến thể có nhiều siêu tham số có thể hơi lạc quan.
- Trên MELD, client là cặp (nhân vật, mùa phim), nên các client không độc lập theo người nói.

**Các điểm cần kiểm soát cho thí nghiệm xác nhận:**
- Ours được chọn chính client làm donor, còn utility theo khối kênh thì không. E12e cho thấy việc thêm chính client vào pool tương đương trộn Local ngầm.
- ~~Chuẩn hóa đặc trưng được tính trước khi tách validation.~~ Đã sửa trong protocol v2 (E13); Brier đổi không quá 0,004.
- Validation đang được dùng cho cả dừng sớm lẫn chọn phương án. E12f cho thấy điều này thiên vị phương án nhiễu. Cần inner-validation hoặc client dev riêng.
- MELD chỉ có 6 cụm nhân vật nên không đủ lực kiểm định sau hiệu chỉnh; cần thêm bộ dữ liệu hoặc gom client khác.

**Chạy lại E12d–E13:** `bash pipeline_e12d_e13.sh` trong `MER_Full`, rồi xem `results_e12d/full`, `results_e12e/full`, `results_e12f/full` và `results_e13/mix`. Chi tiết ở REPORT_ALL, mục 12d–12g và 14.

**Theo ngữ cảnh hay không (raw so với raw_ns, đã chạy xong):** trong 11 ô mất kênh, chọn donor theo ngữ cảnh tốt hơn ở 9 ô và có ý nghĩa (p < 0,05) ở 7 ô, cả khi đã trộn Local; không ô nào xấu đi có ý nghĩa. Lợi ích lớn nhất ở CREMA S3 (Brier −0,026), MELD mất audio (−0,009 đến −0,010) và chỉ còn text (−0,008). Mất video trên MELD gần như không đổi. Như vậy phần theo ngữ cảnh có giá trị riêng, độc lập với bước co. Chi tiết: REPORT_ALL mục 12c.
