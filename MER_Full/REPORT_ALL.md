# Báo cáo tổng hợp: chọn kênh và chọn bên gửi trong pFL đa phương thức (pilot, E04–E17)

Thí nghiệm thăm dò, không có tuyên bố SOTA. Trừ khi ghi khác: Brier (↓, tổng bình phương sai số trên các lớp, trung bình theo mẫu); khoảng tin cậy là bootstrap 95% theo người nhận/client (10.000 lượt) sau khi trung bình seed; p là kiểm định hoán vị dấu hai phía. Đến E12c có nhiều phép so sánh và không hiệu chỉnh, nên p quanh 0,01–0,05 chỉ là gợi ý. Từ E12d trở đi, p được hiệu chỉnh bằng Holm, gom cụm theo nhân vật ở MELD (mục 13). "lower/higher" là số người có Brier thấp hơn/cao hơn.

## 1. Kết luận chung

1. **Cá nhân hóa là nguồn lợi ích lớn và bền nhất.** Ở mọi bộ dữ liệu, encoder và giao thức, mô hình riêng cho từng người tốt hơn mô hình chung rõ rệt. Cụ thể: chọn donor bằng support (E04/E05), cộng dồn donor qua 100 vòng (E08), huấn luyện local hoặc FedMSplit (E06).
2. **Biết trạng thái kênh để đổi bên gửi chỉ thêm rất ít.** Context so với pooled: pilot −0,005 khi mất video, nhưng không tái lập ở E04/E05 (|Δ| ≤ 0,007, không nhất quán). Ở E08, context có lợi nhỏ khi video nguyên hoặc mất (−0,002 đến −0,008) nhưng lại hại khi video nhiễu (+0,001 đến +0,002). Conditional Empirical Bayes (E07) tự học đúng mức tin vào thông tin theo trạng thái, nhưng không vượt cách tốt nhất trong hai cách.
3. **Đảo hạng bên gửi phần lớn là nhiễu lấy mẫu** (E04/E05: top-1 đổi 85–91% chỉ do chia đôi query).
4. **Chọn kênh / giảm trọng số video theo người có tác dụng thật với embedding pretrained**, và không chỉ là hiệu chỉnh xác suất. Ở E05, soft tốt hơn temperature 0,017 (p 0,011). Với đặc trưng thủ công (E04), mọi cách chọn kênh đều ≈ 0.
5. **Khi video nhiễu, giữ quan sát nhiễu và giảm trọng số tốt hơn tái tạo** (E09: tái tạo kém hơn 0,023–0,029). Khi mất video, tái tạo bằng ridge cộng trọng số mềm có lợi nhỏ (−0,010 so với bỏ kênh đã chỉnh temperature), dù R² tái tạo chỉ 0–5%.
6. **Khi client có dữ liệu riêng để tự huấn luyện (giao thức của FedMSplit và Yin et al.), Local gần như không thể đánh bại khi đủ kênh.** FedMSplit giữ ngang Local và tốt hơn khi mất video. Yin et al. với η̂ của paper trùng FedAvg; với η̂ = 10 thì tốt nhất khi mất video (E06).
7. **Trên MELD (E10, 3 kênh, client có ít dữ liệu), kết quả đảo lại so với CREMA-D.** Local quá khớp và tệ nhất. Yin et al. và chọn donor + EMA (Ours) tốt nhất (weighted-F1 0,59 và 0,56 so với 0,53 của FedAvg). Text gần như quyết định tất cả; Ours thắng rõ khi mất text. Thứ hạng phương pháp phụ thuộc vào lượng dữ liệu riêng của client, nên đề tài cần báo cáo trên ít nhất hai bộ dữ liệu.
8. **Trộn mô hình cá nhân hóa với Local, α chọn trên validation và co về mức chung (E11), cho kết quả gần phương pháp tốt nhất ở cả CREMA-D lẫn MELD.** Không phương pháp gốc nào làm được: FedMSplit chỉ tốt trên CREMA-D, Yin chỉ tốt trên MELD.
9. **Đề xuất CEB transfer utility (E12):**
   - Phần trọng số mềm theo utility của từng khối kênh tốt hơn Ours ở 13/16 ô (bản không co) và cho Brier tốt nhất trên MELD F trong mọi E.
   - Điều kiện theo ngữ cảnh kênh có lợi nhỏ nhưng khá nhất quán khi mất kênh (9/11 ô). Đây là bằng chứng rõ nhất cho selector theo trạng thái.
   - Bước co Empirical Bayes trên utility từng cặp không giúp, và hại rõ ở MELD I. Prior theo donor (E12b) sửa được một phần nhưng vẫn kém bản không co. Trong khi đó, co ở mức α trộn Local (E11) luôn có lợi.
10. **Bản sửa (E12b): trộn Local với α co về mức chung là thành phần quan trọng nhất.** Mọi phương pháp nền khi trộn Local theo α_s đều có trung bình 0,445–0,448 trên 5 kịch bản, tốt hơn mọi phương pháp đơn lẻ (tốt nhất 0,485). Dưới phần trộn này, utility theo khối kênh (`raw`) tốt nhất khi mất text trên MELD, còn Yin/Ours tốt hơn trên CREMA S1/S2. Trên CREMA-D, chọn một donor (T → 0) là đủ.

11. **Kiểm tra lại các thành phần (E12d–E13, mục 12d–12g):**
   - Utility theo ngữ cảnh kênh tiếp tục có lợi có ý nghĩa khi mất kênh ở CREMA S1 và S3, cả sau hiệu chỉnh đa kiểm định. Cấu hình `raw` hiện tại (loại chính client, giữ mọi donor, softmax) là tốt nhất trong thiết kế 2⁴.
   - Mức sắc nét tối ưu khác nhau theo dữ liệu: CREMA-D gần như chỉ cần một donor, MELD cần trung bình mềm trên khoảng 12–28 donor. Lợi thế của chọn donor so với Uniform ở CREMA phần lớn biến mất sau khi trộn Local.
   - Utility tính in-sample lệch âm, nhưng thứ hạng donor vẫn giữ được nên kết quả không đổi. Chỉ cần cross-fit khi dùng ngưỡng tuyệt đối trên U.
   - Trộn Local bằng nghiệm ridge liên tục, hoặc với α riêng theo trạng thái kênh, không tốt hơn α_s theo lưới của E11; bản theo trạng thái còn kém hơn có ý nghĩa.
   - Sửa rò rỉ chuẩn hoá (protocol v2) thay đổi Brier không quá 0,004.

12. **Gate nhận/từ chối cập nhật donor (E14, mục 12h): kết quả âm.** Mọi gate nhị phân (U train, cross-fit, vòng trước, aggregate out-of-fold, LCB, hiệu chỉnh bias bằng donor mốc) đều không vượt "nhận luôn" sau khi trộn Local. Ở CREMA chúng ngang nhau; ở MELD chúng kém hơn 0,04–0,19 Brier, vì gate đóng dần trên chính quỹ đạo của nó. Theo luật đăng ký trước, không gate nào được giữ. Utility train ở MELD lệch gần như thuần hằng số (share ≈ 0,99), nên softmax theo thứ hạng vẫn đúng.

13. **Nhiệt độ thích ứng (E15, mục 12i): giữ ent, lợi ích nhỏ.** Chọn T sao cho entropy trọng số donor bằng h (h chọn cross-client 2-fold) là family duy nhất đạt luật đăng ký trước. Kết quả: CREMA S1/S2/S3 giảm 0,003/0,008/0,002 Brier (chỉ S2 có ý nghĩa sau Holm), MELD giữ T0. Lợi ích chỉ xuất hiện sau khi trộn Local; trước trộn, T cao hơn làm CREMA S2/S3 kém đi. Khi mất video ở CREMA, mức giảm rõ hơn (0,011–0,018, có ý nghĩa).

14. **Khan hiếm nhãn (E16, mục 12j): lợi ích liên kết tăng mạnh khi ít nhãn ở CREMA, không ở MELD.** Với 5 nhãn mỗi client, sel_ent tốt hơn Local 0,17–0,46 Brier ở CREMA (so với −0,01 đến +0,02 ở full; H1 Holm 0,001), nhưng phần lớn vì Local ở 5–10 nhãn kém hơn cả dự đoán đều. Ở MELD lợi ích gần như phẳng theo budget. Lock của E15 còn mạnh hơn khi ít nhãn ở CREMA, nhưng thất bại ở MELD F với 5 nhãn (+0,046). Yin tốt hơn sel_ent khi ít nhãn (CREMA B = 5: 0,58–0,70 so với 0,62–0,77). Trong quần thể trộn budget, client đủ nhãn ở CREMA S1 bị hại +0,047.

15. **Lệch nhãn có kiểm soát (E17, mục 12k): ngữ cảnh kênh kém đi, lợi ích liên kết không theo một quy luật chung.** Với khoảng 20 nhãn mỗi client, utility theo ngữ cảnh kênh đã kém hơn utility của trạng thái own, và kém thêm 0,007–0,019 khi nhãn lệch nhiều hơn ở CREMA (H1 bác theo chiều ngược, Holm ≤ 0,023 ở 3/4 ô). Lợi ích sel_ent so với Local tăng +0,08 khi lệch theo Dirichlet ở CREMA (Holm 0,0006), nhưng không đơn điệu theo số lớp mỗi actor và giảm −0,027 ở MELD F. Lock của E15 thất bại ở MELD F từ δ = 1 (tới +0,012). Yin tốt hơn sel_ent ở mọi mức.

Gợi ý hướng đề tài (cập nhật sau E12b): **trọng số donor theo utility của từng khối kênh, có điều kiện theo ngữ cảnh kênh và không co utility, cộng với trọng số tin-vào-Local co theo Empirical Bayes** (thuật toán ở mục 12b). Phần đóng góp nên nhấn vào:
- trộn Local có co α, vì đây là phần cho tính ổn định trên cả hai bộ dữ liệu;
- utility theo khối kênh và ngữ cảnh, vì đây là phần cho lợi ích khi mất kênh mạnh.

Selector theo trạng thái chỉ có giá trị ở trạng thái mất kênh, và vẫn giả định biết trạng thái.

## 2. Thiết lập chung (CREMA-D)

- **Pilot:** 12 diễn viên (1001–1012), 3 lớp (ANG, HAP, SAD), 390 clip, đặc trưng thủ công 48 + 48 chiều. Có thêm UCI HAR (21 người train, 9 người test).
- **E04–E09:** full CREMA-D, 7.440/7.442 clip (loại 2 clip hỏng), 91 người, 6 lớp.
  - Đặc trưng thủ công (E04) hoặc encoder đóng băng (E05: wav2vec2-base trung bình 12 tầng, 768 chiều; ResNet-18 ImageNet trung bình khung 5 fps, 512 chiều).
  - 5 fold theo người: khoảng 18 người nhận, khoảng 73 người nguồn mỗi fold.
  - Support 24 nhãn (câu DFA, IOM, ITH, IWW); query khoảng 57 clip.
- **Mô hình:** PFLlib clientAVG/Server, head tuyến tính cho mỗi kênh, không bias, cộng logits. Modality dropout 15/15/70. SGD lr 0,035, batch 32, 2 epoch, 20 vòng, 5 seed. Partial: join 0,75, drop 0,15.
- **Trạng thái kênh:** both (đủ), noise (video thay bằng 0,5x + √0,75 ε), missing (bỏ logits video).

## 3. Pilot (thí nghiệm 1–3, 12 người, 3 lớp)

| Thí nghiệm | Kết quả chính |
|---|---|
| 1. Chọn kênh cho người mới | Gate so với base −0,0443 Brier [−0,114; −0,004]. Phụ thuộc mạnh vào một người (1008): bỏ người này chỉ còn −0,011. Soft: 0,3838, accuracy 72,2% so với 67,7%. HAR: gate làm Brier tăng (0,164 → 0,173). |
| 2. Đảo hạng bên gửi | Top-1 đổi 30–40% giữa các trạng thái, nhưng chia đôi query trong cùng trạng thái cũng đổi 49–63%. |
| 3. Context so với pooled | MER mất video −0,00527 [−0,0106; −0,0007]. Các ô khác chứa 0. HAR ≈ 0. |

## 4. E04, E05: full CREMA-D (partial, Brier)

| | E04 both | E04 missing | E04 noise | E05 both | E05 missing | E05 noise |
|---|---:|---:|---:|---:|---:|---:|
| base (checkpoint chung) | 0,6946 | 0,7175 | 0,7054 | 0,4754 | 0,4995 | 0,4692 |
| temperature | 0,6968 | 0,7178 | 0,7081 | 0,4529 | 0,4898 | 0,4588 |
| soft kênh | 0,6939 | 0,7175 | 0,7067 | 0,4362 | 0,4995 | 0,4608 |
| pooled | 0,6757 | 0,6999 | 0,6873 | 0,4358 | 0,4679 | 0,4310 |
| context | 0,6757 | 0,6991 | 0,6875 | 0,4303 | 0,4646 | 0,4317 |
| accuracy base → context | 42,2 → 44,0% | 37,4 → 39,2% | 40,2 → 42,0% | 67,0 → 70,1% | 64,1 → 66,7% | 66,7 → 69,5% |

- **Pooled so với base:** −0,018 đến −0,019 (E04) và −0,035 đến −0,045 (E05), mọi p ≤ 0,0001.
- **Context so với pooled:** không ổn định. Kết quả "mất video" của pilot không tái lập (E05 −0,0033, p 0,14).
- **flip_null 85–91%:** top-1 đổi chủ yếu do nhiễu lấy mẫu.

Chi tiết: `REPORT_E04_E05.md`.

## 5. E06: tái lập FedMSplit và Yin et al. (CREMA-D, đặc trưng E05)

**Giao thức của hai paper:** mọi người là client tự huấn luyện và giữ mô hình riêng. Test trên câu MTI, TAI, TIE, TSI (24 clip) của chính người đó, train trên khoảng 58 clip còn lại. 91 client, tham gia đầy đủ, 50 vòng, 5 seed.

**Kịch bản:**
- S1: mọi client đủ audio + video.
- S2: 1/3 đủ hai kênh, 1/3 chỉ audio, 1/3 chỉ video (như Yin et al. trên CREMA-D).
- S3: S2 cộng thêm mỗi client chỉ có 3 lớp (kiểu non-IID-1).

**Phương pháp:**
- **FedMSplit:** attention cosine (≥ 0) theo khối kênh, q = ‖Ω‖₁/(1 + |B_k ∩ B_l|), prox λ = 0,1. Chọn client ngẫu nhiên thay cho bandit; theo ablation của paper, khác biệt này nhỏ.
- **Yin et al.:** ξ^m_{k,k'} = softmax của Ξ̂ (khởi tạo 1/K), gradient ước lượng từ thay đổi tham số local, η̂ = 0,01. Bỏ phần lập lịch truyền không dây.
- **Ours:** top-5 donor theo loss trên dữ liệu train của chính client, cộng EMA (β = 0,7).

Brier vòng 50, client đủ hai kênh (S3: mọi client):

| | Local | FedAvg | FedMSplit | Yin (η̂ = 0,01) | Ours |
|---|---:|---:|---:|---:|---:|
| S1, video nguyên | 0,245 | 0,421 | **0,242** | 0,421 | 0,359 |
| S1, mất video | 0,423 | 0,490 | **0,399** | 0,490 | 0,463 |
| S2, mọi client (own) | 0,337 | 0,548 | **0,336** | 0,548 | 0,478 |
| S2, mất video | 0,425 | 0,481 | **0,395** | 0,481 | 0,465 |
| S3, mọi client (own) | 0,203 | 0,536 | **0,202** | 0,535 | 0,456 |
| accuracy S1 own | 83,1% | 70,1% | 83,8% | 70,1% | 74,4% |

- **FedMSplit so với Local:** khi đủ kênh không khác (p 0,20–0,71); khi mất video −0,024 (S1), −0,029 (S2), mọi p ≤ 0,0001.
- **Theo nhóm kênh (S2):** client chỉ có video thì FedMSplit kém Local (0,395 so với 0,358); client chỉ có audio thì FedMSplit tốt hơn (0,390 so với 0,427).
- **Ours kém Local 0,11–0,25** trong giao thức này. Lý do: ours trộn mô hình của người khác thay vì giữ phần đã học từ dữ liệu riêng. Ours được thiết kế cho người nhận không tự huấn luyện (E04/E05/E08), nên hai giao thức này không so trực tiếp được.

**Độ nhạy (S2, 3 seed, vòng 50, Brier own / mất video):**

| | own | mất video |
|---|---:|---:|
| Local | 0,340 | 0,424 |
| FedMSplit λ = 0,1 / 1 / 10 | 0,340 / 0,453 / 0,663 | 0,395 / 0,406 / 0,533 |
| Yin η̂ = 0,01 / 1 | 0,543 / 0,542 | 0,488 / 0,487 |
| Yin η̂ = 10 / 100 / 1000 | 0,384 / 0,367 / 0,399 | **0,386** / 0,402 / 0,439 |

- **η̂ của paper (0,01) không chuyển sang được thiết lập này:** ξ gần như không rời mức đều, nên Yin et al. trở thành FedAvg. Độ lớn gradient phụ thuộc mô hình và cách chuẩn hóa.
- **Với η̂ = 10–100, Yin et al. tốt nhất khi mất video, nhưng vẫn kém Local khi đủ kênh.** η̂ được chọn trên chính S2, nên số liệu này lạc quan.

## 6. E07: Conditional Empirical Bayes (định nghĩa của chúng tôi, hậu kiểm trên E04/E05)

Không có paper nào định nghĩa phương pháp này. Định nghĩa: tách loss support của donor d ở trạng thái s thành phần chung pc(d) (trung bình qua trạng thái) và độ lệch theo trạng thái dc(d, s). Ước lượng hậu nghiệm r ≈ b1_s·pc + b2_s·dc. Các hệ số co b là tỷ số tin cậy τ²/(τ² + σ²/n), ước lượng bằng hồi quy trên người nhận của các fold khác (cross-fit), riêng cho từng trạng thái. Pooled tương ứng b2 = 0; context tương ứng b2 = b1. Kết quả tính lại từ `donors.csv`; pooled và context khớp tuyệt đối với E05.

| E05 partial | pooled | context | CEB | hệ số co B = b2/b1 |
|---|---:|---:|---:|---:|
| both | 0,4358 | 0,4303 | 0,4307 | 0,92 (0,78–1,06) |
| missing | 0,4679 | 0,4646 | 0,4653 | 0,69 (0,58–0,85) |
| noise | 0,4310 | 0,4317 | 0,4309 | −0,04 (−0,35–0,41) |

- **CEB học đúng mức tin:** gần như tin hoàn toàn thông tin theo trạng thái khi video nguyên, tin một phần khi mất video, bỏ qua khi video nhiễu. Nhờ đó CEB luôn ngang với cách tốt hơn giữa pooled và context.
- **CEB so với pooled:** −0,005 khi video nguyên (p 0,017; full: −0,006, p 0,001).
- **CEB so với context:** không có khác biệt có ý nghĩa ở mọi ô (|Δ| ≤ 0,0015).
- **E04:** mọi chênh lệch ≤ 0,0014.
- **Kết luận:** CEB là cách chọn an toàn, tự động, không cần biết trước khi nào nên dùng context. Nhưng nó không tạo thêm lợi ích.

## 7. E08: cộng dồn liên tục qua 100 vòng (E05, partial, 5 seed)

Người nhận không tự huấn luyện. Mỗi vòng: chọn top-5 trong các bản upload theo loss support, rồi làm trơn bằng EMA (β = 0,7). Có biến thể theo trạng thái (context).

| Vòng 100 | global | 1 donor/vòng | top-5 | top-5 + EMA | top-5 + EMA theo trạng thái |
|---|---:|---:|---:|---:|---:|
| both | 0,4422 | 0,3995 | 0,3980 | 0,3942 | **0,3864** |
| missing | 0,4418 | 0,4224 | 0,4088 | 0,4075 | **0,4051** |
| noise | 0,4386 | 0,4065 | 0,4008 | **0,3978** | 0,3999 |
| accuracy both | 70,3% | 72,9% | 73,0% | 73,1% | 73,7% |

- **EMA so với global:** −0,034 đến −0,061 ở vòng 20, 50 và 100, p ≤ 0,0001, 79–89/91 người tốt hơn. Khoảng cách hẹp dần theo vòng nhưng không biến mất.
- **EMA so với chọn 1 donor mỗi vòng:** −0,005 đến −0,018; lớn nhất khi mất video (−0,015).
- **Theo trạng thái so với pooled:** both −0,008, missing −0,002 đến −0,003 (p < 0,02), noise +0,001 đến +0,002 (hại, p ≤ 0,0001). Đây là lần đầu tín hiệu theo trạng thái ổn định qua các vòng, nhưng vẫn nhỏ và không đi một chiều.

## 8. E09: tái tạo so với chọn/giảm trọng số kênh (E05, partial, Brier)

Tái tạo video từ audio bằng ridge (CV theo nhóm). Khử nhiễu bằng hậu nghiệm Gaussian. R² tái tạo: embedding 0–5%, thủ công 2–13%.

| E05, checkpoint chung | drop | drop + T | recon | recon + soft | recon + soft + T |
|---|---:|---:|---:|---:|---:|
| mất video | 0,4995 | 0,4898 | 0,4918 | 0,4883 | **0,4799** |

| E05, video nhiễu | noisy | soft | soft + T | denoise | denoise + soft | select | recon |
|---|---:|---:|---:|---:|---:|---:|---:|
| Brier | 0,4692 | 0,4608 | **0,4552** | 0,4718 | 0,4697 | 0,4571 | 0,4918 |

- **Mất video:** recon + soft + T so với drop + T: −0,0099 (checkpoint chung) và −0,0107 (donor pooled), p ≤ 0,0001. Lợi ích không chỉ do hiệu chỉnh xác suất. Vì R² gần 0, đây không phải "khôi phục video". Nhiều khả năng head video nhận đầu vào dự đoán từ audio và hoạt động như thêm một bộ phân loại trên audio.
- **Video nhiễu:**
  - Tái tạo kém hơn giữ quan sát nhiễu: +0,023 (base), +0,029 (pooled).
  - Khử nhiễu kém hơn soft: +0,011.
  - Chọn giữa các cách (select) so với soft: −0,0036 (p 0,023).
  - Temperature thêm vào soft: không ổn định (base −0,0055, ns; pooled +0,0088).
- **E04:** mọi hiệu ứng ≤ 0,01.

## 9. Bảng tổng hợp các E

| E | Câu hỏi | Trả lời ngắn |
|---|---|---|
| Pilot 1–3 | Chọn kênh, đảo hạng, context so với pooled | Có tín hiệu, mẫu nhỏ |
| E04 | Full CREMA-D, đặc trưng thủ công | Cá nhân hóa −0,019; chọn kênh ≈ 0 |
| E05 | Encoder pretrained | Cá nhân hóa −0,04; soft kênh có lợi thật |
| E06 | FedMSplit, Yin et al. | Local ≈ FedMSplit > Yin (η̂ lớn) > FedAvg ≈ Yin (η̂ paper) |
| E07 | Conditional EB | Học đúng mức tin, không vượt cách tốt nhất |
| E08 | Cộng dồn liên tục 100 vòng | Top-K + EMA tốt nhất; theo trạng thái hai chiều |
| E09 | Tái tạo so với chọn kênh | Nhiễu: không tái tạo; mất kênh: lợi nhỏ |
| E10 | MELD 3 kênh | Yin ≈ Ours > FedAvg > FedMSplit > Local; text quyết định; Ours thắng khi mất text |
| E11 | Early stopping + trộn Local theo α (validation) | Ours + Local gần phương pháp tốt nhất ở cả hai bộ dữ liệu; α co về mức chung tốt hơn ở 16/16 ô |
| E12 | CEB transfer utility (đề xuất) | Trọng số theo khối kênh tốt hơn Ours (MELD F tốt nhất mọi E); bước co EB không giúp, hại ở MELD I; theo ngữ cảnh có lợi nhỏ khi mất kênh |
| E12b | Prior theo donor, top-1, + Local (α_s) | Prior theo donor vẫn kém không co; CREMA-D chỉ cần 1 donor; mọi phương pháp + Local (α_s) ≈ 0,445–0,448, tốt nhất tổng thể; `raw` + Local tốt nhất khi mất text |

## 10. E10: MELD, ba kênh (text, audio, video)

**Dữ liệu:**
- MELD (Friends), 13.708 câu. 38 clip ffmpeg không đọc được, còn 13.669 câu. 7 lớp, neutral chiếm 47%.
- Gói `MELD.Raw.tar.gz` (kiểm SHA-256) thiếu `train_sent_emo.csv`; tệp này lấy từ repo GitHub chính thức của MELD.

**Đặc trưng (encoder đóng băng):**
- Text: RoBERTa-base, trung bình token tầng cuối, 768 chiều.
- Audio: wav2vec2-base như E05, 768 chiều.
- Video: ResNet-18 như E05, 512 chiều.

**Client:** cặp (nhân vật chính, mùa phim) có ≥ 30 câu train và ≥ 10 câu dev+test, được 50 client. Lý do: 6 nhân vật chính chiếm 82% số câu, chia theo người chỉ được 6 client. Train local là câu thuộc split train chính thức; test local là câu dev+test của client đó. Câu của các người nói khác gộp thành 1 client chỉ để huấn luyện, không được chấm.

**Thiết lập và kịch bản:** giao thức như E06, 3 kênh, 50 vòng, 5 seed. Modality dropout 15% độc lập mỗi kênh (không bao giờ bỏ cả ba).
- F: mọi client đủ text, audio, video.
- I: mỗi client giữ từng kênh với xác suất 0,5, kiểu FedMSplit; có 7 tổ hợp kênh.

**Trạng thái test** (client đủ 3 kênh): own, miss_t, miss_a, miss_v, only_t. Thêm "gate": client chọn tập kênh dùng khi test bằng loss trên dữ liệu train của chính nó.

**Mốc tham chiếu:** dự đoán chỉ theo tỷ lệ lớp có Brier 0,723. Luôn đoán neutral đạt accuracy 46,4%.

Brier vòng 50 (trung bình theo client) và weighted-F1 (gộp mọi câu test):

| Kịch bản F | Local | FedAvg | FedMSplit | Yin (η̂ = 0,01) | Ours |
|---|---:|---:|---:|---:|---:|
| own (đủ 3 kênh) | 0,825 | 0,666 | 0,698 | **0,576** | 0,593 |
| mất text | 0,908 | 0,892 | 0,833 | 0,817 | **0,752** |
| mất audio | 0,798 | 0,643 | 0,688 | **0,588** | 0,620 |
| mất video | 0,780 | 0,625 | 0,643 | **0,564** | 0,580 |
| chỉ text | 0,742 | 0,600 | 0,643 | **0,575** | 0,627 |
| weighted-F1 own | 0,448 | 0,533 | 0,497 | **0,587** | 0,556 |
| weighted-F1 chỉ text | 0,447 | 0,558 | 0,518 | **0,584** | 0,545 |
| Kịch bản I, own | 0,895 | 0,747 | 0,802 | **0,681** | **0,681** |
| weighted-F1 I own | 0,399 | 0,437 | 0,434 | 0,473 | **0,476** |

**Kết quả ngược với CREMA-D (E06):**
1. **Local là tệ nhất, tệ hơn cả dự đoán theo tỷ lệ lớp** (0,825 so với 0,723). Mỗi client chỉ có khoảng 30–150 câu cho 7 lớp, và Brier của Local tăng dần theo vòng (0,737 ở vòng 1, 0,825 ở vòng 50), tức là quá khớp. FedMSplit (chủ yếu là local cộng prox) cũng chịu ảnh hưởng này. Trên MELD, cộng tác giữa client là cần thiết.
2. **Yin et al. và Ours tốt nhất.**
   - Kịch bản F: Yin tốt hơn FedAvg 0,089 Brier, Ours tốt hơn FedAvg 0,073; Ours so với Yin +0,017 (p 0,065). 49/50 client tốt hơn với Yin.
   - Kịch bản I: Yin và Ours ngang nhau (0,681).
   - Khác với CREMA-D, ở đây Yin với η̂ = 0,01 không trùng FedAvg: các hệ số ξ có di chuyển.
   - Khi mất text, Ours tốt nhất (−0,065 so với Yin, p ≤ 0,0001). Ở các trạng thái khác, Yin tốt hơn Ours 0,016–0,052.
3. **Text mang gần như toàn bộ thông tin.** Chỉ dùng text đạt Brier ≈ đủ 3 kênh (Yin 0,575 so với 0,576; FedAvg 0,600 so với 0,666, tức là thêm audio/video còn làm FedAvg kém đi). Mất text thì Brier lên 0,75–0,91 và weighted-F1 tụt xuống khoảng 0,27–0,37.
4. **Chọn kênh (gate) giúp FedAvg nhưng không giúp Yin/Ours.**
   - FedAvg + gate: −0,017 đến −0,039 Brier ở mọi trạng thái có từ hai kênh trở lên (p ≤ 0,001). Khi chỉ có text thì gate không có gì để chọn. Gate thường bỏ audio/video vì chúng làm hại mô hình chung.
   - Với Ours, gate luôn giữ đủ kênh (Δ = 0). Với Yin, Δ ≈ 0. Hai phương pháp cá nhân hóa này đã tự giảm phần hại của kênh yếu.
5. **Mọi phương pháp có xu hướng quá khớp sau khoảng vòng 5–20** (ví dụ FedAvg 0,601 ở vòng 5, 0,666 ở vòng 50). Siêu tham số lấy từ CREMA-D, chưa chỉnh lại cho MELD. Không có early stopping, nên các con số vòng 50 là bi quan cho mọi phương pháp như nhau.
6. **Mức tuyệt đối:** weighted-F1 cao nhất 0,59, thấp hơn các công trình MELD tập trung có fine-tune (khoảng 0,65–0,67). Lý do: head tuyến tính trên đặc trưng đóng băng lấy trung bình, không dùng ngữ cảnh hội thoại, và dữ liệu bị chia nhỏ theo client.

**Ý nghĩa với câu hỏi chọn kênh:** trên MELD, kênh mất có ảnh hưởng rất không đồng đều (text quyết định). Selector theo trạng thái chỉ có giá trị khi mất text: đó là trạng thái duy nhất mà cách chọn donor theo loss của client (Ours) thắng rõ hệ số tổng hợp học được (Yin).

## 11. E11: early stopping và co thích ứng về Local (CREMA-D S1–S3, MELD F/I)

**Câu hỏi:** Local thắng trên CREMA-D nhưng thua xa trên MELD, còn Ours thì ngược lại. Có cách nào tự đứng gần phương pháp tốt hơn ở cả hai bộ dữ liệu không?

**Giao thức:**
- Mỗi client tách 20% dữ liệu train của mình làm validation. Cách tách giống nhau cho mọi phương pháp, nên mọi phương pháp chỉ huấn luyện trên 80% dữ liệu.
- **Early stopping theo client:** lấy vòng có Brier validation thấp nhất (trạng thái own), xét trong 50 vòng.
- **Trộn với Local:** p = α·p_Local + (1 − α)·p_A, với α thuộc lưới 0; 0,1; …; 1 và được chọn trên validation. Có bốn quy tắc chọn α:
  - `c`: chọn α riêng cho từng client.
  - `g`: một α chung cho mỗi kịch bản và seed.
  - `s`: co α của client về α chung, α_s = (n_val·α_c + 20·α_g) / (n_val + 20). Hệ số 20 được cố định trước khi xem kết quả.
  - `cs`: chọn α riêng cho từng client và từng trạng thái test.
- 5 seed. Mô hình và phương pháp giữ nguyên như E06/E10.

Brier trên test (sau early stopping), trung bình theo client:

| | CREMA S1 | CREMA S2 | CREMA S3 | MELD F | MELD I |
|---|---:|---:|---:|---:|---:|
| **own:** Local | 0,313 | 0,405 | 0,284 | 0,755 | 0,779 |
| Local, vòng 50 (không ES) | 0,298 | 0,386 | **0,232** | 0,825 | 0,892 |
| FedMSplit | **0,278** | **0,378** | 0,276 | 0,723 | 0,769 |
| Yin | 0,431 | 0,543 | 0,534 | **0,576** | 0,671 |
| Ours | 0,377 | 0,494 | 0,461 | 0,584 | **0,660** |
| Ours + Local (α_s) | 0,317 | 0,388 | 0,279 | 0,592 | 0,666 |
| Ours + Local (α_g) | 0,321 | 0,399 | 0,282 | 0,590 | 0,665 |
| **mất video:** Local | 0,475 | 0,470 | 0,334 | 0,727 | 0,715 |
| FedMSplit | 0,436 | **0,429** | **0,324** | 0,681 | 0,683 |
| Yin | 0,508 | 0,506 | 0,548 | **0,572** | **0,564** |
| Ours | 0,475 | 0,480 | 0,477 | 0,579 | 0,579 |
| Ours + Local (α_s) | 0,442 | 0,435 | 0,329 | 0,587 | 0,589 |
| **mất text** (MELD): Local / Yin / Ours / Ours + Local (α_s) | | | | 0,833 / 0,809 / **0,735** / 0,738 | 0,834 / 0,813 / 0,774 / **0,763** |

**Kết quả:**
1. **Trộn với Local theo α chọn trên validation cho kết quả gần phương pháp tốt nhất ở cả hai bộ dữ liệu.** Không phương pháp gốc nào làm được điều này: FedMSplit tốt nhất trên CREMA-D nhưng kém trên MELD (0,72–0,77), còn Yin tốt trên MELD nhưng kém trên CREMA-D (0,43–0,54).
   - CREMA-D, own: Ours + Local tốt hơn Ours từ 0,053 đến 0,172 Brier (p ≤ 0,0001). So với Local (có early stopping), kết quả ngang nhau hoặc tốt hơn: S2 −0,014 (p 0,002) với α_c; S1 và S3 có khoảng tin cậy chứa 0.
   - CREMA-D, mất video: Ours + Local tốt hơn Local từ 0,023 đến 0,038 (S1, S2). Ở S3 thì ngang.
   - MELD: Ours + Local tốt hơn Local từ 0,155 đến 0,165, nhưng kém Ours 0,006–0,016 (p ≤ 0,01). Đây là cái giá phải trả để thắng trên CREMA-D.
2. **α học được dễ diễn giải.** Client càng có nhiều dữ liệu riêng hữu ích thì α càng lớn.
   - Theo kịch bản: MELD F α ≈ 0,2; CREMA S1 0,35; CREMA S2 0,47; CREMA S3 (label skew) 0,67–0,78.
   - Theo kênh: ở CREMA S2, client chỉ có audio có α 0,07, còn client chỉ có video có α 0,91 (video mang đặc trưng riêng của từng người). Ở MELD I, client chỉ có text có α 0,09.
3. **Co α về α chung (α_s, kiểu Empirical Bayes) tốt hơn chọn α riêng từng client (α_c)** ở cả 16/16 ô (kịch bản × trạng thái), chênh 0,002–0,012, và 11/16 ô có p ≤ 0,01. Ngược lại, **chọn α riêng cho từng trạng thái (α_cs) không giúp:** kém hơn α_c ở 7/11 ô có khác biệt (+0,002 đến +0,014; ở CREMA-D khi mất video luôn kém hơn), chỉ tốt hơn ở 4 ô và mức tốt hơn nhỏ (−0,001 đến −0,005). Lý do: mỗi client chỉ có 6–32 câu validation, quá ít để ước lượng thêm một tham số cho mỗi trạng thái. Đây là cùng một bài học như E07: co về mức chung có lợi, còn điều kiện hóa theo trạng thái thì cần nhiều dữ liệu.
4. **Early stopping với validation nhỏ có hai mặt.** Trên CREMA-D (khoảng 12 clip validation mỗi client), early stopping làm Local kém đi 0,015–0,052 so với chạy đủ 50 vòng, vì Local trên CREMA-D chưa quá khớp và validation quá nhiễu. Trên MELD thì early stopping giúp Local 0,070–0,11. Với Ours và Yin, ảnh hưởng của early stopping nhỏ hơn (|Δ| ≤ 0,038; lợi nhiều nhất ở MELD I). Vòng tốt nhất (trung vị): CREMA-D 33–48; MELD: Local 2–3, FedAvg 4, Ours 13–16, Yin 17–23.
5. **Bảng chưa công bằng hoàn toàn trên CREMA S3:** Local chạy đủ 50 vòng (0,232) tốt hơn mọi biến thể có early stopping. Trộn với Local bản vòng 50 thì không chọn được α, vì không còn dữ liệu validation độc lập.

**Ý nghĩa:** ghép cá nhân hóa theo donor với một trọng số tin-vào-Local được co về mức chung là ứng viên tốt cho phương pháp chính: ổn định trên cả hai bộ dữ liệu, và α giải thích được theo lượng dữ liệu và loại kênh. Nó chưa vượt phương pháp tốt nhất của từng bộ dữ liệu.

## 12. E12: Conditional Empirical Bayes transfer utility (đề xuất của bạn)

**Cài đặt** (`e12.py`; cùng client, cùng cách tách fit/validation/test và cùng early stopping như E11, nên so sánh trực tiếp được với các baseline của E11):
- **Transfer utility:** sau mỗi vòng, client i đo trên dữ liệu fit của mình, với từng ngữ cảnh kênh s và từng khối kênh m ∈ s: d_ij(x) = Brier khi dùng khối của chính i − Brier khi thay khối m bằng khối m của donor j.
  - Û_ij^{m,s} = trung bình của d_ij; σ²_ij = phương sai của d_ij chia cho n_i.
  - Ngữ cảnh s gồm: tập kênh của client, và với client đủ kênh thì thêm từng trạng thái mất kênh.
  - Utility tính trên tối đa 500 mẫu fit. Client `_rest` của MELD chỉ dùng ngữ cảnh own.
- **Prior:** tính trên mọi cặp (i, j) có cùng (m, tập kênh của s). μ là trung bình Û; τ² = max(var Û − trung bình σ², 10⁻⁸) (method of moments).
- **Co:** Ũ = τ²/(τ²+σ²)·Û + σ²/(τ²+σ²)·μ.
- **Trọng số:** α = softmax_j(Ũ/T) trên các donor j ≠ i có khối m. Mỗi ngữ cảnh s có một mô hình riêng P_i^s, cập nhật bằng EMA với β = 0,7 như Ours. Local training luôn bắt đầu từ P_i^own.
- **T** thuộc {0,001; 0,003; 0,01; 0,03}, chọn trên validation. Trên CREMA-D chạy thêm 0,001 và sau đó (mục 12b) 0,0003, vì T tốt nhất liên tục nằm ở biên dưới của lưới. Các số trong bảng dưới đây dùng lưới đầy đủ.
- **Ablation:**
  - `raw`: bỏ bước co (Ũ = Û).
  - `ceb_ns`: không điều kiện theo ngữ cảnh; trạng thái mất kênh dùng chung trọng số của own.
- **CEB + Local:** trộn với Local như E11, α_c chọn trên validation.

Brier test, trạng thái own (Ours + Local ở đây dùng α_c):

| | CREMA S1 | CREMA S2 | CREMA S3 | MELD F | MELD I |
|---|---:|---:|---:|---:|---:|
| Local | 0,313 | 0,405 | 0,284 | 0,755 | 0,779 |
| FedMSplit | **0,278** | **0,378** | **0,276** | 0,723 | 0,769 |
| Yin | 0,431 | 0,543 | 0,534 | 0,576 | 0,671 |
| Ours | 0,377 | 0,494 | 0,461 | 0,584 | 0,660 |
| `raw` (không co) | 0,385 | 0,479 | 0,398 | **0,553** | **0,654** |
| **CEB** | 0,386 | 0,480 | 0,401 | **0,553** | 0,682 |
| Ours + Local | 0,323 | 0,390 | 0,289 | 0,600 | 0,670 |
| CEB + Local | 0,337 | 0,405 | 0,291 | 0,574 | 0,686 |
| T chọn (CEB) | 0,0003 | 0,001 | 0,001 | 0,03 | 0,01 |

Mất text trên MELD (F / I): CEB 0,718 / 0,786; `raw` 0,718 / 0,737; Ours 0,735 / 0,774; Yin 0,809 / 0,813.

**Kết quả:**
1. **Trọng số mềm theo utility từng khối kênh (phần lõi của đề xuất) là cải tiến thật so với Ours.**
   - MELD F: CEB tốt hơn Ours 0,016–0,031 ở mọi trạng thái (p ≤ 0,0001) và tốt hơn Yin 0,023 ở own (p 0,0005). Đây là Brier tốt nhất trên MELD F trong toàn bộ các E. Accuracy 59,4% (Yin 58,1%); weighted-F1 0,580, ngang Yin (0,585).
   - CREMA S3 (label skew): CEB tốt hơn Ours 0,060–0,062. CREMA S2: tốt hơn 0,014 ở own.
   - CEB kém Ours ở CREMA S1 (+0,009, p 0,08) và MELD I (+0,022).
   - Bản `raw` tốt hơn Ours ở 13/16 ô.
2. **Bước co Empirical Bayes trên utility không giúp.**
   - CEB so với `raw`: |Δ| ≤ 0,007 ở CREMA-D và MELD F, phần lớn không có ý nghĩa.
   - Ở MELD I, co làm kết quả kém đi rõ: +0,029 đến +0,053 ở mọi trạng thái (p ≤ 0,0001).
   - Giả thuyết, chưa kiểm chứng: ở MELD I các client có 7 tổ hợp kênh khác nhau, nên mỗi nhóm (m, ngữ cảnh) dùng để tính prior chứa ít cặp và lẫn nhiều loại client. Khi đó τ² nhỏ, utility bị kéo mạnh về μ, và softmax gần như phẳng (gần FedAvg). Cách kiểm tra: ghi lại hệ số co σ²/(τ²+σ²) theo nhóm.
   - Trái lại, co ở **mức trọng số trộn Local** (α_s ở E11) luôn có lợi. Như vậy co về mức chung có ích khi lượng cần ước lượng ít chiều (một α mỗi client). Với utility của từng cặp donor, nó không giúp.
3. **Điều kiện theo ngữ cảnh kênh có lợi nhỏ nhưng khá nhất quán ở trạng thái mất kênh.** CEB so với `ceb_ns` tốt hơn ở 9/11 ô mất kênh:
   - CREMA S1 mất video −0,010 (p 0,007); CREMA S3 −0,013 (p 0,05).
   - MELD F: mất audio −0,006, mất text −0,003, chỉ text −0,006 (p ≤ 0,001).
   - MELD I: mất audio −0,015, chỉ text −0,025.
   - Ngoại lệ: CREMA S2 mất video +0,008 (p 0,05) và MELD I mất text +0,002 (không có ý nghĩa).
   - Đây là bằng chứng rõ nhất trong các E rằng chọn bên gửi theo trạng thái kênh có giá trị, với điều kiện trọng số được học theo từng khối kênh, chứ không chọn nguyên mô hình như E04/E05/E08.
4. **Chưa thay được phần trộn Local trên CREMA-D.** CEB + Local kém Ours + Local 0,011–0,022 ở CREMA S1/S2, nhưng tốt hơn 0,013–0,026 ở MELD F. Trên CREMA S1, Local và FedMSplit vẫn tốt nhất.
5. **T tốt nhất trên CREMA-D nằm ở biên dưới của lưới**, tức là trọng số gần như dồn vào một donor. Mục 12b kiểm tra thêm: T = 0 (top-1) cho kết quả như T nhỏ. Trên MELD, T tốt nhất nằm trong lưới (0,01–0,03).

**Đề xuất chỉnh thuật toán theo kết quả:**
- Giữ phần utility theo từng khối kênh và từng ngữ cảnh kênh: đây là phần mang lại lợi ích.
- Bỏ co trên từng cặp (i, j), hoặc tính prior theo donor j (μ_j, uy tín của donor trên toàn quần thể) thay vì một μ chung. Prior chung kéo mọi donor về cùng một giá trị, nên xóa luôn thông tin cần để chọn donor.
- Chuyển Empirical Bayes sang mức "tin Local bao nhiêu" (α_s của E11), nơi nó đã chứng minh có lợi.

### 12b. Bản sửa: prior theo donor, chọn một donor, co ở mức α trộn Local

**Thay đổi so với E12** (`pipeline_e12b.sh`, cùng giao thức và cùng phần tách dữ liệu):
- `donor`: prior riêng cho từng donor j trong mỗi (m, ngữ cảnh). μ_j là trung bình Û_ij trên các client nhận i, tức uy tín của donor; τ²_j = max(var_i Û_ij − trung bình σ², 10⁻⁸). Donor có ít hơn 3 client nhận dùng lại prior chung.
- Thêm T = 0,0003 và T = 0 (chỉ lấy donor có Ũ cao nhất) trên CREMA-D.
- Mọi biến thể được trộn với Local theo α_s của E11: α riêng co về α chung, N0 = 20.

Brier test, trạng thái own. Cột "trung bình" lấy trung bình 5 kịch bản; cột "cách xa nhất" là khoảng cách lớn nhất tới phương pháp tốt nhất của từng kịch bản:

| | CREMA S1 | CREMA S2 | CREMA S3 | MELD F | MELD I | trung bình | cách xa nhất |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local | 0,313 | 0,405 | 0,284 | 0,755 | 0,779 | 0,507 | 0,202 |
| FedMSplit | **0,278** | **0,378** | **0,276** | 0,723 | 0,769 | 0,485 | 0,170 |
| Yin | 0,431 | 0,543 | 0,534 | 0,576 | 0,671 | 0,551 | 0,258 |
| Ours | 0,377 | 0,494 | 0,461 | 0,584 | 0,660 | 0,515 | 0,185 |
| `raw` (utility theo khối, không co) | 0,385 | 0,480 | 0,402 | **0,553** | **0,654** | 0,495 | 0,126 |
| CEB (prior chung) | 0,386 | 0,480 | 0,401 | **0,553** | 0,682 | 0,500 | 0,125 |
| `donor` (prior theo donor) | 0,384 | 0,478 | 0,406 | 0,554 | 0,676 | 0,500 | 0,130 |
| Ours + Local (α_s) | 0,317 | 0,388 | 0,279 | 0,592 | 0,666 | 0,448 | 0,039 |
| Yin + Local (α_s) | 0,315 | 0,390 | 0,282 | 0,578 | 0,661 | **0,445** | **0,037** |
| `raw` + Local (α_s) | 0,332 | 0,399 | 0,278 | 0,564 | 0,658 | 0,446 | 0,054 |

Trung bình các trạng thái mất kênh (5 kịch bản): Yin + Local 0,492; `raw` + Local 0,497; Ours + Local 0,502; FedMSplit 0,530. Riêng khi mất text trên MELD (F / I): `raw` + Local 0,721 / 0,738, Yin + Local 0,767 / 0,767, Ours + Local 0,738 / 0,763.

**Kết quả:**
1. **Prior theo donor sửa được một phần thiệt hại của prior chung, nhưng vẫn không bằng bản không co.**
   - So với CEB: tốt hơn ở MELD I 0,007–0,030 (p ≤ 0,01 ở 4/5 trạng thái). Ở các kịch bản khác thì ngang nhau.
   - So với `raw`: kém hơn ở MELD I 0,018–0,035, và ngang ở các kịch bản khác.
   - Kết luận: trong mọi dạng đã thử, co utility của từng cặp donor không mang lại lợi ích. Nên bỏ bước này.
2. **Trên CREMA-D chỉ cần một donor.** Với `raw`, validation chọn T = 0 ở S2 và S3. Bản top-1 cho kết quả trùng hoặc gần như trùng softmax với T nhỏ (|Δ| ≤ 0,003). Trên MELD thì T tốt nhất là 0,01–0,03, tức là cộng nhiều donor.
3. **Trộn Local với α_s là thành phần mang lợi ích lớn nhất và ổn định nhất.**
   - Cả ba bản "+ Local (α_s)" có trung bình 0,445–0,448, tốt hơn mọi phương pháp đơn lẻ (tốt nhất là 0,485). Khoảng cách tới phương pháp tốt nhất của từng kịch bản không quá 0,04–0,05, so với 0,13–0,26 của các phương pháp đơn lẻ.
   - `raw` + Local tốt hơn Local ở 15/16 ô (13 ô p ≤ 0,01). Ngoại lệ duy nhất là CREMA S1 own (+0,019).
4. **Phương pháp nền nào đứng dưới phần trộn Local thì quan trọng ít hơn, và phụ thuộc bộ dữ liệu.**
   - `raw` + Local tốt hơn Ours + Local ở 12/16 ô: MELD −0,008 đến −0,029; CREMA S3 ngang. Nhưng kém hơn ở CREMA S1/S2 (+0,011 đến +0,017).
   - So với Yin + Local: `raw` + Local tốt hơn khi mất text trên MELD (−0,046 và −0,028, p ≤ 0,001) và ở MELD F own (−0,014). Kém hơn ở CREMA S1/S2 (+0,009 đến +0,029) và khi chỉ có text trên MELD (+0,007 đến +0,015).
   - Như vậy utility theo từng khối kênh có giá trị riêng ở đúng trạng thái mà đề tài quan tâm: mất kênh mạnh nhất (text).

**Thuật toán đề xuất sau E12b:**
1. Mỗi vòng, client đo utility của khối kênh m từ từng donor, theo từng ngữ cảnh kênh s, trên dữ liệu của chính mình.
2. Không co utility; trọng số donor = softmax(Û/T). T chọn trên validation; ở dữ liệu nhiều (CREMA-D) T → 0, tức chọn một donor.
3. Cập nhật mô hình cá nhân theo từng ngữ cảnh bằng EMA.
4. Khi dự đoán, trộn với Local: p = α·p_Local + (1 − α)·p_fed. α của từng client chọn trên validation rồi co về α chung theo kiểu Empirical Bayes.

Điểm mạnh: ổn định trên cả hai bộ dữ liệu, và tốt nhất khi mất text. Điểm yếu: trên CREMA S1/S2 kém Yin + Local và Ours + Local khoảng 0,01–0,03.

### 12c. Có điều kiện theo ngữ cảnh hay không: `raw` so với `raw_ns`

Cả hai đều dùng utility không co và cùng lưới T (T chọn trên validation).
- `raw`: mỗi trạng thái kênh s có utility và mô hình cá nhân riêng.
- `raw_ns`: dùng một utility và một mô hình chung, lấy từ trạng thái own, cho mọi trạng thái.

Bảng dưới là chênh lệch Brier test, `raw` − `raw_ns`; âm nghĩa là `raw` tốt hơn. Cột n là số client; p theo kiểm định hoán vị dấu, bootstrap theo client. Thư mục: `raw_ns_check.fqL4py/results_e12/`.

| Ô | n | raw − raw_ns | p | +Local(α_s) | p |
|---|---|---|---|---|---|
| CREMA S1 miss_v | 91 | −0,011 | 0,0001 | −0,006 | 0,0006 |
| CREMA S2 miss_v | 84 | −0,006 | 0,10 | −0,002 | 0,36 |
| CREMA S3 miss_v | 84 | −0,026 | 0,0003 | −0,007 | 0,006 |
| MELD F miss_a | 50 | −0,009 | <0,001 | −0,006 | <0,001 |
| MELD F miss_t | 50 | −0,004 | 0,003 | −0,002 | 0,03 |
| MELD F miss_v | 50 | 0,000 | 0,98 | −0,000 | 0,55 |
| MELD F only_t | 50 | −0,009 | <0,001 | −0,007 | <0,001 |
| MELD I miss_a | 36 | −0,010 | <0,001 | −0,007 | <0,001 |
| MELD I miss_t | 36 | −0,002 | 0,27 | −0,000 | 0,92 |
| MELD I miss_v | 36 | +0,002 | 0,06 | +0,001 | 0,37 |
| MELD I only_t | 36 | −0,008 | 0,003 | −0,008 | <0,001 |

Ở trạng thái own hai phương pháp trùng nhau, đúng như thiết kế.

Kết luận:
- Trong 11 ô mất kênh, chọn donor theo ngữ cảnh tốt hơn ở 9 ô và có ý nghĩa (p < 0,05) ở 7 ô, cả khi chưa và khi đã trộn Local.
- Không ô nào xấu đi có ý nghĩa.
- Lợi ích lớn nhất ở CREMA S3 (−0,026) và ở các trạng thái mất audio hoặc chỉ còn text trên MELD.
- Mất video trên MELD gần như không đổi; kênh video vốn yếu nên utility của nó ít khác giữa các ngữ cảnh.

Vì vậy phần "theo ngữ cảnh kênh" trong đề xuất có giá trị riêng, độc lập với bước co (E12 cho thấy bước co thường không giúp).

### 12d. E12d: nhiệt độ softmax, từ Top1 đến Uniform

Câu hỏi: lợi ích của `raw` đến từ việc chọn donor sắc nét, hay chỉ từ việc trộn đều nhiều donor?

**Thiết lập**
- Lưới T = {0; 0,0003; 0,001; 0,003; 0,01; 0,03; 0,1; 0,3; 1; ∞}. T = 0 là Top1 (argmax), T = ∞ là Uniform trên mọi donor.
- Chạy 5 seed × 50 vòng, cho `raw` và `raw_ns`, trên 5 ô dữ liệu: tổng 475 job.
- `raw_sel` là `raw` tại T hữu hạn dương tốt nhất theo Brier validation (trạng thái own, trung bình đều theo client). Quy tắc này được đăng ký trước khi chạy full.
- T đã chọn: CREMA S1 0,001; S2 và S3 0,0003; MELD F và I 0,03.

**Thống kê**
- Bootstrap ghép cặp, p dùng sign-flip, Holm trong từng family.
- MELD gom cụm theo nhân vật, nên chỉ có 6 cụm. Với 6 cụm, sign-flip chính xác có p nhỏ nhất là 2/2⁶ = 0,03125 (bản đầu của báo cáo ghi ≈ 0,028; đó là xấp xỉ Monte Carlo (b+1)/(B+1), không phải 2/2⁶, xem mục 12h); sau Holm trên 10 contrast, không contrast MELD nào có thể đạt p_holm < 0,05. Vì vậy với MELD, báo cáo dựa vào độ lớn hiệu ứng và CI, không dựa vào p.

**Kiểm tra**
- Tái lập E12c giống hệt cả 19380/19380 bản ghi.
- Split khớp E11 Local; không có xác suất lỗi; không client nào rơi vào trường hợp pool rỗng.
- Một contrast và một phép tính Brier được tính lại thủ công, khớp.

Kết quả: `results_e12d/full/` (`contrasts.csv`, `summary.csv`, `temperature_curve.csv`, `effective_donors.csv`).

**Brier test, raw_sel − Uniform (âm là raw_sel tốt hơn)**

| Ô | own | p_holm | Mất kênh | +Local(α_s): own | Mất kênh |
|---|---|---|---|---|---|
| CREMA S1 | −0,114 | 0,002 | miss_v −0,076 | **+0,010** (p_holm 0,03) | +0,001 |
| CREMA S2 | −0,111 | 0,002 | miss_v −0,050 | −0,002 | +0,005 |
| CREMA S3 | −0,194 | 0,002 | miss_v −0,181 | −0,006 (0,013) | −0,010 (0,013) |
| MELD F | −0,027 [−0,032; −0,021] | 0,28 | miss_t −0,092; miss_v −0,025; miss_a +0,013; only_t +0,015 | −0,023 | miss_t −0,046; miss_v −0,024 |
| MELD I | −0,017 [−0,021; −0,012] | 0,28 | miss_t −0,074; miss_a +0,005; only_t +0,012 | −0,007 | miss_t −0,028 |

**Kết luận**
1. **Chọn donor sắc nét hơn hẳn Uniform khi chưa trộn Local.** Ở CREMA, T được chọn gần như là Top1: số donor hiệu dụng N_eff ở vòng 50 chỉ 1,1–1,2. Top1 cho kết quả gần như bằng `raw_sel`; ở S2 và S3, T = 0 thậm chí tốt nhất trên validation. Ở MELD, T tốt nhất là 0,03 (N_eff 12–28 donor) và Top1 kém Uniform rõ (own +0,069 ở F). Với MELD, nên lấy trung bình mềm trên một nhóm donor, không chọn một donor.
2. **Sau khi trộn Local, phần lớn lợi ích biến mất ở CREMA.** Ở S1, Uniform + Local còn tốt hơn `raw_sel` + Local (+0,010, có ý nghĩa). Lý do: với Uniform, α_s tự tăng (0,54 so với 0,26), tức là bước trộn bù lại cho donor kém. Chỉ ở S3 (lớp lệch theo client), chọn donor vẫn có lợi sau khi trộn (−0,006 đến −0,010). Ở MELD, lợi ích còn khoảng 0,02 ở own và lớn ở miss_t, nhưng không kiểm định được vì chỉ có 6 cụm.
3. **Theo ngữ cảnh (family C, raw − raw_ns tại cùng T):** tái lập kết luận của 12c. Có ý nghĩa ở CREMA S1 (−0,011) và S3 (−0,019). Ở MELD mọi hiệu ứng đều nhỏ, từ −0,010 đến +0,002, và không đạt ý nghĩa sau Holm khi gom cụm theo nhân vật. Khác với 12c, bản 12c chưa gom cụm và chưa hiệu chỉnh đa kiểm định.
4. **Validation chọn T hợp lý nhưng còn nhiễu.** Ở S2 và S3, T dương nhỏ nhất bị chọn chỉ vì quy tắc buộc T hữu hạn dương, trong khi T = 0 tốt hơn trên validation. Lưới T còn nên mở xuống dưới 0,0003.

### 12e. E12e: thành phần nào của donor pool có tác dụng (thiết kế 2⁴)

**Bốn yếu tố**
- self: include hoặc exclude. include thêm chính client vào pool, với utility = 0.
- pool: full hoặc block. full chỉ giữ những donor có đủ mọi kênh của client nhận.
- weighting: top5_equal (5 donor có utility cao nhất, trọng số bằng nhau) hoặc softmax (T lấy từ E12d).
- context: on (`raw`) hoặc off (`raw_ns`).

Tổng 16 cấu hình, chạy 5 seed × 50 vòng. Ở CREMA S1 và MELD F mọi client đều có đủ kênh, nên full trùng block; 8 cấu hình full ở hai ô này được ghi là alias, không chạy lại. Tổng cộng chạy 320 job.

Kiểm tra: đủ 320/320 job, không có xác suất lỗi, một hiệu ứng được tính lại thủ công và khớp. Kết quả nằm ở `results_e12e/full/`.

**Brier test, trạng thái own.** context không đổi kết quả ở own, đúng như thiết kế.

| Cấu hình | S1 | S2 | S3 | MELD F | MELD I |
|---|---|---|---|---|---|
| exclude.block.softmax (= `raw`) | 0,385 | 0,482 | 0,398 | **0,553** | **0,654** |
| exclude.block.top5_equal | 0,396 | 0,508 | 0,453 | 0,584 | 0,656 |
| exclude.full.softmax | 0,385 | 0,487 | 0,411 | 0,553 | 0,668 |
| include.block.softmax | 0,399 | **0,474** | **0,361** | 0,662 | 0,743 |
| include.block.top5_equal | 0,383 | 0,493 | 0,428 | 0,590 | 0,658 |
| Ours (E11) | 0,377 | 0,494 | 0,461 | 0,584 | 0,660 |
| Local (E11) | 0,313 | 0,405 | 0,284 | 0,755 | 0,779 |

**Hiệu ứng chính.** Mỗi hiệu ứng là trung bình trên 8 tổ hợp của ba yếu tố còn lại; Holm áp dụng trong từng yếu tố.
- **context (on − off), chỉ ở trạng thái mất kênh:** CREMA S1 −0,013, S2 −0,008, S3 −0,031, cả ba đều p_holm < 0,01. Ở MELD, hiệu ứng nằm trong khoảng −0,010 đến +0,001. Đây là thành phần ổn định nhất.
- **pool (full − block):** full làm kém đi ở mọi ô có thể so sánh: CREMA S2 +0,005, S3 +0,018 (p_holm ≤ 0,02), MELD I +0,007 đến +0,021. Bỏ các donor chỉ có một phần kênh làm mất thông tin hữu ích; utility theo khối kênh đã tự xử lý chuyện thiếu kênh.
- **self (include − exclude):** đổi dấu theo dữ liệu. Ở CREMA S2 và S3 có lợi (−0,013 và −0,035), ở MELD có hại (+0,04 đến +0,06).
- **weighting:** tương tác mạnh với self, nên hiệu ứng chính không đọc riêng được. Khi exclude, softmax tốt hơn top5 ở mọi ô. Khi include, softmax ở MELD hỏng: Brier 0,66 so với 0,55.

**Giải thích hiện tượng self + softmax (vấn đề phương pháp).** Utility kiểu `train` lệch âm, vì đo in-sample (xem 12f). Chính client có utility đúng bằng 0, nên thường là donor có utility cao nhất. Ở vòng 50, softmax dành cho chính client trung bình 35% trọng số ở MELD F (1/3 số trường hợp trên 50%) và 70% ở CREMA S2, S3 (cột `w_self` trong diag). Phần trọng số này kéo mô hình về Local. Local ở MELD rất kém nên kết quả xấu đi; Local ở CREMA mạnh nên cùng cơ chế lại giúp ích. Với top5_equal, self chỉ chiếm tối đa 1/5, nên tác hại nhỏ hơn. Như vậy "include self" thực chất là một kiểu trộn Local ngầm, với mức trộn do độ lệch của utility quyết định. Bước trộn α_s tường minh làm việc đó minh bạch hơn.

**Kết luận.** Giữ context = on, pool = block, weighting = softmax, self = exclude, tức là đúng cấu hình `raw` hiện tại. Không cấu hình nào thắng Local ở CREMA khi chưa trộn; mọi lựa chọn đều kém Local từ 0,07 đến 0,17 Brier.

### 12f. E12f: ước lượng utility trên dữ liệu nào

Mọi cấu hình đều là `raw` tại T đã chọn ở E12d; chỉ thay cách tính U trên dữ liệu của client.
- **train** (hiện tại): chấm trên chính tập vừa học.
- **holdout**: học trên 80%, chấm trên 20% còn lại.
- **crossfit2 / crossfit5**: chia K fold, mỗi mẫu được chấm đúng một lần bởi mô hình không học mẫu đó.
- **previous**: chấm bằng mô hình của vòng trước.

Các mô hình phụ dùng cho cross-fit chỉ để tính U, không ảnh hưởng tới mô hình chính. Để so trực tiếp, ở các vòng 1, 5, 10, 25, 50, cả năm estimator được tính trên cùng một trạng thái huấn luyện.

Quy mô: 125 job (5 ô × 5 estimator × 5 seed). Kiểm tra: đủ job, không có xác suất lỗi, cross-fit chấm đúng tập con. Kết quả ở `results_e12f/full/`.

**Độ tin cậy của U** (trung bình trên các vòng)

| | CREMA S1 | S2 | S3 | MELD F | MELD I |
|---|---|---|---|---|---|
| U_mean: train / crossfit5 / holdout | −0,16 / +0,01 / +0,11 | −0,24 / −0,04 / +0,11 | −0,36 / −0,34 / −0,17 | −0,19 / −0,05 / −0,04 | −0,24 / −0,09 / −0,06 |
| Tỷ lệ U > 0 ở vòng 50: train / crossfit5 | 0,12 / 0,37 | 0,07 / 0,20 | 0,08 / 0,11 | **0,01 / 0,31** | **0,01 / 0,12** |
| Trùng top-5 với crossfit5 ở vòng 50: train / holdout | 0,68 / 0,36 | 0,84 / 0,47 | 0,88 / 0,48 | 0,71 / 0,35 | 0,86 / 0,53 |

- **`train` lệch âm rõ, nhất là ở MELD:** chỉ 1% utility dương, so với 12–31% khi cross-fit.
- **Thứ hạng donor gần như giữ được:** top-5 của `train` trùng 68–88% với top-5 của crossfit5. Vì vậy softmax trên U của `train` vẫn chọn donor gần đúng; chỉ dấu tuyệt đối của U là sai.
- **holdout nhiễu nhất:** chỉ chấm khoảng 9 clip ở CREMA và 26 câu ở MELD, nên σ² gấp 4–6 lần, và top-5 chỉ trùng 35–53% với crossfit5.

**Kết quả cuối (Brier test, estimator − train; âm là tốt hơn)**

| Ô | holdout | crossfit2 | crossfit5 | previous |
|---|---|---|---|---|
| CREMA S1 own | +0,039 (p_holm 0,006) | **−0,017** (0,035) | +0,001 | **−0,021** (0,018) |
| CREMA S2 own | +0,032 (0,006) | −0,010 (0,71) | −0,003 | −0,007 |
| CREMA S3 own | +0,035 (0,006) | −0,002 | −0,002 | +0,006 |
| CREMA S3 miss_v | +0,038 (0,012) | +0,010 | −0,001 | −0,019 (1,0) |
| MELD F own | 0,000 | −0,004 | −0,004 | −0,001 |
| MELD I own | −0,009 | +0,001 | −0,001 | +0,001 |

**Vấn đề phương pháp: chọn estimator trên validation bị chọn nhầm.** Quy tắc đã đăng ký là chọn estimator có Brier validation own thấp nhất. Quy tắc này chọn **holdout ở cả 5 ô**, trong khi holdout lại là estimator **kém nhất trên test** ở CREMA (+0,03 đến +0,04, có ý nghĩa).

Nguyên nhân hợp lý nhất là tập validation bị dùng hai lần. Validation đã được dùng để chọn checkpoint dừng sớm. Holdout tạo ra quỹ đạo nhiễu nhất, nên giá trị nhỏ nhất của Brier validation qua 50 vòng bị kéo xuống nhiều nhất (winner's curse). Validation lại rất nhỏ, khoảng 12 clip mỗi client ở CREMA.

Kết luận: không dùng chính validation đã dùng cho dừng sớm để chọn estimator hoặc siêu tham số có độ nhiễu khác nhau. Cần một tập inner-validation riêng, hoặc chọn theo client dev. Với E13, λ được chọn bằng inner 2-fold, không qua checkpoint.

**Kết luận E12f**
1. Utility in-sample (`train`) lệch âm nhưng thứ hạng gần như giữ được, nên kết quả cuối không bị ảnh hưởng nhiều. Crossfit5 cho kết quả cuối ngang `train` ở mọi ô (|Δ| ≤ 0,004), với chi phí thêm 5 lần huấn luyện mỗi client mỗi vòng.
2. Nếu cần ngưỡng tuyệt đối trên U, ví dụ gate `max U > 0` của E14, thì phải dùng U cross-fit; dùng U `train` thì gate gần như luôn đóng ở MELD.
3. crossfit2 và previous tốt hơn một chút ở CREMA S1, nhưng không lặp lại ở các ô khác, nên chưa đủ để thay mặc định.

### 12g. E13: protocol v2 và trộn Local thích ứng (ridge)

**Protocol v2** (`core/protocol.py`)
- Giữ nguyên client, tập kênh, tập lớp, validation và test như v1. Test kiểm tra điều này khớp đến từng chỉ số mẫu.
- Chỉ đổi cách chuẩn hoá đặc trưng: mean/std tính trên **mẫu fitting của những client có kênh đó**, không dùng mẫu validation hay test, và không dùng đặc trưng của kênh mà client không quan sát được.
- Chạy lại Local, FedAvg, FedMSplit, Yin, Ours, `raw` và `raw_ns` (T lấy từ E12d) trên v2: 5 seed × 50 vòng, tổng 175 job. Mỗi job lưu xác suất dự đoán trên validation và test cho mọi trạng thái.

**Ảnh hưởng của v2 lên kết quả gốc.** Ở trạng thái own, Brier v2 − v1 nằm trong khoảng −0,004 đến +0,004 cho mọi phương pháp và mọi ô. Như vậy rò rỉ ở bước chuẩn hoá của v1 không làm thay đổi kết luận nào của E06–E12.

**Các quy tắc trộn** p = α·p_Local + (1 − α)·p_Fed, mọi α chỉ dùng validation:

| Quy tắc | α |
|---|---|
| fed_only, local_only, fixed_0.5 | 0; 1; 0,5 |
| global | α_g theo lưới, gộp các client trong cùng seed |
| client_grid | α_c theo lưới, riêng từng client |
| sample_shrink | α_s của E11 (mốc so sánh) |
| closed_form | nghiệm liên tục, λ = 0 |
| **ridge** | argmin Σ Brier + λ(α − α_g^LOCO)². Prior α_g^LOCO tính từ các client **khác** trong cùng seed. λ trên lưới {0 … 100}, chọn bằng inner 2-fold trên validation của từng client, cho từng (ô, base) |
| sample_shrink_lp | dạng α_s nhưng dùng prior LOCO, để tách hiệu ứng của prior khỏi dạng ridge |
| ridge_state | ridge với α riêng theo từng trạng thái kênh, fit trên dự đoán validation có mặt nạ mô phỏng |

**Kiểm tra**
- 175/175 job; split fit, val và test không giao nhau; nhãn validation khớp giữa mọi phương pháp.
- Nghiệm đóng khớp brute-force trên lưới 10⁵ điểm (30 ca ngẫu nhiên).
- Thống kê đủ gộp lại cho đúng nghiệm trên dữ liệu ghép.

Kết quả ở `results_e13/mix/`: `alpha_by_client.csv`, `lambda.csv`, `summary.csv`, `contrasts.csv`, `base_v2.csv`.

**Brier test (own) với base `raw`**

| Quy tắc | S1 | S2 | S3 | MELD F | MELD I |
|---|---|---|---|---|---|
| fed_only | 0,384 | 0,483 | 0,396 | **0,554** | **0,654** |
| local_only | 0,312 | 0,406 | 0,288 | 0,755 | 0,781 |
| fixed_0.5 | **0,306** | 0,405 | 0,299 | 0,600 | 0,677 |
| global | 0,340 | 0,407 | 0,283 | 0,561 | 0,658 |
| client_grid | 0,336 | 0,403 | 0,289 | 0,574 | 0,662 |
| closed_form | 0,336 | 0,403 | 0,288 | 0,574 | 0,662 |
| sample_shrink | 0,333 | **0,399** | **0,280** | 0,564 | 0,658 |
| ridge | 0,337 | 0,401 | **0,280** | 0,562 | 0,657 |

**Contrast ridge − sample_shrink** (dương là ridge kém hơn)
- **P, base `raw`:** CREMA S1 own +0,0035 và miss_v +0,0023; S2 miss_v +0,012 (p_holm 0,002). Các ô CREMA còn lại không khác. MELD tốt hơn đôi chút, −0,001 đến −0,002, nhưng với 6 cụm thì không kiểm định được.
- **P2, các base khác:** 51/80 contrast âm, nhưng trong 7 contrast có ý nghĩa sau Holm thì 6 là dương.
- **R, ridge − sample_shrink_lp:** 9/11 contrast có ý nghĩa là dương. Như vậy dạng ridge, chứ không phải prior LOCO, là phần làm kết quả kém đi.
- **S, ridge_state − ridge (trạng thái mất kênh):** 14/14 contrast có ý nghĩa đều dương, tất cả ở CREMA, từ +0,015 đến +0,041. Fit α theo trạng thái trên validation có mặt nạ mô phỏng làm kết quả xấu đi.

**λ được chọn.** CREMA 0,3–10. MELD F 100, tức gần như dùng nguyên prior gộp. FedMSplit 30–100. Khi λ lớn, ridge gần như trùng với global.

**Kết luận E13**
1. **Ridge liên tục không tốt hơn α_s theo lưới.** Ở CREMA kém đi chút ít nhưng có ý nghĩa (+0,002 đến +0,012); ở MELD tốt hơn khoảng 0,002. Bước trộn E11 vẫn là mặc định hợp lý; không nên thay chỉ để có nghiệm đóng.
2. **Không nên dùng α riêng theo trạng thái kênh**, ít nhất khi ước lượng trên vài chục mẫu validation có mặt nạ mô phỏng. Dùng một α chung từ trạng thái own an toàn hơn.
3. **Mọi quy tắc trộn đều không thắng một base mạnh.**
   - Ở CREMA, FedMSplit không trộn (0,279; 0,379; 0,280) vẫn ngang hoặc tốt hơn mọi tổ hợp `raw` + Local. FedMSplit + Local không cải thiện thêm.
   - Ở MELD, `raw` không trộn (0,554; 0,654) là tốt nhất; trộn Local chỉ làm kém đi 0,003–0,008.
   - fixed_0.5 thắng ở CREMA S1 (0,306), nhưng đây là quan sát trên test, không được dùng để chọn.
4. **Vì sao trộn thích ứng có giới hạn:** validation chỉ có khoảng 12 clip mỗi client ở CREMA. Mọi α ước lượng theo từng client đều nhiễu, và các phương án có tham số tự do chỉ còn khác nhau trong phạm vi nhiễu đó.

### 12h. E14: khi nào nên nhận kiến thức từ donor (gate trước bước cập nhật)

**Câu hỏi.** Ở mỗi vòng, client nhận ứng viên Raw A (bản cập nhật E12 sau EMA) hoặc giữ bản local R, theo `P = R + g(A − R)` với g ∈ [0, 1]. Câu hỏi là có quy tắc g nào, chấm trên dữ liệu fitting, giảm được Harm so với nhận luôn (`always` ≡ Raw E13) mà không làm Brier kém đi hay không.

**Thiết lập.**
- Protocol v2, 5 seed, 50 round. T khóa theo E12d: S1 0,001, S2/S3 0,0003, F/I 0,03. β = 0,7.
- Code ở commit `9cd6b21` (`core/gating.py`, `experiments/e14.py`), phân tích bằng `experiments/analyze_e14.py`. Luật quyết định được đăng ký trước trong `preregistration_e14.json`, trước khi chạy full.
- 475/475 job: a 50, b 150, c 75, d 200.
- Kiểm tra đều đạt:
  - không có xác suất sai và split không giao nhau;
  - `always` trùng `e13_raw` từng phần tử (1865 hàng, sai khác tối đa 0);
  - `never` trùng Local;
  - kiểm tra Brier thủ công và contrast thủ công khớp.
- Cohort là trạng thái own: CREMA có 91 client (91 diễn viên = 91 cụm); MELD có 50 client nhưng chỉ 6 cụm nhân vật.
- Kết quả chính được tính sau khi trộn Local bằng sample_shrink α_s (E11/E13). Bản chưa trộn là family phụ.

**Sign-flip chính xác.** `core/stats.py` thêm nhánh exact cho G ≤ 12 (p = b/2^G, đếm cả tie, không cộng 1). Tính lại E12d–E13 vào `results_exact/` (gồm `p_mc_vs_exact.csv`): số contrast có ý nghĩa sau Holm không đổi (80 → 80). Với 6 cụm, p nhỏ nhất ở MELD là 0,03125, nên sau Holm không contrast MELD nào có ý nghĩa ở E14. Các so sánh MELD dưới đây chỉ dựa vào độ lớn hiệu ứng và CI.

#### E14a: utility trên train lệch chung hay lệch riêng (`results_e14/a`)

Ở mỗi round kiểm toán (1, 5, 10, 25, 50), tính U của từng donor bằng các ước lượng khác nhau:
- `train`: in-sample;
- `cf2`, `cf5`: cross-fit 2 hoặc 5 phần;
- `previous`: mô hình vòng trước;
- `fresh`: 20% mẫu fitting không bao giờ được huấn luyện, chỉ có trên quỹ đạo `audit80`.

Mỗi chênh lệch giữa hai ước lượng được tách thành sai lệch chung b cộng phần dư. `share_common` là tỉ lệ bình phương do b giải thích.

| | MELD (F, I) | CREMA (S1–S3) |
|---|---|---|
| b(cf2 − train) | ≈ +0,15 | −0,08 đến +0,05, đổi dấu |
| share_common | ≈ 0,99 | 0,68–0,79 |
| Spearman(train, cf2) | 0,89–0,91 | 0,51–0,73 |
| b(fresh − cf2) | 0,002–0,024 | +0,05 đến +0,16 |
| Tỉ lệ khối có U > 0: train / cf2 / fresh | 3–4% / 87–92% / 89–92% | train giảm dần theo round; cf5 ≈ 99% trên `always` |

- **MELD:** utility train lệch gần như thuần một hằng số âm. Hằng số này triệt tiêu trong softmax, đúng như giả thuyết từ E12f. Vì vậy thứ hạng donor giữ nguyên, nhưng ngưỡng U > 0 trên train sẽ đóng gần hết. cf2 gần như không lệch so với fresh.
- **CREMA:** phần dư lớn, và dấu của b phụ thuộc quỹ đạo. Ví dụ ở S1, cf5 − train là +0,16 trên `always` nhưng −0,12 trên `audit80`.
- **Vấn đề phương pháp, nhiễu do số bước SGD.** Với batch 32:
  - fit chính thức trên n = 46 chạy 2 batch mỗi epoch;
  - fit phụ cf2 chỉ chạy 1 batch;
  - fit phụ cf5 chạy 2 batch nhưng batch sau chỉ có 5 mẫu;
  - trên `audit80` (n = 37), fit phụ cf5 chỉ còn 1 batch.

  Như vậy fit phụ khác fit chính cả về số bước tối ưu, không chỉ về dữ liệu. Ở S3 (n = 22), mọi biến thể đều 1 batch và b nhất quán giữa hai quỹ đạo. Điều này ủng hộ giải thích trên. Kết quả cross-fit ở CREMA S1/S2 vì thế lẫn hai hiệu ứng.
- Tập fresh ở CREMA chỉ có 4–9 mẫu mỗi client, nên "sự thật" từ fresh rất nhiễu. Spearman với fresh cũng thấp ở MELD (≈ 0,45) vì cùng lý do.
- Ở ngữ cảnh chỉ có một khối kênh, share_common = 1 và phần dư bằng 0 theo cấu trúc: hai ước lượng chỉ khác nhau qua loss của mô hình own. Bảng `bias_decomposition.csv` tách ngữ cảnh single và multi.

#### E14b–d: kết quả cuối (Brier test, own, sau trộn Local; `results_e14/{b,c,d}`)

| Phương pháp | Nguồn U cho gate | CREMA S1 | S2 | S3 | MELD F | MELD I |
|---|---|---:|---:|---:|---:|---:|
| local (= `never`) | — | 0,312 | 0,406 | 0,288 | 0,755 | 0,781 |
| fedmsplit | — | **0,278** | **0,377** | 0,280 | 0,721 | 0,768 |
| **always** (= Raw E13) | — | 0,333 | 0,399 | 0,280 | **0,564** | **0,658** |
| self | không dùng donor | 0,321 | 0,400 | 0,283 | 0,671 | 0,748 |
| hard_train | max U_train > 0 | 0,316 | 0,403 | 0,281 | 0,745 | 0,777 |
| hard_cf2 | max U_cf2 > 0 | 0,331 | 0,403 | 0,282 | 0,650 | 0,707 |
| hard_cf5 | max U_cf5 > 0 | 0,335 | 0,399 | 0,281 | 0,652 | 0,708 |
| hard_previous | U của vòng trước | 0,332 | 0,408 | 0,281 | 0,631 | 0,696 |
| agg_block | U của hành động thật, outer 2-fold | 0,330 | 0,400 | 0,281 | 0,660 | 0,700 |
| agg_joint | như trên, thay chung | 0,321 | 0,400 | 0,283 | 0,614 | 0,689 |
| best_oof | donor tốt nhất out-of-fold | 0,320 | 0,402 | **0,279** | 0,692 | 0,729 |
| corr_k1 / k3 / k5 | train − b̂ từ 1/3/5 donor mốc | 0,328–0,330 | 0,401–0,404 | 0,280–0,281 | 0,658–0,664 | 0,709 |
| agg_lcb_κ, κ = 0,5 → 2,58 | U − κ·SE > 0 | 0,325 → 0,310 | 0,400–0,402 | 0,282–0,287 | 0,676 → 0,717 | 0,710 → 0,747 |
| agg_lcb_sel | κ chọn cross-client | 0,330 | 0,400 | 0,281 | 0,660 | 0,700 |

**Harm** (tỉ lệ client bị hại so với Local, sau trộn). Ở CREMA, gate càng chặt thì Harm càng giảm. Ở S1:
- always 0,037;
- hard_train 0,011;
- agg_lcb_2.58 0,006;
- fedmsplit 0,003.

Ở MELD, Harm của mọi phương pháp ≤ 0,0015, nên không có gì để gate cải thiện.

**Contrast chính** (Δ Brier, sau trộn; MELD có 50 client, 6 cụm, p exact):

| Family | Contrast | CREMA S1 | S2 | S3 | MELD F | MELD I |
|---|---|---|---|---|---|---|
| B | hard_cf2 − hard_train | +0,015 [0,007; 0,023], p_holm 0,002 | −0,001 | +0,001 | −0,095 [−0,103; −0,087], p 0,031, p_holm 0,28 | −0,071, p_holm 0,28 |
| B | hard_cf2 − always | −0,002 | +0,003 | +0,001 | +0,086 [0,073; 0,100], p_holm 0,28 | +0,049, p_holm 0,28 |
| B_sec | never − always | −0,022, p_holm 0,065 | +0,007 | +0,008 | +0,191 | +0,122 |
| C | agg_block − always | −0,004 | 0,000 | +0,001 | +0,095, p_holm 0,16 | +0,042, p_holm 0,16 |
| C_mech | agg_block − best_oof | +0,010, p_holm 0,031 | −0,003 | +0,002 | −0,032 | −0,029 |
| C_sec | agg_joint − agg_block | −0,009, p_holm 0,039 | 0,000 | +0,002 | −0,046 | −0,011 |
| D | corr_k5 − hard_train | +0,014, p_holm 0,012 | 0,000 | +0,001 | −0,087 | −0,068 |
| D | corr_k1 − hard_cf2 | −0,003 | −0,001 | −0,002 | +0,014 | +0,002 |

Bảng đủ, với n, CI, p và p_method, nằm trong `results_e14/{b,c,d}/contrasts.csv`. Các family `_U` là bản chưa trộn, và các contrast thiếu kênh (B_miss, C_miss) cùng nằm ở đó.

**Chọn κ (E14d).** κ được chọn cross-client 2-fold trên Brier validation đã trộn của fold còn lại, theo đăng ký trước. Cả 10 lượt chọn κ = 0, tức agg_lcb_sel ≡ agg_block, vì Brier validation tăng đơn điệu theo κ. Trên test ở CREMA thì ngược lại: κ = 2,58 tốt nhất ở S1 (0,310 so với 0,330). Đây là thêm một lần validation và test chỉ hai hướng ngược nhau (xem vấn đề 6, validation dùng hai lần). Mình **không** đổi κ theo test. Ở MELD F, fold 0 chỉ có 9 client vì phép chia crc32 theo speaker lệch.

**Hiệu chỉnh bằng donor mốc (E14d).** Trừ b̂ ước lượng từ 1, 3 hoặc 5 donor mốc làm RMSE ngoài mốc giảm từ 0,16 còn 0,026–0,032 trên quỹ đạo `always`. Quyết định mở/đóng của gate khớp cf2 ở 91–93% trường hợp, trong khi train chỉ khớp 38%. Cũng vì vậy, Brier cuối của corr_k ≈ hard_cf2: hiệu chỉnh tái tạo được cf2 với 1/2 chi phí forward, nhưng gate cf2 bản thân nó không tốt hơn `always`.

#### E14e: độ tin cậy và chi phí (`results_e14/e`)

**Độ tin cậy** của quyết định gate, đối chiếu với dấu của U trên fresh. Các con số này tính trên hàng audit của quỹ đạo `audit80`, không phải trên quỹ đạo đã gate.

| | CREMA S1/S2 | MELD |
|---|---|---|
| Fresh U > 0 | 82% số ngữ cảnh | 62–64% |
| hard_train | chấp nhận sai 14%, bỏ lỡ 60–69% | chấp nhận sai 16–20%, bỏ lỡ 61–63% (đóng gần hết) |
| hard_cf2 | chấp nhận sai 18%, bỏ lỡ 78–82% | chấp nhận sai 36%, bỏ lỡ 48–56% |

Ở CREMA S3, fresh chỉ có trung vị 4 mẫu, nên các tỉ lệ ở đó gần như ngẫu nhiên.

Không ước lượng nào phân biệt tốt được hành động có lợi và có hại ở mức từng ngữ cảnh.

**Chi phí** (cùng máy, 8 worker; `cost.csv`):
- hard_train, self, corr_k có chi phí forward gần bằng `always` (+0–7%).
- cf2, previous, agg_*, best_oof tốn gấp khoảng 2 lần forward và khoảng 2 lần CPU.
- cf5 tốn gấp 5 lần số fit phụ.

Số byte tải xuống như nhau ở mọi phương pháp, trừ `never`, vì gate quyết định sau khi đã tải pool.

**Gate đóng dần trên chính quỹ đạo của nó.** Trên quỹ đạo `always`, cf2 mở 87–92% khối ở MELD. Trên quỹ đạo hard_cf2, tỉ lệ mở giảm theo round:

| Round | 1 | 2–10 | 11–25 | 26–50 |
|---|---:|---:|---:|---:|
| MELD F | 0,87 | 0,66 | 0,45 | 0,29 |
| CREMA S1 | 1,00 | 0,85 | 0,50 | 0,31 |

Mỗi lần từ chối giữ mô hình gần Local, và lần chấm sau lại thực hiện trên trạng thái đã lệch đó. Ở MELD, nơi Local yếu hơn Raw 0,19, việc này cộng dồn thành khoảng cách lớn. Đây là quan sát mô tả; E14 không tách được cơ chế.

#### Quyết định (luật đã đăng ký trước, `results_e14/e/decision_rule.csv`)

Luật: sau khi trộn, ở trạng thái own, một gate được giữ nếu thỏa cả ba điều kiện:
1. ở CREMA, Harm thấp hơn `always` ít nhất 0,002 ở ít nhất 2/3 kịch bản;
2. ở CREMA, Brier không cao hơn `always` quá 0,002 ở kịch bản nào;
3. ở MELD F và I, Brier không cao hơn `always` quá 0,005.

**Không gate nào đạt.** Điều kiện 3 loại toàn bộ: kém hơn tối thiểu +0,050 (agg_joint), tối đa +0,191 (never). Ở CREMA, 10/18 phương án đạt điều kiện Harm, nhưng chỉ agg_block, agg_lcb_sel và hard_cf5 đạt điều kiện Brier, và cả ba lại không đạt điều kiện Harm. **Phương pháp giữ nguyên là Raw + sample_shrink**; E15–E19 dùng `always`.

**Kết luận E14**, tách theo ba thành phần:
1. **Chọn donor.** Lệch của utility train là lệch chung ở MELD, nên softmax trên train vẫn đúng thứ hạng. Ở CREMA, phần dư lớn và cross-fit lại bị nhiễu do số bước SGD. Không có bằng chứng nào cần đổi cách chấm trọng số donor của E12.
2. **Gate.**
   - Gate nhị phân, dù dùng U train, cross-fit, vòng trước, aggregate thật, LCB hay hiệu chỉnh bằng donor mốc, đều không tốt hơn nhận luôn.
   - Ở MELD, mọi gate kém hơn 0,04–0,19 Brier.
   - Ở CREMA, gate giảm Harm nhưng Brier chỉ ngang `always` (|Δ| ≤ 0,004, không có ý nghĩa sau Holm).
   - Kết quả âm này nhất quán với E12f: chấm U chính xác hơn không chuyển thành hành động tốt hơn.
3. **Trộn.** Bước trộn Local đã làm phần việc mà gate định làm. Trước khi trộn, gate cải thiện CREMA rõ rệt (always 0,384 so với agg_block 0,374 ở S1; 0,483 so với 0,435 ở S2). Sau khi trộn, khoảng cách gần như biến mất, vì α_s đã kéo client bị hại về Local.

**Giới hạn riêng của E14:**
- Cùng một validation dùng cho checkpoint, α và chọn κ.
- Fresh ở CREMA quá nhỏ.
- Quỹ đạo `audit80` bỏ 20% mẫu fitting, nên nó không phải quỹ đạo thật của phương pháp.
- Tất cả là dữ liệu phát triển: mọi khẳng định cần xác nhận trên cohort khác.

### 12i. E15: nhiệt độ thích ứng (`results_e15/`)

**Câu hỏi.** E12d–E14 dùng một T cố định cho mỗi kịch bản (T0: S1 0,001; S2/S3 0,0003; MELD F/I 0,03). E15 hỏi: chọn T theo cách khác, hoặc cho T thay đổi theo từng (client, trạng thái, khối kênh, vòng), có tốt hơn T0 không? Phương pháp nền vẫn là `always` của E14 (Raw + sample_shrink, không gate).

**Thiết kế (đăng ký trước trong `preregistration_e15.json`).**
- 6 family được xét giữ:
  - **T_scn:** T cố định chọn lại cho từng kịch bản.
  - **T_glob:** một T chung cho cả bộ dữ liệu.
  - **unc:** T = T0 + γ·√(mean SE²), với γ ∈ {0,25; 0,5; 1; 2; 5; 10}.
  - **ent:** T được tìm bằng chia đôi sao cho entropy chuẩn hoá của trọng số donor bằng h, với h ∈ {0,1; 0,25; 0,5; 0,75; 0,9}.
  - **mod:** nhân T của một kênh với ×0,1 hoặc ×10.
  - **ctx:** nhân T của khối có ngữ cảnh với ×0,1 hoặc ×10.
- **T_client** chọn T trên validation của chính client, nên chỉ để thăm dò, không được xét giữ.
- **Chọn cấu hình:** dùng cross-client 2-fold. Mỗi fold chọn cấu hình theo Brier validation (đã trộn, own) của fold còn lại; hoà thì chọn base. Cách này không chọn trên chính validation dùng cho checkpoint và α (vấn đề 6, 12).
- **Kiểm định:** contrast sel − base trên test, own, sau trộn, Holm trong family "E15" (30 test).
- **Luật giữ:** một family chỉ được giữ khi đạt cả hai điều kiện:
  1. Lợi ích validation ngoài fold tốt hơn base ở ≥ 3/5 kịch bản.
  2. Trên test, ΔBrier ≤ −0,002 ở ≥ 3/5 kịch bản và không kịch bản nào > +0,002.
  Nếu nhiều family đạt, chọn family có lợi ích validation trung bình lớn nhất.

**Kiểm tra (`checks.json`).**
- Đủ 695/695 job.
- Không có xác suất lỗi, không trùng mẫu giữa các split.
- base khớp bit-for-bit với E14 `always` (1865 hàng, max |Δ| = 0).
- Kích thước fold: CREMA 46/45 client, MELD 25/25 client.
- Kiểm tra Brier và contrast bằng tay đều khớp.

**Kết quả chính (Brier test, own, sau trộn; Δ = sel − base, âm là tốt hơn):**

| Family | CREMA S1 | CREMA S2 | CREMA S3 | MELD F | MELD I | Val. tốt hơn | Test ≤ −0,002 | Giữ |
|---|---|---|---|---|---|---|---|---|
| T_scn | 0 | −0,0037 | +0,0011 | 0 | 0 | 2/5 | 1 | không |
| T_glob | **−0,0096** (Holm 0,042) | −0,0028 | +0,0007 | 0 | 0 | 1/5 | 2 | không |
| unc | −0,0016 | −0,0041 | +0,0007 | −0,0013 | −0,0017 | 5/5 | 1 | không |
| **ent** | −0,0032 | **−0,0076** (Holm 0,046) | −0,0022 | 0 | 0 | 3/5 | 3 | **có** |
| mod | −0,0003 | −0,0002 | +0,0003 | −0,0015 | −0,0009 | 5/5 | 0 | không |
| ctx | 0 | 0 | 0 | 0 | 0 | 0/5 | 0 | không |
| T_client (thăm dò) | | | | | | 5/5 | 2 (2 kịch bản tệ hơn > +0,002) | không xét |

Brier tuyệt đối của base và sel_ent: S1 0,333 → 0,330; S2 0,399 → 0,392; S3 0,280 → 0,278. MELD giữ nguyên (F 0,564; I 0,658).

**Family ent được chọn.**
- **CREMA:** cả 6 lượt chọn đều lấy h = 0,25 (S1 cả hai fold, S3 fold 0) hoặc h = 0,5 (S2 cả hai fold, S3 fold 1).
- **MELD:** cả 4 lượt chọn đều giữ base (T0 = 0,03). Ở MELD, ent không đổi gì; mọi lợi ích nằm ở CREMA.
- **Ý nghĩa của h:**
  - h = 0,25 tương ứng T trung vị khoảng 0,006–0,015, tức khoảng 2 donor hiệu dụng.
  - h = 0,5 tương ứng T khoảng 0,01–0,04, tức khoảng 4–5 donor hiệu dụng.
  - Vì vậy, thực chất ent nới T0 ở CREMA (vốn gần Top1) lên trộn vài donor, và giữ entropy ổn định qua các vòng.
- **Fallback:** lỗi chia đôi ('below') rất hiếm, khoảng 0–0,02% số lần tính.

**Đọc kết quả thận trọng.**
1. **Hiệu ứng nhỏ.** Chỉ CREMA S2 có ý nghĩa sau Holm. S3 vừa chạm ngưỡng (−0,00217 so với ngưỡng −0,002). ent đạt luật đúng ở mức tối thiểu 3/5, và cả 3 kịch bản đều thuộc CREMA.
2. **Lợi ích chỉ có sau khi trộn.** Trước trộn, ent kém hơn base ở CREMA S2 (+0,024) và S3 (+0,031), cả hai có ý nghĩa. Trộn nhiều donor hơn làm mô hình donor kém hơn khi đứng một mình, nhưng nó bổ sung cho Local tốt hơn sau bước trộn α. Vì vậy, lợi ích của T phụ thuộc vào bước trộn.
3. **Lợi ích rõ hơn khi mất kênh video.** CREMA miss_v: S1 −0,011, S2 −0,018, cả hai Holm 0,0066. T_glob và unc cũng cải thiện miss_v. Điều này khớp với E12: utility theo khối có ích nhất khi mất kênh.
4. **CREMA S1 vẫn kém Local.** sel_ent đạt 0,330, còn Local đạt 0,312. ent không sửa được vấn đề này. Ở S2 và S3, sel_ent tốt hơn Local (0,392 so với 0,406; 0,278 so với 0,288).
5. **Validation và test không cùng chiều ở T_glob.** T_glob cho mức giảm test lớn nhất có ý nghĩa ở S1 (−0,0096), nhưng validation ngoài fold lại chấm nó kém hơn base ở S1, nên nó không đạt điều kiện 1. Luật chọn theo validation, nên mình không đổi theo test.
6. **unc và mod nhất quán nhưng quá nhỏ.** Cả hai tốt hơn trên validation ở 5/5 kịch bản, nhưng mức giảm trên test chỉ 0,001–0,004, không đủ ngưỡng 0,002 ở 3 kịch bản.

**Quyết định.** Theo luật đăng ký trước, **giữ ent** (chọn h theo cross-client 2-fold). Kết quả thực tế: CREMA dùng h = 0,25–0,5, MELD giữ T0. Phương pháp từ E16 trở đi là Raw + sample_shrink + T theo ent. Cấu hình E14 `always` (T0) vẫn là đối chứng chính, vì lợi ích nhỏ và chỉ có ở CREMA.

**Giới hạn riêng của E15:**
- Fold chọn chỉ có 25 client ở MELD; validation mỗi client vẫn nhỏ.
- Ngưỡng 0,002 gần với độ lớn hiệu ứng thật, nên quyết định giữ nhạy với nhiễu (S3: −0,00217).
- Tất cả là dữ liệu phát triển; cần xác nhận lại ở E16–E19 và trên cohort khác.

### 12j. E16: khan hiếm nhãn (`results_e16/`)

**Câu hỏi.** Khi mỗi client chỉ có ít nhãn, phương pháp đã khoá ở E15 (Raw + sample_shrink + T theo ent, gọi là `sel_ent`) có hơn Local nhiều hơn so với khi đủ nhãn không? Lock của E15 có còn đúng khi ít nhãn không?

**Thiết kế (đăng ký trước trong `preregistration_e16.json`).**
- **Budget B** giới hạn tổng số nhãn mỗi client dùng, gồm cả fitting và validation.
  - Validation lấy nv = min(nv_full, max(1, round(0,2B))) mẫu đầu theo thứ tự validation của v2; fitting lấy B − nv mẫu đầu theo thứ tự fitting. Với B = 5, client có 4 nhãn fit và 1 nhãn validation.
  - Các tập lồng nhau theo budget. Test, client, mask kênh và chuẩn hoá đặc trưng (không giám sát) giữ nguyên. Budget áp cho mọi client, kể cả `_rest` ở MELD.
- **E16a:** B ∈ {5, 10, 20, 40} cho mọi client (600 job). Mức `full` dùng lại các lần chạy E13 (local, fedmsplit, yin) và E15 (base, ent); test xác nhận chúng giống hệt bit-for-bit một lần chạy budget `full`.
- **E16b:** mỗi seed hoán vị client; 50% nhận B ngẫu nhiên 5–10 (tier low), 30% nhận 20 (mid), 20% dùng full. Assignment lưu trong từng job (150 job).
- **Phương pháp:** local, fedmsplit, yin, base (T0, = E14 `always`), ent_h0.25, ent_h0.5. `sel_ent` chọn h ∈ {T0; 0,25; 0,5} theo cross-client 2-fold riêng cho từng (kịch bản, budget). FedAvg, Ours và raw_ns không chạy để tiết kiệm thời gian.
- **Kết quả đo:** Brier test, own, sau trộn sample_shrink với Local của **cùng budget**.
- **H1 (chính, family E16_diff, 10 test):** gain = sel_ent − Local theo từng client. Scarcity làm tăng lợi ích nếu gain@5 − gain@full ≤ −0,01 và gain@10 − gain@full ≤ −0,01. Chiều ngược lại (cả hai ≥ +0,01) là scarcity làm giảm lợi ích. MELD chỉ đọc theo độ lớn và CI.
- **H2:** sel_ent − base > +0,002 ở một budget dưới full được tính là lock của E15 thất bại ở budget đó; chỉ báo cáo, không đổi phương pháp trong E16.

**Kiểm tra (`checks.json`, `tests/test_e16.py` ALL PASS).**
- Đủ 600/600 và 150/150 job; không xác suất lỗi; không trùng mẫu giữa các split.
- Số nhãn không vượt budget ở mọi client (45.000 hàng stage a, 11.250 hàng stage b).
- Tập nhãn lồng nhau và test giống hệt nhau qua các budget (1875 chuỗi client đủ budget).
- Đổi nhãn của mọi mẫu ngoài budget không làm thay đổi output (base, local), nên nhãn ngoài budget không bị dùng.
- Kiểm tra Brier và contrast bằng tay đều khớp.

**Kết quả chính (Brier test, own, sau trộn Local):**

| Kịch bản | Local 5 / 10 / 20 / 40 / full | sel_ent 5 / 10 / 20 / 40 / full | Yin 5 / full |
|---|---|---|---|
| CREMA S1 | 1,155 / 0,877 / 0,661 / 0,433 / 0,312 | 0,696 / 0,593 / 0,498 / 0,408 / 0,330 | 0,610 / 0,315 |
| CREMA S2 | 1,077 / 0,858 / 0,691 / 0,511 / 0,406 | 0,771 / 0,685 / 0,593 / 0,482 / 0,392 | 0,698 / 0,391 |
| CREMA S3 | 0,788 / 0,559 / 0,365 / 0,288 / 0,288 | 0,618 / 0,486 / 0,343 / 0,278 / 0,278 | 0,578 / 0,285 |
| MELD F | 0,981 / 0,902 / 0,845 / 0,803 / 0,755 | 0,807 / 0,721 / 0,674 / 0,620 / 0,564 | 0,765 / 0,576 |
| MELD I | 0,939 / 0,888 / 0,848 / 0,819 / 0,780 | 0,839 / 0,816 / 0,762 / 0,716 / 0,658 | 0,816 / 0,661 |

CREMA S3 có ít hơn 40 nhãn mỗi client, nên B = 40 trùng với full.

**H1: gain sel_ent − Local theo budget (âm là tốt hơn Local), và hiệu gain@B − gain@full:**

| Kịch bản | gain 5 | gain 10 | gain 20 | gain 40 | gain full | 5 − full [CI] | 10 − full [CI] | H1 |
|---|---|---|---|---|---|---|---|---|
| CREMA S1 | −0,459 | −0,284 | −0,163 | −0,024 | +0,018 | **−0,477** [−0,505; −0,450] | **−0,302** [−0,324; −0,281] | tăng (Holm 0,001) |
| CREMA S2 | −0,306 | −0,173 | −0,098 | −0,029 | −0,014 | **−0,292** [−0,312; −0,273] | **−0,159** [−0,176; −0,143] | tăng (Holm 0,001) |
| CREMA S3 | −0,171 | −0,073 | −0,022 | −0,010 | −0,010 | **−0,161** [−0,182; −0,140] | **−0,063** [−0,075; −0,051] | tăng (Holm 0,001) |
| MELD F | −0,173 | −0,182 | −0,171 | −0,183 | −0,191 | +0,018 [−0,003; +0,038] | +0,009 [−0,008; +0,024] | không kết luận |
| MELD I | −0,100 | −0,072 | −0,087 | −0,103 | −0,122 | +0,022 [+0,008; +0,039] | +0,050 [+0,034; +0,064] | giảm (chỉ theo CI) |

**H2: lock của E15 khi ít nhãn (sel_ent − base).**
- **CREMA:** ent giúp nhiều hơn khi ít nhãn: S1 −0,146 / −0,120 / −0,088 / −0,023 ở B = 5/10/20/40 (so với −0,003 ở full), S2 −0,118 / −0,077 / −0,051 / −0,019, S3 −0,060 / −0,017 ở B = 5/10. Mọi ô này Holm 0,0025. Fold chọn h = 0,5 gần như ở mọi budget.
- **MELD F, B = 5: lock thất bại.** Cả hai fold chọn ent_h0.5 theo validation (1 nhãn mỗi client), nhưng test kém base +0,046 [+0,036; +0,056]. Ở B = 10–full, MELD F chọn lại T0.
- **MELD I:** B = 20/40 chọn h = 0,5 và tốt hơn base −0,023/−0,029; B = 5 gần như ngang (+0,001).

**Đọc kết quả thận trọng.**
1. **H1 đúng ở CREMA, nhưng phần lớn vì Local sụp đổ.** Local ở B = 5 có Brier 1,155 (S1) và 1,077 (S2), lớn hơn 1, tức kém hơn cả dự đoán đều (Brier của dự đoán đều luôn < 1). Ở B = 10, Local S1/S2 (0,877/0,858) vẫn kém hơn dự đoán đều 6 lớp (0,833). Phương pháp liên kết thắng vì Local quá khớp 4–8 mẫu, chưa phải vì nó đã tốt.
2. **Yin tốt hơn sel_ent khi ít nhãn.** Ở B = 5, Yin (cũng trộn Local) đạt 0,610/0,698/0,578 ở CREMA S1/S2/S3, so với 0,696/0,771/0,618 của sel_ent; ở MELD I 0,816 so với 0,839. Khoảng cách thu hẹp dần và gần như hết ở full. Phương pháp đã khoá không phải là phương pháp tốt nhất khi nhãn rất ít.
3. **FedMSplit gần như không giúp khi ít nhãn:** chỉ −0,004 đến −0,008 so với Local ở B = 5, vì nó vẫn dựa vào head riêng học từ chính các nhãn đó.
4. **MELD không theo H1.** Lợi ích so với Local gần như phẳng theo budget (F khoảng −0,17 đến −0,19). Ở MELD I, lợi ích còn nhỏ đi khi ít nhãn. MELD vốn đã có Local quá khớp ở full (E11), nên lợi ích liên kết có sẵn ở mọi budget. Với 6 cụm nhân vật, không contrast MELD nào có ý nghĩa sau Holm.
5. **Bước trộn quan trọng khi nhiều nhãn, ít quan trọng khi ít nhãn.** Trước trộn, sel_ent tốt hơn Local ở B = 5 (−0,46/−0,31/−0,15 ở CREMA), nhưng kém hơn ở full (+0,069/+0,100/+0,139, Holm 0,0025). Khi nhãn ít, α chọn trên 1–2 nhãn validation gần như không đổi kết quả.
6. **Mất video ở CREMA:** sel_ent tốt hơn Local ở mọi budget, mạnh nhất ở B = 5 (−0,285/−0,275/−0,091).
7. **E16b, quần thể trộn budget:**
   - Ở CREMA, client tier low được lợi lớn (−0,39/−0,25/−0,11; Holm 0,0015), tier mid lợi vừa (−0,17/−0,10/−0,01).
   - Client đủ nhãn ở CREMA S1 lại **bị hại**: +0,047 [+0,028; +0,066] (Holm 0,0015). S2 +0,013 và S3 −0,012 không có ý nghĩa. Donor ít nhãn kéo mô hình liên kết của client nhiều nhãn đi xuống, và bước trộn chỉ bù được một phần.
   - Ở MELD, mọi tier đều được lợi (F low −0,24, full −0,13; I low −0,15, full −0,08).
   - sel_ent tốt hơn base ở tier low và mid của CREMA (−0,026 đến −0,111; riêng S3 mid ngang), ngang ở tier full.
8. **Validation 1–2 nhãn rất nhiễu, đúng như dự kiến.** Early stopping, α và h ở B = 5–10 đều chọn trên 1–2 nhãn mỗi client. Lỗi lock ở MELD F B = 5 là một ví dụ.

**Quyết định.**
- H1 đạt ở cả ba kịch bản CREMA (Holm 0,001), không đạt ở MELD (F không kết luận, I theo chiều ngược). Kết luận "ít nhãn thì liên kết có lợi hơn" chỉ đúng khi Local ở full vốn không quá khớp (CREMA); và lợi ích chủ yếu đến từ việc Local sụp đổ.
- H2: lock của E15 giữ ở 4/5 kịch bản và còn mạnh hơn khi ít nhãn; thất bại ở MELD F B = 5. Theo đăng ký trước, E16 không đổi phương pháp. Phương pháp cho E17 trở đi vẫn là `sel_ent`, kèm `base` làm đối chứng.
- Yin ít nhãn tốt hơn `sel_ent` rõ rệt. Đây là tín hiệu cho E25 (ablation cuối): cần xem thành phần nào của Yin giúp khi ít nhãn.
- Client đủ nhãn ở CREMA S1 bị hại trong quần thể trộn budget. Đây là rủi ro cần đo lại ở E17 (lệch nhãn) và E20 (participation).

**Giới hạn riêng của E16:**
- Chỉ chạy local, fedmsplit, yin, base, ent; FedAvg, Ours, raw_ns chưa có ở budget thấp.
- h chỉ chọn trong {T0; 0,25; 0,5} (các giá trị E15 đã chọn), không mở lại lưới đầy đủ.
- Ở B = 5, validation chỉ có 1 nhãn mỗi client; mọi lựa chọn dựa trên validation đều rất nhiễu, theo thiết kế (không cấp thêm nhãn).
- Chuẩn hoá đặc trưng dùng toàn bộ đặc trưng fitting của v2 (không giám sát). Đây là dữ liệu không nhãn mà client thật có thể có, nhưng vẫn là thống kê gộp tập trung.
- Tất cả là dữ liệu phát triển.

### 12k. E17: lệch nhãn có kiểm soát (`results_e17/`)

**Câu hỏi.** Khi phân phối nhãn giữa các client lệch nhau nhiều hơn, (H1) utility theo ngữ cảnh kênh có giúp nhiều hơn không, và (H2) lợi ích liên kết so với Local thay đổi thế nào? (H3) Lock của E15 có còn đúng không?

**Thiết kế (đăng ký trước trong `preregistration_e17.json`).**
- **E17a (CREMA S1, S2; 350 job):** mỗi actor chỉ giữ K ∈ {6, 5, 4, 3, 2} lớp train.
  - Tập lớp C_K lồng nhau, lấy từ một hoán vị theo `rng(5000 + seed)`. Hoán vị được rút lại cho tới khi C_2 có ít nhất 2 mẫu fit và 1 mẫu validation.
  - Số nhãn mỗi client giữ cố định qua K (bằng số mẫu thuộc C_2, trung bình khoảng 19), nên chỉ thành phần lớp thay đổi.
  - Test giữ đủ 6 lớp. Vì vậy ở K = 2, client chỉ thấy 2/6 lớp của test khi huấn luyện.
- **E17b (CREMA S1, S2 và MELD F, I; 700 job):** tỉ lệ lớp mỗi client lấy theo Dirichlet δ ∈ {10, 1, 0,5, 0,3, 0,1} (`rng(6000 + seed)`). Budget là 20 nhãn ở CREMA và 40 nhãn ở MELD. Khi một lớp hết mẫu, xác suất được chuẩn hoá lại trên các lớp còn lại.
- **Phương pháp:** local, fedmsplit, yin, base (T0), raw_ns (tắt ngữ cảnh: dùng utility của trạng thái own cho mọi trạng thái), ent_h0.25, ent_h0.5. `sel_ent` chọn h cross-client 2-fold riêng cho từng (kịch bản, mức).
- **Dấu (riêng E17):** gain = Brier(tham chiếu) − Brier(ứng viên), **dương là ứng viên tốt hơn**.
  - fed_gain = Local − sel_ent (own).
  - ctx_gain = raw_ns − base, đo ở các trạng thái mất kênh.
- **Giả thuyết:**
  - H1: ctx_gain(lệch nhất) − ctx_gain(ít lệch nhất) ≥ +0,005 với Holm < 0,05 ở CREMA là "tăng"; ≤ −0,005 là "giảm".
  - H2: tương tự cho fed_gain với ngưỡng ±0,01.
  - H3: sel_ent − base > +0,002 ở một mức là lock thất bại ở mức đó.
  - MELD chỉ đọc theo độ lớn và CI.

**Kiểm tra (`checks.json`, `tests/test_e17.py` ALL PASS).**
- Đủ 350/350 và 700/700 job; không xác suất lỗi; không trùng mẫu giữa các split.
- Stage a: số nhãn giống nhau qua K; nhãn nằm trong C_K; ở K = 2 mọi client được đánh giá có đúng 2 lớp.
- Stage b: số nhãn không vượt budget. Test giống hệt nhau qua các mức.
- raw_ns trùng bit-for-bit với raw_ns của E12d; base ở mức full trùng với E15 fixed_T0.
- Kiểm tra Brier và contrast bằng tay đều khớp.

**Mức lệch thực tế (trung bình theo client):**
- Stage a, K = 6 → 2: entropy nhãn chuẩn hoá giảm 0,94 → 0,39; JSD so với phân phối gộp tăng 0,04 → 0,46.
- Stage b, δ = 10 → 0,1: entropy giảm 0,91 → 0,57 (CREMA) và 0,90 → 0,51 (MELD); số lớp thấy được giảm 5,8 → 3,3 (CREMA) và 6,7 → 3,9 (MELD).

**Kết quả chính (Brier test, own, sau trộn Local):**

| Kịch bản | Mức | Local | base (T0) | sel_ent | Yin | fed_gain [CI] |
|---|---|---|---|---|---|---|
| CREMA S1 | K6 / K4 / K2 | 0,669 / 0,838 / 1,302 | 0,592 / 0,691 / 1,132 | 0,504 / 0,574 / 1,132 | 0,485 / 0,538 / 1,115 | +0,165 / +0,264 / +0,170 |
| CREMA S1 | δ10 / δ0,5 / δ0,1 | 0,707 / 0,919 / 1,104 | 0,598 / 0,739 / 0,849 | 0,507 / 0,605 / 0,821 | 0,487 / 0,560 / 0,668 | +0,200 / +0,314 / +0,284 |
| CREMA S2 | K6 / K4 / K2 | 0,705 / 0,838 / 1,239 | 0,655 / 0,752 / 1,142 | 0,599 / 0,687 / 1,142 | 0,576 / 0,645 / 1,078 | +0,106 / +0,151 / +0,097 |
| CREMA S2 | δ10 / δ0,5 / δ0,1 | 0,726 / 0,912 / 1,059 | 0,662 / 0,797 / 0,914 | 0,604 / 0,716 / 0,861 | 0,580 / 0,659 / 0,773 | +0,123 / +0,197 / +0,198 |
| MELD F | δ10 / δ0,5 / δ0,1 | 0,873 / 0,927 / 0,953 | 0,718 / 0,767 / 0,821 | 0,718 / 0,779 / 0,825 | 0,701 / 0,736 / 0,784 | +0,154 / +0,149 / +0,128 |
| MELD I | δ10 / δ0,5 / δ0,1 | 0,872 / 0,922 / 0,934 | 0,808 / 0,851 / 0,864 | 0,793 / 0,828 / 0,858 | 0,766 / 0,798 / 0,830 | +0,079 / +0,094 / +0,076 |

Mọi fed_gain ở CREMA có Holm ≤ 0,002. MELD có CI không chứa 0 ở mọi mức, nhưng Holm 0,31 (6 cụm).

**H1: lệch nhãn làm utility theo ngữ cảnh kém đi, ngược với giả thuyết.**

| Kịch bản, trạng thái | ctx_gain ít lệch → lệch nhất | Hiệu [CI] | Holm | Kết luận |
|---|---|---|---|---|
| CREMA S1 miss_v, K6 → K2 | −0,003 → −0,021 | −0,018 [−0,024; −0,012] | 0,001 | giảm |
| CREMA S1 miss_v, δ10 → δ0,1 | −0,005 → −0,024 | −0,019 [−0,026; −0,012] | 0,001 | giảm |
| CREMA S2 miss_v, K6 → K2 | −0,003 → −0,010 | −0,007 [−0,015; +0,001] | 0,45 | không kết luận |
| CREMA S2 miss_v, δ10 → δ0,1 | −0,005 → −0,020 | −0,015 [−0,024; −0,006] | 0,023 | giảm |
| MELD F (4 trạng thái), δ10 → δ0,1 | ≈ 0 → −0,001 đến −0,004 | −0,001 đến −0,004, CI < 0 | 0,28–0,5 | không kết luận (dưới ngưỡng 0,005) |
| MELD I miss_t, δ10 → δ0,1 | −0,003 → −0,008 | −0,005 [−0,009; −0,003] | 0,28 | giảm (theo CI) |
| MELD I (3 trạng thái còn lại) | | −0,003 đến −0,004, CI chứa 0 | 0,75 | không kết luận |

- ctx_gain đã âm ngay ở mức ít lệch nhất (CREMA −0,003 đến −0,005). Nghĩa là với khoảng 20 nhãn mỗi client, utility riêng cho trạng thái mất kênh đã kém hơn utility của trạng thái own. Điều này khác 12c (đủ nhãn, ngữ cảnh giúp ở 9/11 ô).
- Khi lệch tăng, ctx_gain âm thêm 0,007–0,019 ở CREMA. Utility theo trạng thái được ước lượng trên ít mẫu hơn và thành phần lớp hẹp hơn, nên nhiễu hơn.

**H2: lệch nhãn làm tăng lợi ích liên kết theo Dirichlet ở CREMA, không đơn điệu theo K, giảm ở MELD F.**
- **CREMA, Dirichlet:** fed_gain δ0,1 − δ10 = +0,084 [+0,062; +0,108] (S1) và +0,075 [+0,060; +0,090] (S2), Holm 0,0006: **tăng**.
- **CREMA, K:** K2 − K6 = +0,005 (S1) và −0,009 (S2), không kết luận. fed_gain có dạng chữ U ngược, cao nhất ở K4 (+0,264/+0,151). Ở K = 2, cả Local và sel_ent đều có Brier trên 1,1 vì test có 4 lớp client chưa từng thấy.
- **MELD F:** δ0,1 − δ10 = −0,027 [−0,039; −0,013]: **giảm** theo CI (Holm 0,125). **MELD I:** −0,003, CI chứa 0: không kết luận.
- **Tương quan theo client (stage b, Spearman, p chưa hiệu chỉnh):** ở CREMA, client có entropy nhãn thấp hơn được lợi nhiều hơn (ρ = −0,37/−0,33 với H; +0,35/+0,32 với JSD). Ở MELD tương quan yếu hơn (JSD ρ = +0,20/+0,17).

**H3: lock của E15.**
- **CREMA:** lock giữ ở mọi mức. ent tốt hơn T0 từ −0,03 đến −0,13 khi lệch vừa (K3–K6, mọi δ; Holm 0,003). Ở K = 2, cả hai fold chọn T0 nên sel_ent = base.
- **MELD F:** **lock thất bại ở δ = 1; 0,5; 0,3; 0,1** (+0,004 đến +0,012, lớn nhất +0,0116 ở δ0,5). Fold 1 chọn h = 0,5 theo validation, nhưng test kém hơn T0. Ở δ = 10 cả hai fold chọn T0.
- **MELD I:** lock giữ; ent tốt hơn T0 −0,006 đến −0,023.
- Đây là lần thứ hai lock thất bại ở MELD F (lần đầu ở E16, B = 5). Theo đăng ký trước, E17 không đổi phương pháp.

**Các điểm khác.**
1. **Yin tốt hơn sel_ent ở mọi mức và mọi kịch bản** (sel_ent − Yin từ +0,016 đến +0,153; CREMA Holm ≤ 0,004 trừ S1 K2 Holm 0,15; MELD p chính xác 0,031 ở mọi ô). Khoảng cách lớn nhất khi lệch mạnh: CREMA S1 δ0,1 là 0,821 so với 0,668. Với khoảng 20 nhãn mỗi client, kết quả này lặp lại E16.
2. **FedMSplit chỉ hơn Local 0,007–0,034** ở CREMA và gần như ngang Local ở MELD, ở mọi mức lệch.
3. **Mất kênh:** sel_ent tốt hơn Local ở trạng thái mất kênh 0,09–0,22 ở CREMA (mất video, Holm ≤ 0,005) và 0,04–0,14 ở MELD.
4. **NTR và Harm** của sel_ent gần 0: NTR bằng 0 ở 27/30 ô, lớn nhất 0,088 (CREMA S2 K6); Harm không quá 0,003.

**Quyết định.**
- H1 bị bác theo chiều ngược: lệch nhãn làm utility theo ngữ cảnh kém đi (CREMA S1 cả hai cách tạo lệch, S2 theo Dirichlet). Ở chế độ khoảng 20 nhãn, raw_ns tốt hơn base ở mọi mức lệch. Utility theo ngữ cảnh chỉ nên dùng khi client có đủ nhãn (12c).
- H2: liên kết có lợi hơn khi lệch nhãn theo Dirichlet ở CREMA, nhưng không đơn điệu theo số lớp và giảm ở MELD F. Không có quy luật chung "lệch càng nhiều càng nên liên kết".
- H3: lock giữ ở CREMA và MELD I, thất bại ở MELD F khi lệch từ δ = 1. Phương pháp vẫn là `sel_ent`, kèm `base` làm đối chứng. Lỗi lặp lại ở MELD F (E16, E17) được ghi nhận cho E25.
- Yin vẫn tốt hơn `sel_ent` khi ít nhãn, kể cả khi lệch nhãn. Đây tiếp tục là tín hiệu cho ablation ở E25.

**Giới hạn riêng của E17:**
- Mọi mức đều ở chế độ ít nhãn (khoảng 19–20 nhãn ở CREMA, 40 ở MELD), nên hiệu ứng lệch nhãn bị lẫn với hiệu ứng khan hiếm nhãn của E16. Chưa có mức lệch nhãn với đủ nhãn.
- Test giữ đủ 6 lớp; ở K nhỏ, Brier phần lớn đo khả năng dự đoán lớp chưa từng thấy.
- Chưa đo lại rủi ro client nhiều nhãn bị hại (E16b), vì E17 không trộn budget.
- MELD chỉ có 6 cụm; không contrast MELD nào có ý nghĩa sau Holm.
- Tất cả là dữ liệu phát triển.

## 13. Giới hạn

- Head tuyến tính trên encoder đóng băng. Chưa fine-tune; chưa phát hiện mặt. Siêu tham số lấy từ pilot.
- Biết trạng thái là giả định thuận lợi. Nhiễu là nhiễu mô phỏng ở đặc trưng.
- Tái lập FedMSplit/Yin trên head tuyến tính, không phải ResNet-18 end-to-end như paper. Không có bandit, lập lịch không dây, latency.
- E04–E12c không hiệu chỉnh nhiều so sánh. Partial/full, các seed và các fold dùng chung người. Từ E12d trở đi dùng bootstrap và sign-flip gom cụm (MELD theo nhân vật), Holm trong từng family. E12d–E13 dùng p Monte Carlo (b+1)/(B+1); từ E14, khi số cụm G ≤ 12 dùng sign-flip chính xác p = b/2^G (liệt kê mọi vector dấu, đếm cả tie), G lớn hơn vẫn Monte Carlo.
- MELD chỉ có 6 cụm nhân vật, nên p nhỏ nhất đạt được là 2/2⁶ = 0,03125 với sign-flip chính xác (các bảng E12d–E13 đã công bố dùng Monte Carlo nên có p tối thiểu ≈ 0,028; bản tính lại chính xác nằm ở `results_exact/`, không đổi kết luận nào, mục 12h). Sau Holm, mọi contrast MELD từ E12d trở đi đều không thể có ý nghĩa; chỉ dựa vào độ lớn hiệu ứng và CI.
- Chuẩn hoá đặc trưng ở v1 dùng cả mẫu validation và kênh không quan sát được. Protocol v2 (E13) đã sửa; mức thay đổi Brier không quá 0,004.
- Validation vừa dùng cho early stopping vừa dùng để chọn giữa các phương án. E12f cho thấy cách này thiên vị phương án nhiễu nhất (holdout được chọn nhưng kém nhất trên test). Cần một tập inner-validation hoặc client dev riêng.
- E07 là định nghĩa của chúng tôi, không phải tái lập.
- E11/E12: validation mỗi client rất nhỏ (CREMA-D khoảng 12 clip, MELD 6–60 câu). Cùng một validation được dùng cho early stopping, chọn α và chọn T, nên các số liệu có thể hơi lạc quan cho các biến thể có nhiều siêu tham số. Trên CREMA-D, T tốt nhất của E12 nằm ở biên lưới; E12b cho thấy T = 0 (một donor) cho kết quả tương đương.
- E14: fit phụ của cross-fit ở CREMA S1/S2 chạy ít bước SGD hơn fit chính (batch 32 trên n ≈ 23–46), nên chênh lệch cf − train lẫn hiệu ứng tối ưu với hiệu ứng dữ liệu. Tập fresh ở CREMA chỉ 4–9 mẫu mỗi client. Chọn κ trên validation đi ngược với test ở CREMA (validation chọn κ = 0).
- E15: T được chọn cross-client 2-fold (fold MELD chỉ 25 client). Family ent được giữ ở mức tối thiểu của luật (3/5 kịch bản, S3 chỉ −0,00217 so với ngưỡng −0,002); lợi ích chỉ có ở CREMA và chỉ sau khi trộn Local.
- E16: ở budget 5–10, validation chỉ 1–2 nhãn mỗi client, nên early stopping, α và h rất nhiễu. Chưa chạy FedAvg, Ours, raw_ns ở budget thấp; h chỉ chọn trong {T0; 0,25; 0,5}.
- E17: mọi mức lệch đều ở chế độ ít nhãn (khoảng 20 nhãn ở CREMA, 40 ở MELD), nên lệch nhãn lẫn với khan hiếm nhãn. Test giữ đủ 6 lớp, nên ở K nhỏ Brier chủ yếu đo lớp chưa từng thấy. Chưa đo lại client nhiều nhãn bị hại.

## 14. Chạy lại

Trong WSL Ubuntu, venv `~/kltn-venv` (PyTorch 2.6.0+cu124), thư mục `MER_Full`:

| E | Lệnh | Kết quả |
|---|---|---|
| E04/E05 | `bash pipeline.sh` | `results/` |
| E06 | `bash pipeline_e06.sh`, `bash pipeline_e06s.sh`, `python analyze_e06.py results_e06` | `results_e06/`, `results_e06_sens/` |
| E07 | `python e07.py` | `results_e07/` |
| E08 | `bash pipeline_e08.sh`, `python analyze_e08.py` | `results_e08/` |
| E09 | `bash pipeline_e09.sh` | `results_e09/` |
| E10 | `bash pipeline_e10.sh` | `results_e10/` |
| E11 | `bash pipeline_e11.sh` (gồm `analyze_e11.py`) | `results_e11/` |
| E12 | `bash pipeline_e12_resume.sh`, `bash pipeline_e12_t001.sh`, `python analyze_e12.py` (cần `results_e11/`) | `results_e12/` |
| E12b | `bash pipeline_e12b.sh`, rồi `python analyze_e12.py` (phân tích chung với E12) | `results_e12/` |
| E12d–E13 | `bash pipeline_e12d_e13.sh` (test → E12d → E12e → E12f → E13; resume theo config hash; `NPROC` mặc định 8) | `results_e12d/full`, `results_e12e/full`, `results_e12f/full`, `results_e13/base`, `results_e13/mix` |
| E14a–e | `bash pipeline_e14.sh` (test → a → b → c → d → `analyze_e14 --stage all`; resume theo config hash). Tính lại p exact cho E12d–E13: `python -m experiments.recheck_exact` | `results_e14/{a,b,c,d,e}`, `results_e14/checks.json`, `results_exact/` |
| E15 | `bash pipeline_e15.sh` (test → a → b → c → d → `analyze_e15`; resume theo config hash) | `results_e15/{a,b,c,d}`, `results_e15/*.csv`, `results_e15/checks.json` |
| E16 | `bash pipeline_e16.sh` (test → a → b → `analyze_e16`; resume theo config hash; mức full dùng lại `results_e13/base` và `results_e15/{a,c}`) | `results_e16/{a,b}`, `results_e16/*.csv`, `results_e16/checks.json` |
| E17 | `bash pipeline_e17.sh` (test → a → b → `analyze_e17`; resume theo config hash) | `results_e17/{a,b}`, `results_e17/*.csv`, `results_e17/checks.json` |
| Test | `python -m tests.test_stats`, `test_e12d`, `test_e12e`, `test_e12f`, `test_e13`, `test_e14`, `test_e15`, `test_e16`, `test_e17` (thêm `--quick` để bỏ phần huấn luyện) | in PASS/FAIL |

`pipeline_e12_resume.sh` chạy mỗi (kịch bản, biến thể, T) thành một tiến trình và bỏ qua các tệp đã có. Muốn chạy lại hết thì xóa `results_e12/*.pkl` và thêm `S3`/`I` vào vòng lặp của script.
