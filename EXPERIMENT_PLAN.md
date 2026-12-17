# Kế hoạch thực nghiệm MER trong Personalized Federated Learning

**File đề xuất** `MER_Full/EXPERIMENT_PLAN.md` trong [phuvo05/KLTN](https://github.com/phuvo05/KLTN). Mốc đối chiếu là [REPORT_ALL.md sau E12c](https://github.com/phuvo05/KLTN/blob/4b9fd199c222179e4c3f040ed93ee2950583001e/MER_Full/REPORT_ALL.md). Tài liệu này mô tả công việc cần làm. Mọi tên module, cờ CLI và schema mới bên dưới là đề xuất triển khai.

## 1. Chỉ dẫn cho coding agent

Bắt đầu bằng E12d. Hoàn thành một thí nghiệm từ code đến kiểm thử, phân tích và báo cáo trước khi chuyển sang thí nghiệm phụ thuộc vào nó. Nếu người dùng giao riêng một E, giới hạn phạm vi theo yêu cầu đó. Nếu giao toàn bộ roadmap, tiếp tục theo thứ tự bên dưới. Khi thiếu dữ liệu, vẫn viết và chạy unit test, smoke test trên dữ liệu giả, ghi rõ phần bị chặn và làm tiếp phần độc lập. Không dùng số liệu giả trong bảng thực nghiệm thật.

| Thứ tự | Hạng mục | Điều kiện chuyển bước |
|---|---|---|
| 1 | E12d → E12e → E12f | Xác định đối chứng, donor pool, cách đo utility và các điểm gây nhiễu |
| 2 | Protocol v2 → E13 | Chia dữ liệu đúng, chạy lại baseline chính, kiểm tra prediction cache |
| 3 | E14 → E15 | Gate và nhiệt độ được đánh giá riêng. E15 phụ thuộc kết quả E12d |
| 4 | E16 → E17 → E18 → E19 | Đo riêng ảnh hưởng của ít nhãn, lệch nhãn, nhiễu và mất kênh |
| 5 | E20 → E21 → E22 → E23 | Đánh giá participation, chi phí, client mới và forgetting |
| 6 | E24 → E25 → E26 | So sánh baseline, ablation cuối và kiểm chứng trên dữ liệu mới |

Ưu tiên P0 cho E12d–E13, E16–E18, E24–E25. E23 là P2. Các E còn lại là P1. Khi giới hạn tài nguyên, chạy pilot trước và ghi lại phần ma trận còn thiếu.

### Khởi động mỗi phiên

Từ thư mục gốc repo, đọc `AGENTS.md` nếu có và kiểm tra trạng thái hiện tại.

```bash
git status --short
git rev-parse HEAD
cd MER_Full
if [ -f "$HOME/kltn-venv/bin/activate" ]; then source "$HOME/kltn-venv/bin/activate"; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python --version
python -m pip check
python e12.py --help
python test_raw_ns.py
```

1. Đọc `REPORT_ALL.md`, `REPORT_SHORT.md`, `e06.py`, `e10.py`, `e11.py`, `e12.py`, `analyze_e11.py`, `analyze_e12.py` và `run_raw_ns_parallel.sh`. Nếu HEAD đã có thí nghiệm mới, đối chiếu code, kết quả và checklist trước khi tạo module.
2. Kiểm tra đường dẫn thực tế của `crema_full_emb.npz`, `KLTN_DATA`, `meld_emb.npz` và `results_e11/{crema_S1,crema_S2,crema_S3,meld_F,meld_I}.pkl`. Chỉ đọc pickle đáng tin cậy. Xác nhận đủ seed, split, nhãn và thứ tự mẫu trước khi tái sử dụng.
3. Không ghi đè kết quả E04–E12c hoặc sửa thay đổi chưa commit của người dùng. Không tự push, thuê máy, đăng dữ liệu hay tải dữ liệu có điều kiện truy cập nếu chưa được phép.
4. Ghi commit, môi trường, hash dữ liệu và cấu hình cho từng run. Kiểm tra tài nguyên bằng một job ngắn trước khi chạy song song. Không hardcode đường dẫn WSL vào logic thí nghiệm.
5. Nếu thiếu CSV E12c, tìm `raw_ns_check.*/results_e12/` trong máy làm việc. Không kết luận đã tái lập E12c chỉ từ bảng Markdown.

### Bối cảnh cần giữ nguyên

- CREMA-D có 91 actor, 6 lớp, audio và video. S1 đủ kênh, S2 hỗn hợp AV/A/V, S3 thêm giới hạn ba lớp mỗi client trên cả train và test theo protocol cũ.
- MELD có 50 client được chấm theo speaker × season, 7 lớp, text/audio/video. F đủ ba kênh, I có tập con kênh khác rỗng. Giữ đúng cách xử lý nhóm `_rest` của code gốc. Chỉ chấm các client đủ điều kiện ở từng trạng thái.
- E12c báo cáo `raw` giảm Brier so với `raw_ns` ở 9/11 ô thiếu kênh và 7/11 ô có p < 0,05 trước hiệu chỉnh. Đây là mốc lịch sử. Không dùng số ô thắng làm điều kiện để code được coi là đúng.
- E12c mạnh nhất tại CREMA S3 mất video. Trên MELD, mất audio và chỉ còn text cho tín hiệu rõ hơn mất text. Chưa thể quy toàn bộ chênh lệch với Yin cho context.
- RQ chính gồm chọn donor nào theo kênh và trạng thái, khi nào giữ local, hiệu quả dưới ít nhãn/nhiễu/thiếu kênh và chi phí cộng tác.

## 2. Giao thức và thiết kế code

### Protocol v1 và v2

| Thành phần | Quy ước |
|---|---|
| Training mặc định | 50 rounds, 2 local epochs, SGD lr 0.035, batch 32, EMA β = 0.7, participation 100%, 5 seed theo repo |
| Backbone | Giữ frozen embeddings và classifier hiện tại. Giữ modality dropout và quy tắc khởi tạo của repo |
| v1 | E12d–f dùng lại cách chia, normalization, local training và early stopping E12c để đối chiếu. Ghi rõ giới hạn của v1 |
| v2 | Tạo mask và split trước khi fit statistics. Chỉ dùng fitting samples và kênh thực sự quan sát được. Giữ test cố định. Lưu nguồn của mọi statistic dùng chung |
| Validation | Mặc định giữ riêng 20% local train. Chọn checkpoint theo minimum validation Brier ở own. Chọn T trên validation theo dataset, scenario và variant như E12, trừ các đối chứng yêu cầu chung T |
| Ít nhãn | Mọi nhãn dùng cho fitting, utility, tuning và validation đều tính vào budget. Nếu validation quá nhỏ, dùng lịch round và hyperparameter đã khóa từ development clients hoặc cross-fitting trong budget |
| Chuyển v2 | Chạy lại Local, FedAvg, FedMSplit, Yin, Ours, raw, raw_ns và raw+Local_s trên cùng split v2. Không trộn kết quả v1/v2 trong một contrast |

Xác nhận trong code hệ số β nhân mô hình nào. Giữ nguyên chiều EMA, khởi tạo round đầu và luồng train từ `own`. Nếu cần tách module, so sánh bản cũ và bản mới trên cùng fixture trước khi refactor tiếp.

### Hợp đồng tính utility

Với client i, donor j, khối m thuộc trạng thái s, tính loss trên cùng mẫu và cùng mask. Giữ nguyên các block khác của i.

- `Brier(p,y) = sum_c (p[c] - onehot(y)[c])²`. Không chia cho số lớp.
- `delta[k] = Brier(own[k],y[k]) - Brier(replace_m[k],y[k])`.
- `U = mean(delta)`, `sigma² = var(delta, ddof=1)/n`. Đây là ước lượng phương sai mẫu ghép cặp có điều kiện trên model. Với n < 2, đánh dấu thiếu ước lượng và dùng fallback đã định trước.
- `raw` dùng softmax(U/T) theo donor hợp lệ với từng m,s. `raw_ns` dùng trọng số own cho các trạng thái con. Không co EB ở hai biến thể này. Self mặc định bị loại. Nếu đưa self vào, utility của self bằng 0 và donor khác có thể tốt hơn.
- Giữ giới hạn 500 mẫu fitting như E12 cho đối chiếu v1. Dùng cùng tập mẫu cho mọi donor trong một phép đối chiếu. Nếu pool rỗng, giữ local block, ghi cờ fallback.
- `p_mix = α p_local + (1−α) p_fed`. `α_s = (n_val α_c + 20 α_g)/(n_val + 20)` là baseline E11. Giữ cả kết quả trước và sau mixing.

### Tổ chức triển khai

Tận dụng hàm sẵn có. Chỉ trích xuất phần dùng chung khi cần. Đề xuất `core/` cho utility, aggregation, personalization, protocol, metrics, statistics và `experiments/` cho entrypoint từng E. Giữ nguyên khả năng gọi script cũ. Mỗi E có cấu hình, runner, analyzer, test và lệnh tái lập.

CLI mục tiêu cho E12d sau khi agent implement, chạy trong `MER_Full/`

```bash
python -m experiments.e12d_temperature --dataset crema --scenario S1 --protocol v1 --seeds 1 --rounds 3 --temps 0,.003,inf --smoke --out results_e12d/smoke
python -m experiments.e12d_temperature --dataset all --scenario all --protocol v1 --seeds 5 --rounds 50 --resume --out results_e12d/full
```

`all` mở rộng đúng 5 cặp hợp lệ. Seed của split, mask và thứ tự minibatch phải độc lập với thứ tự job. Tách RNG của corruption và sampling donor khỏi RNG training. Resume chỉ dùng job có manifest khớp và file hoàn chỉnh. Ghi file tạm rồi đổi tên nguyên tử. Chặn duplicate key khi merge.

## 3. Sprint đầu tiên

### E12d — Temperature sweep và Uniform

**Câu hỏi.** Utility weighting có tốt hơn Uniform khi pool, self, EMA và local training giống nhau?

1. Tạo `experiments/e12d_temperature.py`. Dùng grid `[0, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, inf]` cho CREMA S1/S2/S3 và MELD F/I. Parse `inf` tường minh, lưu chuỗi `"inf"` trong JSON. T âm và NaN phải bị từ chối.
2. Chạy `raw` và `raw_ns`. T = 0 là Top1, T = ∞ là Uniform. Giữ cách xử lý tie của E12 khi tái lập v1, ghi rõ thứ tự donor. Với T hữu hạn dương, trừ max trước exp. Không đếm Top1 và Uniform hai lần như phương pháp độc lập.
3. Kiểm thử cả hai nhánh ở ∞ trước khi tái sử dụng kết quả Uniform. Nếu trùng nhau, ma trận đầy đủ có 5 × (9 × 2 + 1) × 5 = 475 tổ hợp scenario–variant/T–seed, trước khi trừ cache. Nếu không trùng, điều tra pool và state update.
4. So sánh chính là `raw` chọn T hữu hạn trên validation với Uniform. Báo cáo riêng phương án chọn trên toàn grid gồm 0 và ∞. So `raw` với `raw_ns` bằng cùng T đã khóa trên own. Quy định tie-break trước khi chạy. Không dùng test để chọn T.
5. Ghi `N_eff = 1 / sum(w²)` và `H = −sum(w log w)/log(K)` với 0 log 0 = 0. K = 1 cho H = 0. K = 0 để NA và báo cáo tỷ lệ fallback. Xuất theo client, modality, state và round.

**Test bắt buộc**

- [ ] Tổng w bằng 1, không âm, hữu hạn khi có donor. Kiểm tra utility bằng nhau, cực trị, một donor, pool rỗng, self và block thiếu.
- [ ] Với cùng seed và T, `raw` và `raw_ns` trùng own trước và sau mixing. Dùng dung sai theo dtype, ví dụ atol 1e−6 cho float32.
- [ ] Ở ∞ và cùng pool, mọi state trùng nhau. Uniform có N_eff = K. Top1 duy nhất có N_eff = 1.
- [ ] Thay nhãn test không làm đổi T, α hoặc checkpoint. Chạy lại với resume không nhân đôi dòng.
- [ ] Bổ sung `temperature_curve.csv`, `tsel.csv`, `effective_donors.csv` và `entropy.csv`. Lưu toàn grid validation, đánh dấu T được chọn.

**Quyết định.** Nếu validation liên tục chọn Uniform, giữ Uniform làm baseline chính ở scenario đó. Nếu T thay đổi và utility có lợi, tiếp tục E15. Khi CI còn rộng, ghi chưa đủ bằng chứng. Không suy ra tương đương từ p > 0,05.

### E12e — Kiểm soát donor pool

- Tạo `experiments/e12e_factorial.py`. Chạy 16 cấu hình `self ∈ {include, exclude} × pool ∈ {full, block} × weighting ∈ {top5_equal, softmax} × context ∈ {on, off}`.
- Dùng cùng block replacement utility. Full yêu cầu donor có tất cả kênh own của recipient, block chỉ yêu cầu có m. Cố định pool qua các trạng thái trong mỗi so sánh context để không trộn tác động của pool với scoring. Nếu làm thêm full theo s, tách thành nhánh phụ.
- Top5 lấy min(5,K), thứ tự tie ổn định. Softmax dùng chung T hữu hạn dương chọn bằng validation E12d. Nếu cấu hình tốt nhất thuộc biên, ghi thêm kết quả biên riêng.
- Kiểm tra 16 cấu hình duy nhất, self utility = 0, không có donor trái mask. Giữ Ours nguyên bản làm reference riêng.
- Xuất `factorial.csv` cùng paired effect của từng factor khi giữ ba factor khác cố định. Ưu tiên interaction context × pool và context × weighting. Báo cáo cả độ phủ donor và tỷ lệ fallback.

### E12f — Độ tin cậy của utility

- Tạo `experiments/e12f_crossfit.py`. So `train`, `holdout` giữ 20% fitting để chấm donor, `crossfit2`, `crossfit5` khi đủ mẫu và `previous` dùng checkpoint trước local update. Không dùng validation early stopping để chấm donor.
- Cross-fit từng round từ cùng checkpoint đầu round. Với fold k, chỉ local fit trên phần bù rồi chấm donor trên fold k. Dùng cùng snapshot donor. Gộp delta từng mẫu thay vì trung bình không trọng số giữa fold. Local upload chính thức fit trên toàn fitting set cho mọi nhánh có thể so sánh.
- Xác minh mỗi mẫu ngoài fold được chấm đúng một lần, log n và chi phí fit thêm. Nếu checkpoint vòng trước đã học mẫu đó, gọi đây là cross-fitting trong round và nêu hạn chế phụ thuộc lịch sử.
- Đo mean/variance U, tỷ lệ U dương, top-k overlap, Brier sau aggregate, runtime. Chỉ đo Spearman với utility độc lập khi có bộ audit đã tách và cấu hình đã khóa. Không dùng test để chọn estimator.
- Giữ cách đơn giản nếu phương án đắt hơn chưa chứng minh lợi ích. Lưu `utility_reliability.csv` và `fold_audit.csv`.

## 4. Phát triển phương pháp trên protocol v2

### E13 — Adaptive Local–Federated Mixing

**Mục tiêu.** Kiểm tra liệu mức khác biệt giữa prediction local và federated có giúp chọn α tốt hơn chỉ dùng số mẫu validation.

- Tạo `experiments/e13_mixing.py`. Nếu cache đã có prediction local và federated trên validation/test cùng sample ID, split, protocol và checkpoint, chỉ chạy post-processing. Nếu thiếu thì bổ sung exporter rồi chạy lại phần cần thiết.
- So `fed_only`, `local_only`, `fixed_0.5`, `global`, `client_grid`, `sample_shrink`, `closed_form`, `ridge`, `ridge_state`. So sánh chính là ridge với sample_shrink trên cùng base model.
- Với d = p_local − p_fed và y one-hot, tối thiểu hóa tổng Brier cộng λ(α−α_g)². Tính trên validation. Giữ cùng quy ước tổng loss khi quét λ.

```python
import numpy as np

def adaptive_alpha(p_local, p_fed, y_onehot, alpha_global, lam):
    if lam < 0 or not 0 <= alpha_global <= 1:
        raise ValueError("Invalid lambda or prior")
    d = np.asarray(p_local, dtype=float) - np.asarray(p_fed, dtype=float)
    info = np.sum(d ** 2)
    if info + lam < 1e-12:
        return float(alpha_global)
    num = np.sum(d * (y_onehot - p_fed)) + lam * alpha_global
    return float(np.clip(num / (info + lam), 0.0, 1.0))
```

- Grid λ = `[0, .01, .03, .1, .3, 1, 3, 10, 30, 100]`. Chọn λ bằng inner validation hoặc development clients tách biệt. Với prior leave-one-client-out, loại mọi bản sao seed của client đích. Ghi rõ α_g theo sample hay client. So với cả α_s dùng cùng prior để cô lập tác động ridge.
- `ridge_state` chỉ dùng mask mô phỏng hợp lệ trên validation. Thiếu dữ liệu trạng thái thì fallback về α own, sau đó α_g.
- Test nghiệm đóng so với brute-force grid dày, d = 0, λ = 0, λ lớn, α bị chặn tại 0/1 và hoán vị sample ID. Xuất `alpha_by_client.csv` với n_val, info, prior, λ, α, Brier, NTR.

### E14 — Từ chối chuyển giao có hại

So `always`, `self` với utility 0, `hard` nhận khi max U > 0, `soft`, `lcb` và `crossfit_lcb`. Với soft gate dùng `g = sigmoid((max U − δ)/Tg)`, Tg > 0. Chọn δ và Tg trên validation trong grid nhỏ được lưu trước run. Với LCB nhận khi `max_j(U_j − κ sqrt(sigma²_j)) > 0`, κ thuộc `[0, .5, 1, 1.64, 1.96, 2.58]`. Đây là heuristic khi chọn giữa nhiều donor.

Trộn `(1−g) local_block + g donor_aggregate` trước EMA. Ghi rõ ảnh hưởng của EMA cũ khi g = 0. Test tất cả U âm, biên 0, donor trống, g = 0/1 và variance thiếu. Xuất `gate.csv` với tỷ lệ từ chối, Brier, NTR, Harm trước và sau mixing. Kiểm tra gate không chỉ học cách luôn giữ local.

### E15 — Adaptive temperature

Chỉ mở rộng khi E12d tạo đủ động lực. So T cố định, theo dataset, modality, context, client, độ bất định và entropy mục tiêu. Dùng `T = T0 + γ sqrt(mean_j sigma²_j)` với γ thuộc `[0, .25, .5, 1, 2, 5, 10]`. Nếu n < 2 dùng pooled training variance hoặc T mặc định, log fallback. Giữ T0, pool và gate cố định trong đối chứng. Với entropy mục tiêu, tìm T bằng bisection trong khoảng đã khóa, báo cáo trường hợp không đạt do tie hoặc K ≤ 1. Test γ = 0 tái tạo baseline. Lưu `adaptive_temperature.csv`. Chỉ giữ thêm độ phức tạp nếu có lợi trên validation độc lập.

## 5. Kiểm chứng research gap

Mỗi E dưới đây giữ baseline tối thiểu gồm Local, FedAvg, FedMSplit, Yin, Ours, raw, raw_ns, raw+Local_s và phương pháp đã khóa từ development. Dùng cùng ID mẫu và mask cho mọi method trong một condition. Nếu pilot dùng ít method hơn, ghi rõ danh sách.

### E16 — Khan hiếm nhãn

- E16a chạy budget `5, 10, 20, 40, full` cho tất cả client. E16b phân nhóm 50% có 5–10 nhãn, 30% có 20 nhãn, 20% dùng full. Lưu assignment cho từng seed.
- Tạo tập con lồng nhau, giữ test cố định. Báo cáo cohort chung và n thực tế theo budget. Không lấy thêm nhãn cho validation, utility hoặc normalization có giám sát. Không dùng prior học từ nhãn ngoài budget của chính client.
- Kiểm thử union sample ID đã dùng không vượt budget. Xuất `scarcity_curve.csv`, Brier, NTR, worst-decile và khoảng tin cậy theo budget. Đối chiếu gain ở 5–10 nhãn với 40/full.

### E17 — Label heterogeneity có kiểm soát

- E17a trên CREMA-D giữ `6, 5, 4, 3, 2` lớp train mỗi actor. E17b dùng Dirichlet δ thuộc `[10, 1, .5, .3, .1]` để lấy mẫu trong từng actor/speaker. Giữ label budget khả thi, modality mask và test giống nhau giữa các mức.
- Không chuyển mẫu giữa người nói trong benchmark tự nhiên. Nếu thiếu lớp hoặc mẫu, ghi phân phối thực tế, mức không khả thi và cohort loại trừ. Không nhân bản mẫu để đủ budget.
- Xuất `heterogeneity.csv` gồm entropy nhãn, Jensen–Shannon divergence so với phân phối tham chiếu train cố định, class coverage và `gain = Brier(raw_ns) − Brier(raw)`. Dùng chênh lệch gain ghép cặp giữa các mức để kiểm tra giả thuyết S3. Phân biệt với S3 cũ có đổi cả test.

### E18 — Nhiễu modality

- E18a thêm Gaussian noise vào feature đã chuẩn hóa với σ thuộc `[0, .1, .25, .5, 1, 2]`. Cùng noise draw cho mọi method, chỉ thay đổi một kênh mỗi lần.
- E18b khi có raw data, audio SNR `20, 10, 5, 0, −5 dB`, video blur/occlusion/brightness, text deletion/masking. Chốt mức độ từng corruption và seed trong config trước run. Cache embedding theo hash encoder, sample, corruption và severity.
- E18c chạy clean→clean, clean→noisy, noisy→noisy, mixed→noisy và client-specific. Tách nhánh biết chất lượng thật khỏi nhánh tự ước lượng. Không cho nhánh thứ hai đọc nhãn test hay severity thật.
- Test σ = 0 khớp clean. Xuất `noise_curve.csv` theo kênh, mức, state, Brier tuyệt đối và chênh lệch so với clean. Nếu chỉ có E18a, giới hạn kết luận ở feature noise.

### E19 — Mất kênh động

Dùng xác suất `[0, .1, .3, .5, .7, .9]`. Chạy missing cố định theo client, theo sample, theo round, ưu tiên mất kênh chính, theo chuỗi thời gian, full→missing và missing→full. MELD có TAV, TA, TV, AV, T, A, V. CREMA có AV, A, V.

Dùng mask khác rỗng và ghi tỷ lệ thực tế sau điều kiện này. Chỉ mô phỏng state là tập con của các kênh có dữ liệu thật. Với kênh chưa từng học, định nghĩa fallback từ training trước khi đánh giá. Không để model truy cập feature đã che. Xuất `missing_curve.csv` gồm Brier và `loss_missing − loss_full` trên cùng cohort đủ kênh. Kiểm thử rate 0 và mask chuyển trạng thái.

## 6. Đánh giá hệ thống và tổng quát hóa

### E20 — Partial participation

Quét tỷ lệ `[.1, .2, .5, .8, 1]`. Dùng lịch online giống nhau giữa các method. So active-only, cached, staleness decay với `w_new ∝ w exp(−ρ age)` rồi chuẩn hóa, và dropout giữa round. Quy định cách xử lý donor chưa từng online. Không đọc upload tương lai. So riêng ngân sách round cố định và tổng client update cố định. Test 100% active khớp baseline. Xuất `participation.csv`.

### E21 — Communication và scalability

Dùng `K = 10, 20, 40, 80` nếu dataset đủ client. Donor budget `1, 3, 5, 10, 20, all`, giới hạn theo pool hợp lệ. So full, random-K, similarity-K, previous-K và refresh-K. Preselection phải diễn ra trước bước tải toàn bộ block nếu muốn tuyên bố tiết kiệm download.

Ghi bytes upload/download cho model, candidate blocks, statistics, metadata và refresh, số utility evaluations, peak RAM, thời gian tường và Brier. Phân biệt lưu lượng mô phỏng với truyền mạng đo thực. Kiểm chứng byte count thủ công trên một fixture. Xuất `communication.csv` và đường Pareto Brier–bytes.

### E22 — Unseen clients

Chia 70/10/20 theo danh tính cho training/development/unseen. MELD group theo speaker qua mọi season, kiểm tra cả nhóm gộp. Test giao danh tính rỗng. Giữ support và query rời nhau. Quét `0, 1, 5, 10, 20` nhãn support. Zero-shot dùng global hoặc Uniform đã khóa. Không dùng utility có nhãn ở budget 0. So Global, Local khi khả thi, FedAvg+FT, FedRep-style, raw và proposed. Xuất `unseen.csv`, báo riêng existing và unseen.

### E23 — Continual personalization

Chạy 100 round với năm phase 20 round lần lượt đủ kênh, thiếu video, audio nhiễu, đổi phân phối nhãn, đủ kênh trở lại. Lưu loss của mọi context đã gặp trên probe set cố định, tách khỏi tuning. Tính `forgetting_k = L_final,k − min_{t≥start_k} L_t,k`. Báo cáo recovery rounds theo ngưỡng định trước, backward transfer và mean performance over time. Xuất `continual.csv`. Ghi rõ đây là chuỗi mô phỏng nếu dữ liệu không có timeline tự nhiên.

## 7. Benchmark cuối

### E24 — Baseline mạnh

So Local, Centralized tham chiếu nếu được phép, FedAvg, FedProx, Ditto, FedPer, FedRep, FedALA, FedMSplit, Yin, Ours, raw, raw_ns, CEB và phương pháp cuối. Cập nhật literature trước khi chốt danh sách. Ghi nguồn code, phần chuyển thể và tuning budget. Với head tuyến tính, chỉ đưa FedRep/FedPer vào khi có shared/private split hợp lý và đối chứng cùng kiến trúc. Không gọi bản head tuyến tính là tái lập end-to-end. Xuất `benchmark.csv`.

### E25 — Ablation cuối

Khóa cấu hình dựa trên development trước khi đánh giá. C là context, U là utility weighting, G là gate, A là adaptive mixing. Chạy Uniform, U, CU, CUG, CUA, CUGA, UGA và Uniform+G+A khi các component đó thực sự tồn tại. Với gate dùng U để quyết định nhận, ghi rõ Uniform chỉ áp dụng cho weighting. Không đếm biến thể trùng. Nếu thêm adaptive T, so với cùng model dùng fixed T. Xuất `ablation.csv` và bảng contrast bỏ từng component.

### E26 — Dataset ngoài

Nếu claim tập trung MER, ưu tiên IEMOCAP. Nếu claim rộng hơn MER, ưu tiên PAMAP2 hoặc UCI HAR, có thể cân nhắc CMU-MOSEI hoặc MMAct. Kiểm tra giấy phép, client identity, missing mask, task và split trước khi chạy. Dùng protocol khóa từ bộ phát triển, báo cáo riêng nếu cần tuning mới. Không gộp Brier thô giữa các task khác số lớp để xếp hạng. Xuất `external.csv`.

## 8. Báo cáo, thống kê và bàn giao

### Quy ước đánh giá

1. Primary metric là Brier, thấp hơn tốt hơn. Tính trung bình seed trong từng client đủ điều kiện trước, sau đó trung bình đều theo client. Với MELD I, ghi số seed hợp lệ mỗi client. Đối chiếu riêng mean client–seed của báo cáo cũ và sample-weighted mean nếu cần.
2. Secondary gồm accuracy, weighted F1, macro F1, ECE, mean Brier của 10% client tệ nhất, runtime và communication. Ghi rõ tập lớp, zero-division, ECE binning và cách làm tròn số client. Đề xuất 15 bin đều theo confidence và làm tròn lên cho worst decile.
3. `NTR = mean_i[loss_method,i > loss_local,i]`. `Harm = mean_i max(0, loss_method,i − loss_local,i)`. Dùng đúng cùng sample, seed, state và client cho hai vế. Báo cáo trước/sau mixing.
4. Chốt contrasts chính, family và chiều Δ trước khi xem test. Mặc định `Δ = Brier(candidate) − Brier(reference)`, âm tốt hơn. Riêng E17 dùng gain ngược dấu, ghi rõ tiêu đề. Ghép cặp theo seed và client trước khi tổng hợp. Không coi các seed lặp là client độc lập.
5. Bootstrap paired 95% CI và sign-flip hai phía với ít nhất 10.000 lần lấy mẫu, cố định RNG. Dùng `p = (b + 1)/(B + 1)` cho Monte Carlo. Nếu nhiều client cùng speaker, resample và đổi dấu theo cụm speaker. Báo cáo số client và số cụm, giới hạn phụ thuộc do cùng federation. Hiệu chỉnh Holm trong family đã định, giữ cả p gốc và p hiệu chỉnh.
6. Không chọn phương pháp, T, λ, checkpoint hay thứ tự công bố theo test. Các kết quả E12c đã xem là exploratory. Với claim xác nhận, ưu tiên cohort/dataset mới chưa dùng cho quyết định thiết kế. Ghi cả kết quả âm và bất định.

### Kết quả cần lưu

Mỗi thư mục `results_<E>/<run_id>/` cần có các file phù hợp sau. Dùng tên nhất quán và ghi vào manifest nếu một file không áp dụng.

| File | Nội dung tối thiểu |
|---|---|
| `config.json`, `manifest.json` | CLI, commit, protocol, package versions, hashes, seed, split, job dự kiến/hoàn tất, trạng thái |
| `predictions.npz` | ID giả danh, split và state, y, xác suất local/fed/mixture ở checkpoint được chọn. Để cục bộ |
| `per_client.csv` | dataset, scenario, method, seed, client_id, state, n_fit, n_val, n_test, best_round, T, α, Brier, accuracy, F1, ECE, NTR, N_eff |
| `per_round.csv`, `diagnostics.csv` | round, validation, gate, entropy, effective donors, fallback và thông số đặc thù E |
| `summary.csv`, `contrasts.csv` | cohort, n, mean, Δ, CI, p, p_holm, family, reference, quy tắc tổng hợp |
| `runtime.csv`, `report.md` | Tài nguyên, thời gian, giới hạn, lệnh tái lập, kết luận và bước tiếp |

Không commit raw data, prediction từng người, checkpoint lớn, đường dẫn cá nhân hoặc secret. Chỉ đưa các bảng tổng hợp phù hợp vào repo. Khi thiếu job, đánh dấu partial và liệt kê key thiếu. Không trộn smoke test với full run.

### Definition of done cho từng E

- [ ] Đã đọc code hiện tại, ghi rõ thay đổi so với kế hoạch và giữ nguyên các kết quả cũ.
- [ ] Unit test và smoke test pass. Có kiểm tra leakage, reproducibility, mask và resume thích hợp.
- [ ] Xác nhận đủ job dự kiến, không duplicate, xác suất hợp lệ, split không giao nhau. Nếu chưa đủ, chỉ đánh dấu partial.
- [ ] Kiểm tra độc lập ít nhất một phép tính Brier và một contrast từ prediction hoặc paired rows.
- [ ] Bảng chính có baseline, n, Δ, CI, p hiệu chỉnh, chi phí và kết quả bất lợi. Tách validation khỏi test.
- [ ] Cập nhật `REPORT_ALL.md`, `REPORT_SHORT.md` và bảng lệnh chạy lại. Giữ nội dung lịch sử, tránh trùng số mục 13–14 đang dùng cho giới hạn và tái lập. Có thể chuyển hai mục đó sang phụ lục và sửa liên kết nội bộ.
- [ ] Ghi trạng thái phiên trong bảng dưới, đường dẫn kết quả và lệnh tiếp tục. Chỉ dùng DONE khi có kết quả thật đã kiểm tra. Test kỹ thuật pass vẫn hợp lệ khi giả thuyết nghiên cứu bị bác bỏ.

### Nhật ký để agent tiếp quản

| E | Trạng thái ban đầu theo mốc E12c | Việc đầu tiên |
|---|---|---|
| E12c | REPORTED | Kiểm tra CSV gốc nếu có |
| E12d | TODO | Kiểm tra parser T, viết test Top1 và Uniform, chạy S1 smoke |
| E12e | TODO | Tạo và xác minh 16 cấu hình |
| E12f | TODO | Kiểm tra tính rời nhau của các fold |
| v2 và E13 | TODO | Kiểm tra split, normalization và prediction cache |
| E14–E26 | TODO | Tách thành từng dòng khi bắt đầu và ghi dependency thực tế |

#### Trạng thái hiện tại

Code tại commit `c698dd1`, chưa push. Toàn bộ chuỗi chạy bằng `bash MER_Full/pipeline_e12d_e13.sh`; script này resume được.

| E | Trạng thái | Code và test | Kết quả, lệnh chạy |
|---|---|---|---|
| E12c | DONE, đã đối chiếu CSV | `raw_ns_check.fqL4py/results_e12/` có đủ paired CSV | E12d tái lập giống hệt 19380/19380 bản ghi |
| E12d | DONE (475/475 job, REPORT_ALL 12d) | `experiments/e12d_temperature.py`, `analyze_e12d.py`, `core/weights.py`, `core/stats.py`; `tests/test_e12d.py` 42/42 PASS; vòng lặp tái lập `e12.run` chính xác | `results_e12d/full`, 475 job |
| E12e | DONE (320/320 job, REPORT_ALL 12e) | `experiments/e12e_factorial.py`, `analyze_e12e.py`; `tests/test_e12e.py` 15/15 PASS | `results_e12e/full`, 320 job; S1 và F chạy 8 cấu hình, 8 cấu hình còn lại là alias vì full ≡ block |
| E12f | DONE (125/125 job, REPORT_ALL 12f) | `experiments/e12f_crossfit.py`, `analyze_e12f.py`; `tests/test_e12f.py` 12/12 PASS | `results_e12f/full`, 125 job |
| v2 và E13 | DONE (175/175 job, REPORT_ALL 12g) | `core/protocol.py`, `experiments/e13_mixing.py`, `analyze_e13.py`, `core/mixing.py`; `tests/test_e13.py` 16/16 PASS | `results_e13/base` (175 job), `results_e13/mix` |

#### Kết quả chính (chạy xong ngày 2026-12-18, chưa push)

- **E12d:** T chọn trên validation là CREMA S1 0,001, S2/S3 0,0003, MELD 0,03. Ở CREMA, T này gần như Top1; ở MELD là trung bình mềm trên 12–28 donor. `raw_sel` tốt hơn Uniform −0,11 đến −0,19 ở CREMA khi chưa trộn Local. Sau khi trộn Local thì gần như ngang; ở S1, Uniform + Local còn tốt hơn +0,010.
- **E12e:** context bật luôn có lợi khi mất kênh; pool block tốt hơn full; self và weighting tương tác mạnh. Giữ cấu hình `raw`.
- **E12f:** U `train` lệch âm, nhưng thứ hạng donor giữ được nên kết quả cuối ngang crossfit5. Quy tắc chọn trên validation chọn holdout, trong khi holdout kém nhất trên test.
- **E13:** v2 đổi Brier không quá 0,004. Ridge không tốt hơn α_s; ridge_state kém hơn có ý nghĩa.

#### Vấn đề phương pháp phát hiện khi triển khai

1. **Chuẩn hoá ở v1 bị rò dữ liệu.** `e06.standardise` và `e10.setup` tính mean/std trên mọi mẫu không thuộc test của mọi client. Thống kê này gồm cả mẫu validation và cả đặc trưng của những kênh mà client không quan sát được. `core/protocol.py` (v2) chỉ dùng mẫu fitting của những client giữ kênh đó; test xác nhận phân hoạch trùng v1 đến từng chỉ số mẫu. Thống kê dùng chung vẫn được gộp tập trung giữa các client, chưa phải ước lượng liên kết.
2. **Utility `train` lệch in-sample.** Mô hình own được chấm trên chính dữ liệu vừa học, nên gần như mọi phép thay khối bằng của donor đều bị đánh giá là xấu đi. Trên smoke MELD I, U trung bình là −0,25 và chỉ 0,2% utility dương. Thứ hạng donor vẫn dùng được cho softmax, nhưng dấu của U thì không. Hệ quả là gate `max U > 0` ở E14 sẽ gần như luôn từ chối nếu dùng estimator này; E14 nên dùng utility cross-fit hoặc holdout.
3. **Cohort mất kênh đổi theo seed.** Ở S2, S3 và MELD I, tập kênh của client được bốc lại theo seed. Một client chỉ có trạng thái mất kênh ở những seed nó giữ đủ kênh, nên n của ô mất kênh là hợp các client qua các seed (ví dụ 84 thay vì 31 ở CREMA S2).
4. **p của E12c chưa gom cụm.** E12c lấy p sign-flip theo client, không gom theo speaker trên MELD, và không cộng 1. Các analyzer mới gom cụm theo speaker và dùng p = (b+1)/(B+1), nên CI trên MELD sẽ rộng hơn E12c.
5. **MELD chỉ có 6 cụm nhân vật.** p nhỏ nhất của bootstrap/sign-flip gom cụm là 0,028, nên sau Holm không contrast MELD nào có thể đạt ý nghĩa. Cần thêm dữ liệu hoặc một đơn vị độc lập khác.
6. **Validation bị dùng hai lần** (dừng sớm, rồi chọn phương án). Ở E12f, quy tắc chọn trên validation chọn holdout ở cả 5 ô dù holdout kém nhất trên test. Đây là winner's curse của checkpoint nhiễu. Các E sau cần inner-validation hoặc client dev riêng.
7. **Ở E12d, lưới T chạm biên.** Ở CREMA S2/S3, T = 0 tốt nhất trên validation, nhưng quy tắc buộc chọn T hữu hạn dương nhỏ nhất (0,0003).
8. **Thêm chính client vào pool là trộn Local ngầm** (E12e). Vì U của `train` lệch âm, chính client (U = 0) nhận 35% trọng số ở MELD F và 70% ở CREMA S2/S3.

### Mẫu cập nhật sau mỗi E

```markdown
### E… — Tên thí nghiệm

**Trạng thái** TODO / IMPLEMENTED / SMOKE_PASS / PARTIAL / BLOCKED / DONE
**Câu hỏi và đối chứng chính**
**Commit, protocol, seed, split và cấu hình**
**Lệnh chạy lại và đường dẫn kết quả**
**Số job đã hoàn thành trên tổng số dự kiến**
**Kiểm thử đã chạy và giới hạn**

| Scenario | State | Candidate | Reference | n | Δ Brier | CI 95% | p Holm |
|---|---|---|---|---:|---:|---|---:|

**Kết luận từ dữ liệu và phần còn chưa chắc chắn**
**Quyết định giữ, bỏ hoặc thử thêm**
**Lệnh tiếp theo hoặc blocker cụ thể**
```

