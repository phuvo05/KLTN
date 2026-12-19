# Kế hoạch thực nghiệm MER trong Personalized Federated Learning

**Bản bàn giao ngày 18/12/2026** · Đích trong repo là `docs/EXPERIMENT_PLAN.md` của [phuvo05/KLTN](https://github.com/phuvo05/KLTN). Kế thừa [kế hoạch ở commit 4438531](https://github.com/phuvo05/KLTN/blob/44385317cb7fd897192f19e3f95c4e9bea9a7652/EXPERIMENT_PLAN.md) và [báo cáo E13](https://github.com/phuvo05/KLTN/blob/44385317cb7fd897192f19e3f95c4e9bea9a7652/MER_Full/REPORT_ALL.md). Chạy code từ `MER_Full/`. Nếu HEAD mới hơn, giữ mọi cập nhật mới và hợp nhất các thay đổi thay vì thay thế mù.

**Lệnh giao việc mặc định** — Đọc mục 1, 2, E14a–E14e và mục 8. Bắt đầu E14a trên protocol v2. Triển khai, kiểm thử, chạy trên dữ liệu sẵn có, phân tích và cập nhật báo cáo cho từng stage. Chỉ chạy lại E12d–E13 khi cần đối chứng cụ thể. Kết thúc sprint sau E14e với quyết định có nên giữ gate và lệnh tiếp theo. E15–E26 là roadmap tiếp theo trừ khi được giao rõ.

## 1. Chỉ dẫn cho coding agent

Hoàn thành một thí nghiệm từ code đến kiểm thử, phân tích và báo cáo trước khi chuyển sang thí nghiệm phụ thuộc vào nó. Nếu người dùng giao riêng một E, giới hạn phạm vi theo yêu cầu đó. Nếu giao toàn bộ roadmap, tiếp tục theo thứ tự bên dưới. Khi thiếu dữ liệu, vẫn viết và chạy unit test, smoke test trên dữ liệu giả, ghi rõ phần bị chặn và làm tiếp phần độc lập. Không dùng số liệu giả trong bảng thực nghiệm thật.

| Thứ tự | Hạng mục | Điều kiện chuyển bước |
|---|---|---|
| Đã xong | E12d → E12e → E12f | Xác định đối chứng, donor pool, cách đo utility và các điểm gây nhiễu |
| Đã xong | Protocol v2 → E13 | Chia dữ liệu đúng, chạy lại baseline chính, kiểm tra prediction cache |
| Đã xong | E14a → E14b → E14c → E14d → E14e (DONE 2026-12-18, kết quả âm: không giữ gate) | Kiểm chứng bias, gate theo donor, gate theo aggregate, hiệu chỉnh và chi phí |
| Đã xong | E15 (DONE 2026-12-19, giữ ent: T theo entropy mục tiêu, lợi ích nhỏ, chỉ ở CREMA) | Đánh giá nhiệt độ riêng sau khi khóa phương án E14 |
| Đã xong | E16 (DONE 2026-12-19, H1 đạt ở CREMA, không ở MELD; Yin tốt hơn khi ít nhãn) | Đo ảnh hưởng của ít nhãn |
| Đã xong | E17 (DONE 2026-12-19, H1 bác theo chiều ngược: lệch nhãn làm ngữ cảnh kênh kém đi; lock thất bại ở MELD F) | Đo ảnh hưởng của lệch nhãn |
| Tiếp theo | E18 → E19 | Đo riêng ảnh hưởng của ít nhãn, lệch nhãn, nhiễu và mất kênh |
| 5 | E20 → E21 → E22 → E23 | Đánh giá participation, chi phí, client mới và forgetting |
| 6 | E24 → E25 → E26 | So sánh baseline, ablation cuối và kiểm chứng trên dữ liệu mới |

Ưu tiên P0 cho E14a–E14d, E16–E18, E24–E25. E23 là P2. Các E còn lại là P1. Khi giới hạn tài nguyên, chạy pilot trước và ghi lại phần ma trận còn thiếu.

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

## 3. Hồ sơ E12d–E12f đã hoàn thành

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

### E13 — Đã hoàn thành · Adaptive Local–Federated Mixing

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

### E14 — Khi nào nên nhận kiến thức từ donor?

**Mục tiêu chính.** Giảm tổn thất do chuyển giao trên CREMA-D mà vẫn bảo toàn lợi ích trên MELD. Phân biệt hai quyết định. Trọng số w chọn donor theo thứ hạng tương đối. Gate g quyết định nhận hay giữ block dựa trên lợi ích dự kiến của hành động thực tế.

#### Mốc đối chiếu trước khi sửa code

Bảng dưới lấy từ [summary.csv E13](https://github.com/phuvo05/KLTN/blob/44385317cb7fd897192f19e3f95c4e9bea9a7652/MER_Full/results_e13/mix/summary.csv), protocol v2, trạng thái own. Raw và FedMSplit cùng dùng `sample_shrink`. Brier và Harm càng thấp càng tốt.

| Scenario | n | Brier Raw | NTR Raw | Harm Raw | Brier FedMSplit |
|---|---:|---:|---:|---:|---:|
| CREMA S1 | 91 | 0.3334 | 64.84% | 0.0374 | 0.2784 |
| CREMA S2 | 91 | 0.3993 | 45.05% | 0.0110 | 0.3768 |
| CREMA S3 | 91 | 0.2804 | 46.15% | 0.0076 | 0.2801 |
| MELD F | 50 | 0.5642 | 0% | 0.0000 | 0.7205 |
| MELD I | 50 | 0.6581 | 2% | 0.0001 | 0.7680 |

Các mốc trên dùng để đối chiếu kết quả thăm dò. Không dùng test để chọn tham số. 

#### Chuẩn bị kỹ thuật

- Đọc `core/protocol.py`, `core/stats.py`, `core/weights.py`, `core/mixing.py`, `experiments/e12f_crossfit.py`, `experiments/e13_mixing.py` và hai analyzer tương ứng. Đối chiếu trước tiên với `results_e13/mix/checks.json` và `summary.csv`.
- Tạo module dùng chung `core/gating.py`, runner `experiments/e14.py`, analyzer `experiments/analyze_e14.py`, tests `tests/test_e14.py` và script `pipeline_e14.sh` nếu chưa có module tương đương. CLI đề xuất bên dưới cần được implement và kiểm tra bằng `--help`.
- Giữ v2, cùng 5 seed, 50 round, cùng subset/mask, block-compatible pool, self excluded, context on, β = 0.7 theo đúng chiều EMA trong E12. T cho S1/S2/S3/F/I lần lượt là 0.001/0.0003/0.0003/0.03/0.03. Khóa T trong cả E14.
- Ghi cả `fed_only` và `sample_shrink`. Đối chứng gồm Local, Raw luôn nhận, Raw luôn từ chối, FedMSplit và Yin. Chỉ dùng lại prediction cache E13 nếu khớp toàn bộ protocol. Gate ảnh hưởng đến training round kế tiếp nên phải chạy lại trajectory chính khi thay gate.
- Trước khi chạy full, lưu `preregistration.json` với primary contrast, cohort, rule fallback, lịch checkpoint, seed, family Holm, ngân sách, grid và tiêu chí chọn. Tách dữ liệu chọn checkpoint khỏi dữ liệu chọn estimator, gate và α. Có thể cố định round bằng development clients, dùng cùng protocol cho toàn bộ đối chứng rồi báo cáo riêng bảng bridge với E13. Không coi inner split sau chọn checkpoint bằng toàn validation là độc lập.

```bash
# Chạy từ MER_Full sau khi đã implement CLI
python -m experiments.e14 --stage a --dataset crema --scenario S1 --protocol v2 --seeds 1 --rounds 3 --smoke --out results_e14a/smoke
python -m experiments.e14 --stage a --dataset all --scenario all --protocol v2 --seeds 5 --rounds 50 --resume --out results_e14a/full
python -m experiments.analyze_e14 --stage a --input results_e14a/full
```

Sau smoke S1, kiểm thử MELD I có kênh thiếu. Kiểm tra regression trên fixture và một seed thực trước khi chạy full. Mỗi stage ghi riêng kết quả. Với stage a chỉ chẩn đoán trên trajectory Raw, stage b–d đo downstream trên từng trajectory, stage e dùng lại log và đo bổ sung nếu thiếu.

### E14a — Tách sai lệch chung và sai lệch riêng của donor · P0

**Giả thuyết.** Một độ dịch chung làm đổi dấu utility nhưng triệt tiêu trong softmax. Phần sai khác giữa các donor mới có thể làm đổi thứ hạng. Crossfit5 là tham chiếu thực nghiệm, chưa phải utility thật trên phân phối đích.

1. Tại round 1, 5, 10, 25, 50, lưu các vector U_train, U_cf2, U_cf5 và U_previous cùng checkpoint trước local update, donor snapshot, recipient, kênh m, state s, tập mẫu chấm và thứ tự donor. Đối chiếu theo ID. Không trừ hai vector lấy từ hai trajectory khác nhau.
2. Trong mỗi nhóm (seed, round, i, m, s), tính `D_j = U_cf5,j − U_train,j`, `b = mean_j(D_j)`, `r_j = D_j − b`. Lưu b, RMSE phần dư, tỷ lệ `K b² / sum_j D_j²`, Spearman, top-1 agreement, top-5 overlap và khoảng cách L1 giữa hai vector softmax. Nếu mẫu số bằng 0 hoặc correlation không xác định, ghi NA với lý do.
3. Đo riêng `mean_j[U_j > 0]` và `1[max_j U_j > 0]`. Tỷ lệ donor dương 1% không cho biết bao nhiêu client mở gate. Log cả số donor K, tỷ lệ đổi dấu của max và mức bất đồng theo K. Chia nhỏ own/missing, modality, dataset và round.
4. Kiểm tra độ nhạy với fold và số mẫu. Chỉ gọi đây là cross-fit trong round vì checkpoint cũ có thể đã nhìn thấy mẫu. Để đo bias tổng quát hóa, thêm nhánh audit riêng với mẫu chưa dùng trong các round trước nếu đủ dữ liệu.
5. Test cộng cùng hằng số cho mọi U không đổi softmax và có thể đổi quyết định hard gate. Kiểm tra `sum(r) ≈ 0` và đẳng thức phân rã tổng bình phương. Xuất `bias_decomposition.csv`, `rank_agreement.csv`, `gate_disagreement.csv`.

**Quyết định.** Nếu phần dư làm thứ hạng thay đổi lớn, báo cáo giới hạn của hiệu chỉnh bằng một số b. Vẫn thực hiện E14b–c để đánh giá trực tiếp hành động. Không ép kết quả ủng hộ giả thuyết.

### E14b — Gate theo donor tốt nhất · P0

Giữ cùng trọng số `w = softmax(U_train/T)` cho các nhánh chính. Chỉ đổi nguồn tín hiệu cho gate. Chạy `always`, `never`, `hard_train`, `hard_cf2`, `hard_cf5` và `hard_previous` với `g = 1[max U_gate > 0]`. Log thêm `self` theo E12e như đối chứng phụ. Nếu thay luôn nguồn tính w, tách thành ablation khác.

- Với mỗi block, xây candidate từ các donor có kênh m và áp dụng EMA đúng như Raw. Định nghĩa hành động nhận A là candidate sau EMA, hành động từ chối R là block local upload hiện tại. Dùng `new = R + g (A − R)`, không EMA lần hai. Ghi rõ round đầu, state thiếu và cách cập nhật bộ nhớ khi g = 0. Nếu thử gate trước EMA như đề xuất cũ, đặt tên khác và đo lượng kiến thức cũ còn lại.
- Với pool rỗng hoặc không thể chấm, giữ R và ghi fallback. Test g = 1 tái lập Raw, g = 0 giữ local block. Kiểm tra trước khi tuyên bố `never` tương đương toàn bộ pipeline Local, vì lịch training và checkpoint có thể khác.
- So `hard_cf2 − hard_train` và `hard_cf2 − always`. Báo cáo tỷ lệ mở theo client/round/kênh, NTR, Harm, Brier, worst 10% trước và sau mixing. Xuất `gate_decisions.csv`, `outcome.csv` và `contrasts.csv`.

### E14c — Đánh giá aggregate thực tế · P0

**Câu hỏi.** Một donor có U dương có đảm bảo tổ hợp donor sau EMA cũng có ích không?

- So `best_donor`, `weighted_proxy = sum_j w_j U_j` và `direct_aggregate`. Đo trên cùng mẫu chấm, cùng mask, cùng candidate và cùng lịch fold. Với nhánh best_donor đối chiếu công bằng, chọn j* trên phần fit rồi chấm j* trên phần ngoài fold. Ghi riêng max tính ngay trên phần chấm để đo tác động chọn cực đại.
- `U_agg = mean_k[Brier(R_k,y_k) − Brier(A_k,y_k)]`. R_k và A_k là xác suất sau khi forward hai hành động. Khi so từng block, giữ mọi block khác của recipient giống nhau. Thêm nhánh joint thay toàn bộ block khả dụng cùng lúc để đo tương tác. Không đồng nhất trung bình utility với utility của trung bình tham số.
- Dùng outer 2-fold trong local fitting. Với mỗi fold, fit mô hình phụ và tính w chỉ trên phần bù, khóa candidate và chấm hai hành động trên phần còn lại. Dùng cùng snapshot donor. Pool, feature statistics học từ dữ liệu và mọi bước chọn candidate phải tránh dùng nhãn fold chấm. Log phần phụ thuộc còn lại của normalization v2 và lịch sử checkpoint. Không dùng validation early stopping hoặc test cho gate.
- Gộp delta theo số mẫu, lấy `g = 1[U_agg > 0]`. Áp dụng quyết định cho bản fit chính thức trên toàn fitting data. Ghi rõ đây là ước lượng ngoài fold cho chính sách, candidate fit lại có thể khác candidate trong fold. Với ít hơn hai mẫu, dùng fallback đã đăng ký và báo n.
- Test A = R cho U = 0, làm đảo A/R thì U đổi dấu, fold chấm không giao fold fit và mỗi mẫu được chấm đúng một lần. Test mask sai không được truy cập feature ẩn. Xuất `aggregate_utility.csv`, `proxy_vs_direct.csv` và `fold_audit.csv`.

**Contrast chính đề xuất.** So direct_aggregate theo block với always trên v2, cùng `sample_shrink`, own ở năm scenario. Contrast cơ chế là direct_aggregate so với best_donor được chấm ngoài fold. Báo cáo riêng các state thiếu kênh.

### E14d — Hiệu chỉnh bias với chi phí thấp · P0

Đánh giá liệu một số ít phép cross-fit có thể thay thế việc chấm mọi donor ngoài fold.

1. Chọn tập donor mốc J bằng RNG độc lập với U, cùng mask, ngân sách `min(K, k), k ∈ {1,3,5}` theo từng nhánh lấy 1, 3 hoặc 5 donor. Dùng ID cố định giữa train và cf2. Tính `b_hat = mean_{j∈J}(U_cf2,j − U_train,j)` rồi `U_corr,j = U_train,j + b_hat`.
2. Chỉ dùng U_corr cho quyết định nhận. Offset chung không đổi w. So hard_train, hard_corrected, hard_cf2 đầy đủ và direct_aggregate. Khi J rỗng, fallback đã đăng ký. Nếu đánh giá chất lượng dự báo bias riêng, đo trên donor ngoài J.
3. Nhánh phụ `g = sigmoid((score−δ)/Tg)`, Tg > 0, hoặc `g = 1[score − κ SE > 0]` với κ thuộc `[0, .5, 1, 1.64, 1.96, 2.58]`. Khóa grid δ và Tg bằng development trước full run. Với aggregate, tính SE từ delta ghép cặp của chính aggregate. Không gán mức tin cậy danh nghĩa cho gate đã chọn cực đại. Nếu thiếu variance, ghi fallback.
4. Test offset hằng khôi phục đúng dấu trên fixture có bias chung. Test một fixture có residual khác nhau để chỉ ra giới hạn. Xuất `bias_correction.csv`, `anchor_budget.csv` và `ablation.csv`. Không kết luận giảm chi phí nếu vẫn fit cùng số model và chưa đo runtime.

### E14e — Độ tin cậy và chi phí · P1

- Trên tập audit độc lập khi có, đo tỷ lệ nhận có hại và tỷ lệ bỏ lỡ lợi ích, luôn ghi mẫu số. Nếu không có audit độc lập, giới hạn phân tích ở disagreement và downstream NTR/Harm. Không coi crossfit5 là nhãn đúng.
- Đối chiếu số local fit, forward, donor được tải, bytes, CPU time, wall time và peak RAM trên cùng phần cứng, số worker, seed và round. So với always, hard_cf2 và direct_aggregate. Xuất `reliability.csv`, `cost.csv` và bảng Pareto Brier–Harm–runtime.
- Báo cáo NTR sau khi trung bình seed theo client như E13. Với `d_i = Brier_method,i − Brier_local,i`, dùng `NTR = mean(d_i > 1e−12)` và `Harm = mean(max(0,d_i))`. Không lấy trung bình NTR theo seed rồi gọi đó là NTR của E13.
- Chỉ đưa gate vào E15–E19 khi dữ liệu development ủng hộ. Chốt ngưỡng suy giảm Brier chấp nhận được trên MELD và mức cải thiện Harm cần thiết trên CREMA trước khi đánh giá xác nhận. Nếu chưa có ngưỡng hợp lý, chỉ mô tả đánh đổi. Giữ Raw + sample_shrink làm đối chứng cả khi gate thất bại.

#### Điều kiện bàn giao E14

- [x] Đã sửa mô tả sign-flip trong báo cáo và bổ sung exact test. Không ghi đè kết quả Monte Carlo cũ.
- [x] Có test tái lập always, never, kiểm tra fold, EMA, mask, pool rỗng, sample ID và resume.
- [x] Có bảng paired Δ Brier, NTR và Harm so với Raw, Local và FedMSplit trên cùng cohort. Ghi cả n client và n speaker.
- [x] Có kết luận riêng cho lợi ích chọn donor, lợi ích gate và lợi ích mixing. Các thay đổi chọn sau khi xem test được đánh dấu exploratory.
- [x] Cập nhật báo cáo, nhật ký và lệnh chạy tiếp. Hoàn tất E14a–e trước khi mở rộng E15 nếu người dùng chỉ giao sprint E14.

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
5. Bootstrap paired 95% CI với 10.000 lượt, sign-flip hai phía exact khi G ≤ 12 và Monte Carlo với ít nhất 10.000 lượt khi G lớn hơn, cố định RNG. Dùng `p = (b + 1)/(B + 1)` cho Monte Carlo. Nếu nhiều client cùng speaker, resample và đổi dấu theo cụm speaker. Báo cáo số client và số cụm, giới hạn phụ thuộc do cùng federation. Hiệu chỉnh Holm trong family đã định, giữ cả p gốc và p hiệu chỉnh.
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
- [ ] Cập nhật `MER_Full/REPORT_ALL.md`, `MER_Full/REPORT_SHORT.md`, `docs/EXPERIMENT_PLAN.md` và bảng lệnh chạy lại. Giữ nội dung lịch sử, tránh trùng số mục 13–14 đang dùng cho giới hạn và tái lập. Có thể chuyển hai mục đó sang phụ lục và sửa liên kết nội bộ.
- [ ] Ghi trạng thái phiên trong bảng dưới, đường dẫn kết quả và lệnh tiếp tục. Chỉ dùng DONE khi có kết quả thật đã kiểm tra. Test kỹ thuật pass vẫn hợp lệ khi giả thuyết nghiên cứu bị bác bỏ.

### Nhật ký để agent tiếp quản

| Hạng mục | Trạng thái | Việc tiếp theo |
|---|---|---|
| E14a | DONE (50/50 job) | Bias decomposition, rank agreement; `results_e14/a` |
| E14b | DONE (150/150) | always ≡ e13_raw, never ≡ Local; `results_e14/b` |
| E14c | DONE (75/75) | `results_e14/c` |
| E14d | DONE (200/200) | κ chọn = 0 ở cả 10 lượt; `results_e14/d` |
| E14e | DONE (phân tích) | Không gate nào đạt luật đăng ký trước; `results_e14/e/decision_rule.csv` |
| E15 | DONE (695/695 job) | Giữ ent; `results_e15/decision.csv` |
| E16 | DONE (600 + 150 job) | H1 đạt ở CREMA; `results_e16/hypothesis.csv` |
| E17 | DONE (350 + 700 job) | H1 bác theo chiều ngược; `results_e17/hypothesis.csv` |
| E18–E26 | BACKLOG | Giữ kế hoạch từng E trong mục 4–7 |

#### Trạng thái hiện tại

Code tại commit `c698dd1`, báo cáo và CSV tổng hợp tại `4438531`. Toàn bộ chuỗi chạy bằng `bash MER_Full/pipeline_e12d_e13.sh`; script này resume được.

| E | Trạng thái | Code và test | Kết quả, lệnh chạy |
|---|---|---|---|
| E12c | DONE, đã đối chiếu CSV | `raw_ns_check.fqL4py/results_e12/` có đủ paired CSV | E12d tái lập giống hệt 19380/19380 bản ghi |
| E12d | DONE (475/475 job, REPORT_ALL 12d) | `experiments/e12d_temperature.py`, `analyze_e12d.py`, `core/weights.py`, `core/stats.py`; `tests/test_e12d.py` 42/42 PASS; vòng lặp tái lập `e12.run` chính xác | `results_e12d/full`, 475 job |
| E12e | DONE (320/320 job, REPORT_ALL 12e) | `experiments/e12e_factorial.py`, `analyze_e12e.py`; `tests/test_e12e.py` 15/15 PASS | `results_e12e/full`, 320 job; S1 và F chạy 8 cấu hình, 8 cấu hình còn lại là alias vì full ≡ block |
| E12f | DONE (125/125 job, REPORT_ALL 12f) | `experiments/e12f_crossfit.py`, `analyze_e12f.py`; `tests/test_e12f.py` 12/12 PASS | `results_e12f/full`, 125 job |
| v2 và E13 | DONE (175/175 job, REPORT_ALL 12g) | `core/protocol.py`, `experiments/e13_mixing.py`, `analyze_e13.py`, `core/mixing.py`; `tests/test_e13.py` 16/16 PASS | `results_e13/base` (175 job), `results_e13/mix` |
| E14a–e | DONE (475/475 job, REPORT_ALL 12h) | `core/gating.py`, `experiments/e14.py` (commit `9cd6b21`), `analyze_e14.py`, `core/stats.py` (exact sign-flip); `tests/test_e14.py`, `tests/test_stats.py` PASS; `preregistration_e14.json` | `bash MER_Full/pipeline_e14.sh` → `results_e14/{a..e}`, `results_e14/checks.json`; p exact cho E12d–E13: `results_exact/` |
| E15 | DONE (695/695 job, REPORT_ALL 12i) | `core/temperature.py`, `experiments/e15.py`, `analyze_e15.py`; `tests/test_e15.py` PASS; `preregistration_e15.json` | `bash MER_Full/pipeline_e15.sh` → `results_e15/{a..d}`, `results_e15/*.csv`, `checks.json` |
| E16 | DONE (750/750 job, REPORT_ALL 12j) | `core/budget.py`, `experiments/e16.py`, `analyze_e16.py`; `tests/test_e16.py` ALL PASS; `preregistration_e16.json` | `bash MER_Full/pipeline_e16.sh` → `results_e16/{a,b}`, `results_e16/*.csv`, `checks.json` |
| E17 | DONE (1050/1050 job, REPORT_ALL 12k) | `core/labelskew.py`, `experiments/e17.py`, `analyze_e17.py`; `tests/test_e17.py` ALL PASS; `preregistration_e17.json` | `bash MER_Full/pipeline_e17.sh` → `results_e17/{a,b}`, `results_e17/*.csv`, `checks.json` |

#### Kết quả chính (chạy xong ngày 2026-12-18)

- **E12d:** T chọn trên validation là CREMA S1 0,001, S2/S3 0,0003, MELD 0,03. Ở CREMA, T này gần như Top1; ở MELD là trung bình mềm trên 12–28 donor. `raw_sel` tốt hơn Uniform −0,11 đến −0,19 ở CREMA khi chưa trộn Local. Sau khi trộn Local thì gần như ngang; ở S1, Uniform + Local còn tốt hơn +0,010.
- **E12e:** context có lợi trung bình trên cả ba kịch bản CREMA khi mất video; pool block tốt hơn full; self và weighting tương tác mạnh. Giữ cấu hình `raw`.
- **E12f:** U `train` lệch âm, nhưng thứ hạng donor giữ được nên kết quả cuối ngang crossfit5. Quy tắc chọn trên validation chọn holdout, trong khi holdout kém nhất trên test.
- **E13:** v2 đổi Brier không quá 0,004. Ridge không tốt hơn α_s; ridge_state kém hơn có ý nghĩa.
- **E14 (kết quả âm):**
  - Utility train ở MELD lệch gần như thuần hằng số (b(cf2 − train) ≈ +0,15, share 0,99, Spearman 0,9). Ở CREMA, phần dư lớn và b đổi dấu theo quỹ đạo.
  - Sau trộn Local, mọi gate (train, cf2, cf5, previous, agg_block/joint, best_oof, corr_k, LCB) chỉ ngang `always` ở CREMA: |Δ| ≤ 0,004, Harm giảm.
  - Ở MELD, mọi gate kém hơn +0,05 đến +0,19 Brier. Nguyên nhân là gate đóng dần trên chính quỹ đạo của nó: cf2 mở 87% ở round 1, còn 29% ở round 26–50.
  - κ chọn trên validation là 0 ở cả 10 lượt, ngược với test ở CREMA.
  - Theo luật đăng ký trước, không giữ gate; E15–E19 dùng Raw + sample_shrink (`always`).
- **E15 (kết quả dương nhỏ):**
  - base (T0) khớp bit-for-bit với E14 `always`. Chọn cấu hình bằng cross-client 2-fold (CREMA 46/45, MELD 25/25 client).
  - Chỉ family ent (entropy mục tiêu h) đạt luật: validation tốt hơn 3/5 kịch bản, test ≤ −0,002 ở 3/5, không kịch bản nào tệ hơn. CREMA S1/S2/S3: −0,0032/−0,0076/−0,0022 (S2 Holm 0,046); MELD chọn lại T0 nên Δ = 0.
  - unc và mod tốt hơn trên validation ở 5/5 nhưng test chỉ giảm 0,001–0,004. T_glob giảm S1 −0,0096 (Holm 0,042) nhưng validation chấm kém hơn base ở S1.
  - Lợi ích chỉ có sau trộn Local: trước trộn, ent kém hơn base ở CREMA S2/S3 (+0,024/+0,031). Khi mất video ở CREMA, ent giảm 0,011–0,018 (Holm 0,0066).
  - Từ E16, phương pháp là Raw + sample_shrink + T theo ent; `always` (T0) giữ làm đối chứng.
- **E16 (khan hiếm nhãn):**
  - Budget B nhãn mỗi client (fit + validation), tập lồng nhau, test không đổi; kiểm thử xác nhận nhãn ngoài budget không ảnh hưởng output.
  - H1 (gain sel_ent − Local lớn hơn ở 5 và 10 nhãn so với full) đạt ở CREMA S1/S2/S3: hiệu −0,48/−0,29/−0,16 ở 5 nhãn (Holm 0,001). Nhưng Local ở 5 nhãn có Brier 1,155/1,077/0,788, nên phần lớn lợi ích là do Local sụp đổ.
  - MELD: gain gần như phẳng theo budget; MELD I theo chiều ngược (+0,022/+0,050, CI không chứa 0, không có ý nghĩa sau Holm vì 6 cụm).
  - Lock E15: ent hơn T0 tới −0,15 ở CREMA khi ít nhãn; thất bại ở MELD F B = 5 (+0,046). Không đổi phương pháp.
  - Yin (đã trộn Local) tốt hơn sel_ent ở B = 5: CREMA 0,610/0,698/0,578 so với 0,696/0,771/0,618.
  - E16b: tier low được lợi lớn; client đủ nhãn ở CREMA S1 bị hại +0,047 (Holm 0,0015).
- **E17 (lệch nhãn có kiểm soát):**
  - E17a: CREMA S1/S2 giữ K = 6→2 lớp mỗi actor, cùng số nhãn qua K (trung bình khoảng 19), test giữ 6 lớp. E17b: Dirichlet δ 10→0,1, budget 20 (CREMA) và 40 (MELD). Gain ngược dấu, dương là ứng viên tốt hơn.
  - H1 (ctx_gain = raw_ns − base ở trạng thái mất kênh) bác theo chiều ngược: ctx_gain đã âm ở mức ít lệch (−0,003 đến −0,005) và giảm thêm −0,018/−0,019 ở CREMA S1 (K, δ), −0,015 ở S2 δ (Holm ≤ 0,023); S2 K và MELD không kết luận (MELD I miss_t giảm theo CI).
  - H2 (fed_gain = Local − sel_ent): tăng theo Dirichlet ở CREMA (+0,084/+0,075, Holm 0,0006); không kết luận theo K (cao nhất ở K4, K2 cả hai sụp vì test có lớp chưa thấy); MELD F giảm −0,027 theo CI, MELD I không kết luận.
  - H3: lock giữ ở CREMA (ent hơn T0 −0,03 đến −0,13, K2 chọn T0) và MELD I; thất bại ở MELD F δ = 1; 0,5; 0,3; 0,1 (tới +0,0116). Không đổi phương pháp.
  - Yin tốt hơn sel_ent ở mọi mức (+0,016 đến +0,153, lớn nhất ở CREMA S1 δ0,1).

#### Vấn đề phương pháp phát hiện khi triển khai

1. **Chuẩn hoá ở v1 bị rò dữ liệu.** `e06.standardise` và `e10.setup` tính mean/std trên mọi mẫu không thuộc test của mọi client. Thống kê này gồm cả mẫu validation và cả đặc trưng của những kênh mà client không quan sát được. `core/protocol.py` (v2) chỉ dùng mẫu fitting của những client giữ kênh đó; test xác nhận phân hoạch trùng v1 đến từng chỉ số mẫu. Thống kê dùng chung vẫn được gộp tập trung giữa các client, chưa phải ước lượng liên kết.
2. **Utility `train` lệch in-sample.** Mô hình own được chấm trên chính dữ liệu vừa học, nên gần như mọi phép thay khối bằng của donor đều bị đánh giá là xấu đi. Trên smoke MELD I, U trung bình là −0,25 và chỉ 0,2% utility dương. Thứ hạng donor vẫn dùng được cho softmax, nhưng dấu của U thì không. E14a cần đo tỷ lệ max U > 0 trực tiếp vì nhiều donor cùng tham gia.
3. **Cohort mất kênh đổi theo seed.** Ở S2, S3 và MELD I, tập kênh của client được bốc lại theo seed. Một client chỉ có trạng thái mất kênh ở những seed nó giữ đủ kênh, nên n của ô mất kênh là hợp các client qua các seed (ví dụ 84 thay vì 31 ở CREMA S2).
4. **p của E12c chưa gom cụm.** E12c lấy p sign-flip theo client, không gom theo speaker trên MELD, và không cộng 1. Các analyzer mới gom cụm theo speaker và dùng p = (b+1)/(B+1), nên CI trên MELD sẽ rộng hơn E12c.
5. **MELD có 6 cụm nhân vật ở các ô đã báo cáo.** Với G = 6, sign-flip hai phía chính xác có p tối thiểu 2/64 = 0,03125 khi không có tie bổ sung. Con số 0,028 trước đây là xấp xỉ Monte Carlo. Trong `core/stats.py`, thêm nhánh exact cho G ≤ 12. Liệt kê mọi vector dấu theo cụm, dùng tổng delta theo cụm chia tổng số client, đếm cả tie và tính p = b/2^G. Không cộng 1 ở nhánh exact. Test 6 cụm cùng dấu cho p = 0,03125 và mọi delta bằng 0 cho p = 1. Dùng G thực tế của từng contrast. Giữ Monte Carlo cho G lớn và giữ bootstrap CI riêng. Tính lại Holm trên trọn family nếu có paired rows, lưu file phiên bản mới. Với 6 cụm, nêu hạn chế về độ chính xác của CI. Không suy kết quả Holm chỉ từ số phép thử.
6. **Validation bị dùng hai lần** (dừng sớm, rồi chọn phương án). Ở E12f, quy tắc chọn trên validation chọn holdout ở cả 5 ô dù holdout kém nhất trên test. Winner’s curse do chọn checkpoint nhiễu là một giả thuyết cần kiểm tra. Các E sau cần inner-validation hoặc client dev riêng.
7. **Ở E12d, lưới T chạm biên.** Ở CREMA S2/S3, T = 0 tốt nhất trên validation, nhưng quy tắc buộc chọn T hữu hạn dương nhỏ nhất (0,0003).
8. **Thêm chính client vào pool là trộn Local ngầm** (E12e). Vì U của `train` lệch âm, chính client (U = 0) nhận 35% trọng số ở MELD F và 70% ở CREMA S2/S3.

9. **Cross-fit ở CREMA lẫn số bước SGD** (E14a). Batch 32 trên n ≈ 23–46 làm fit phụ cf2/cf5 chạy ít batch hơn fit chính, nên chênh lệch cf − train lẫn hiệu ứng tối ưu. Ở S3 (mọi fit 1 batch), b nhất quán giữa hai quỹ đạo. Nếu dùng lại cross-fit, cần cố định số bước tối ưu thay vì số epoch.
10. **Ngữ cảnh một khối kênh** cho share_common = 1 và phần dư = 0 theo cấu trúc; phải tách single và multi khi báo cáo bias decomposition.
11. **Tập fresh ở CREMA chỉ 4–9 mẫu mỗi client**, nên độ tin cậy gate đo bằng fresh rất nhiễu (S3: trung vị 4 mẫu).
12. **Validation chọn κ ngược với test** (E14d): Brier validation tăng đơn điệu theo κ, trong khi ở CREMA test giảm theo κ. Đây là thêm bằng chứng cho vấn đề 6; E15+ cần client dev hoặc inner-validation riêng.
13. **Gate đánh giá trên quỹ đạo khác quỹ đạo thật:** độ tin cậy E14e tính trên `audit80`, nơi gate mở cao hơn nhiều so với trên quỹ đạo đã gate. Lỗi của gate là phụ thuộc đường đi, nên không đo được bằng audit offline một bước.
14. **Validation 1–2 nhãn ở budget thấp** (E16): mọi lựa chọn theo validation (early stopping, α, h) gần như ngẫu nhiên ở B = 5–10; lỗi lock ở MELD F B = 5 là một ví dụ.
15. **Lệch nhãn lẫn với khan hiếm nhãn** (E17): mọi mức lệch chỉ có khoảng 20 nhãn mỗi client, và ở chế độ này utility theo ngữ cảnh đã kém hơn tắt ngữ cảnh. Chưa có mức lệch nhãn với đủ nhãn, và chưa đo lại client nhiều nhãn bị hại trong quần thể trộn.

#### Lệnh tiếp theo (chưa chạy; chờ người dùng giao)

E18 — Nhiễu modality. E18a (Gaussian noise trên feature đã chuẩn hoá, σ ∈ {0; 0,1; 0,25; 0,5; 1; 2}, một kênh mỗi lần) chạy được ngay trên CPU. E18b dùng gói embedding corruption G02 đã kiểm tra (`docs/COLAB_STATUS.md`, run g02_s42_v2; đã smoke). Dùng `sel_ent` làm phương pháp nền, `base`, raw_ns, Local và Yin làm đối chứng (E16–E17 cho thấy Yin mạnh và ngữ cảnh kênh yếu khi ít nhãn). Giữ cách chọn cross-client 2-fold cho mọi siêu tham số mới.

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

