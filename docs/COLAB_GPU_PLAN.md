# KLTN · Kế hoạch giao việc cho agent trên Colab Pro

**Phạm vi mặc định** — Bắt đầu G00 và G02 cho E18b. Sau khi có một gói chạy thử được bằng loader local, hoàn tất các điều kiện G02 trong ngân sách. Tiếp tục G01 nếu dữ liệu hợp lệ đã sẵn sàng. G03–G06 là phần mở rộng khi được giao riêng. Giữ E15–E19, E21, E24–E25 trên CPU local với embedding đóng băng. Không phụ thuộc kết quả E15 để bắt đầu trích xuất G02.

**Mốc đối chiếu** — [phuvo05/KLTN](https://github.com/phuvo05/KLTN), commit [189a030](https://github.com/phuvo05/KLTN/tree/189a030b846cd58dc187ae969d46181f8cb96d82/MER_Full). E14 không giữ rejection gate. Mốc đối chứng là protocol v2, Raw luôn nhận, context on, block pool, self excluded, EMA β = 0.7, kết quả trước và sau sample_shrink. Không thay đổi thuật toán FL trong sprint GPU. Nếu checkout có code mới, đối chiếu schema, ghi SHA thực và giữ code người dùng.

## 1. Phân công và thứ tự

| Agent | Chạy ở đâu | Phần việc và đầu ra |
|---|---|---|
| A · Điều phối | Local, Colab CPU | G00, khóa config, tạo notebook, lập index mẫu và danh sách job, quản lý trạng thái |
| B · Trích xuất | Colab GPU | G02 audio → video → text. G01 khi có quyền và dữ liệu. Mỗi lần nạp một encoder |
| C · Kiểm định | Local CPU | Kiểm tra checksum, ghép ID, kiểm thử loader v2, chạy smoke E18b và tạo báo cáo |
| D · FL | Local CPU | Tiếp tục E15–E17, E18a và E19 độc lập. Chỉ dùng gói G02 đã được C xác nhận |

Một agent có thể đảm nhiệm lần lượt A, B, C. Khi dùng chung một runtime GPU, cho B chạy tuần tự. A và C có thể làm song song trên máy local. Một job chỉ có một tiến trình ghi. Không chia sẻ credential. Người dùng thực hiện bước đăng nhập, mount Drive hoặc cấp quyền nếu Colab yêu cầu. Nếu agent không điều khiển được runtime, bàn giao notebook và hướng dẫn chạy, ghi trạng thái READY_TO_RUN. Không báo đã chạy khi chưa có log thật.

## 2. G00 · Chuẩn bị trước khi bật GPU

### Đầu ra cần implement

Trong repo tạo `MER_Full/colab/` với `G02_extract.ipynb`, `gpu_config.json`, `build_index.py`, `extract.py`, `verify.py`, `README.md` và test. Tạo adapter riêng `MER_Full/experiments/load_corruption.py` cho local hoặc tái sử dụng module tương đương. Đây là danh sách cần viết, các lệnh phía dưới là giao diện mục tiêu. Giữ notebook mỏng, gọi code Python dùng chung. Không sửa script gốc để thay dữ liệu clean.

1. Đọc `AGENTS.md` nếu có, `EXPERIMENT_PLAN.md`, `MER_Full/REPORT_ALL.md`, `prepare_full.py`, `prepare_meld.py`, `run_full.py`, `e06.py`, `e10.py` và `core/protocol.py`. So khớp cách ánh xạ nhãn, split, mask, client. Ghi `git rev-parse HEAD`. Chỉ checkout commit đã xác định trong bản clone riêng.
2. Kiểm kê raw media và clean cache hiện có. Cần audio/video gốc cho corruption tín hiệu và transcript gốc cho text. Nếu chỉ có NPZ, ghi BLOCKED cho nhánh raw tương ứng. Tiếp tục các kênh còn dữ liệu, test giả và E18a. Không gọi nhiễu trên embedding là G02.
3. Dùng thư mục đề xuất `/content/drive/MyDrive/KLTN_GPU/` gồm `raw/`, `clean/`, `manifests/`, `runs/<run_id>/` và `handoff/`. Tất cả đường dẫn phải cấu hình được. Ưu tiên staging từng shard vào `/content/kltn_work/`. Chỉ đưa media hoặc embedding lên Drive nếu điều kiện sử dụng và quyền của người dùng cho phép. Không công khai media, transcript, prediction hay thông tin người nói.
4. Cấu hình gồm repo SHA, dataset, thư mục đầu vào, đường dẫn clean, output root, seed, shard_size, batch_size, model ID và revision, precision, max_minutes, max_output_gb và danh sách condition. Thời lượng và dung lượng là giới hạn do người dùng đặt, không giả định quota Colab. Khi chưa có hạn mức, chỉ tự chạy pilot, xuất ước tính và cho phép tiếp tục full bằng cờ riêng. Không tự mua compute.
5. Kiểm tra Python, ffmpeg, torch/torchvision, transformers, numpy, pandas, CUDA, dung lượng Drive và đĩa tạm. Dùng môi trường sẵn có nếu tương thích, lưu phiên bản thực tế. Không cài lại CUDA hàng loạt. Không để token trong notebook, output hoặc Git.

### Notebook theo cell

| Cell | Nội dung | Điều kiện qua |
|---|---|---|
| 0 | Mô tả, config, chế độ `preflight/pilot/full/verify`, `resume=True` | Mặc định pilot, không ghi đè clean |
| 1 | Mount Drive, kiểm tra repo, dependencies và input | In lỗi thiếu theo từng modality |
| 2 | Build index và so khớp clean | Không ID trùng, không suy đoán thứ tự dòng |
| 3 | Kiểm tra CUDA, model revision, test deterministic corruption trên CPU | Không chạy full nếu CUDA thiếu |
| 4 | Chạy pilot clean và noisy | C xác nhận loader đọc đúng, có throughput và ETA |
| 5 | Chạy shard theo config, kiểm tra budget sau mỗi shard | Checkpoint đã xác nhận trên Drive |
| 6 | Verify và export handoff | Có đủ manifest, hash, bảng lỗi, lệnh resume |

### Khóa dữ liệu và schema theo repo

| Dataset | Khóa mẫu ổn định | Schema clean cần bảo toàn |
|---|---|---|
| CREMA-D | `name` bằng stem của clip | `a_layers[N,13,768]` float16, `b[N,512]` float32, `sid, phrase, y, level, name` |
| MELD | `split/Dialogue_ID/Utterance_ID` từ CSV gốc | `t[N,768], a[N,768], v[N,512], y, split, speaker, dialogue, season, failed` với dtype theo cache |

- CREMA-D lưu đủ 13 hidden states theo `prepare_full.py`, để loader gốc xử lý tiếp. Video trên đĩa tên `b`. Không tự đổi thành `v` trong cache gốc.
- MELD không lưu Utterance_ID trong NPZ cũ. Dựng index từ `prepare_meld.table(root)` với ID câu bổ sung từ CSV. Giữ thứ tự nguồn, loại đúng clip không có đường dẫn và lỗi decode theo danh sách clean. Kiểm tra từng hàng theo split, speaker, season, dialogue, y và fingerprint từ mẫu clean tái trích xuất. Không dùng riêng dialogue hoặc số dòng. Nếu nhận diện chưa chắc chắn, tái tạo cặp clean/noisy kèm ID mới và báo cohort riêng.
- Xuất `samples.csv` cục bộ riêng tư với sample_id, clean_row, split gốc, client key, nhãn, trạng thái decode và hash nguồn. Dùng ID thay đường dẫn tuyệt đối trong file chia sẻ. Cache pickle chỉ được đọc nếu nguồn đáng tin cậy. Shard mới dùng mảng số và chuỗi Unicode, cho phép `allow_pickle=False`.
- Không chuẩn hóa toàn dataset tại Colab. Local giữ v2 và dùng mean/std từ các mẫu fitting có modality quan sát được. Với clean→noisy chỉ fit trên clean fitting, dùng lại cùng thống kê trên test nhiễu.

## 3. G02 · Nhiễu đầu vào cho E18b · P0

**Câu hỏi.** Khi giữ nguyên người nói, clip, mô hình và kênh còn lại, chất lượng giảm bao nhiêu nếu một kênh bị nhiễu trước encoder? Giữ modality mask nguyên vẹn để tách tác động nhiễu khỏi missingness.

### Chạy theo ba mức

1. **Pilot kiểm tra kỹ thuật** — Lấy 32 mẫu mỗi dataset có sẵn bằng ID cố định, bao phủ nhiều client và split. Chạy clean, audio 10 dB, blur σ = 2 và xóa 20% token nếu có text. Chỉ kiểm tra schema, số học, dung lượng và tốc độ, không chọn severity theo Brier test.
2. **Gói ưu tiên để local chạy sớm** — Hoàn tất audio 10 dB trên CREMA-D trước. Sau đó MELD audio 10 dB, video blur σ = 2 trên cả hai, MELD text 20%. C chuyển từng gói PASS cho D, không chờ đủ ma trận.
3. **Full** — Chạy thêm các mức còn thiếu trong bảng. Không tổ hợp nhiều corruption cùng lúc. Dùng tất cả ID clean đủ điều kiện để tái sử dụng cho train-noisy sau này nếu đủ ngân sách. Nếu thiếu tài nguyên, dùng hợp các ID test theo các seed và scenario do loader v2 xuất trước. Gắn nhãn `test_only`, không dùng để train-noisy. Không trích lại condition đã có hash khớp.

| Kênh | Mức đề xuất | Điều kiện thực hiện |
|---|---|---|
| Audio cả hai bộ | Gaussian trắng, SNR 20, 10, 5, 0, −5 dB | Cộng trên waveform trước chuẩn hóa |
| Video cả hai bộ | Gaussian blur σ 1, 2, 4 pixel | Cùng σ trên các frame 224×224 |
| Video cả hai bộ | Che 10%, 25%, 40% diện tích | Một hình chữ nhật gần vuông cố định suốt clip, màu xám 127, lưu diện tích thực |
| Video cả hai bộ | Hệ số sáng 0.75, 0.50, 0.25 | Nhân RGB rồi clip về miền hợp lệ |
| Text MELD | Xóa 10%, 20%, 30%, 50% token | Giữ special tokens và ít nhất một token nội dung nếu có |

Tổng cho một seed nhiễu là 14 điều kiện đơn kênh trên CREMA-D và 18 trên MELD, chưa tính clean. Pilot và gói ưu tiên nằm trong ma trận này. Seed nhiễu mặc định 42, độc lập với năm seed FL. Chỉ tăng số seed nhiễu khi đủ ngân sách và ghi riêng từng seed.

### Cách implement

- RNG riêng theo SHA-256 của dataset, sample_id, loại corruption và seed. Giữ chung vector nhiễu hoặc thứ tự token giữa các severity để các mức lồng nhau. Không dùng `hash()` của Python. Cache key bổ sung severity, SHA code, checksum mẫu, encoder revision, preprocessing và dtype.
- Audio mono 16 kHz. Với waveform x và noise z, dùng `x_noisy = x + z * rms(x) / (rms(z) * 10**(snr_db/20))`. Đo SNR trước chuẩn hóa, sai số mục tiêu ≤ 0.1 dB. Nếu rms quá nhỏ ghi silent và fallback clean có cờ, báo tỷ lệ. Không ép clip gây đổi SNR. Dùng Wav2Vec2 `facebook/wav2vec2-base`, chuẩn hóa từng clip và time-mean như script gốc. MELD lấy trung bình layer 1–12. Giữ giới hạn decode 20 giây của MELD.
- Video lấy 5 fps, resize/crop như script gốc rồi corruption trước normalize ImageNet. ResNet18 IMAGENET1K_V1 bỏ lớp phân loại, mean pooling theo frame. Giữ nguyên số frame và thứ tự.
- Text dùng `roberta-base`, tokenize cùng truncation max_length 128. Xóa token nội dung sau tokenization, dựng lại attention mask và padding. Mean pooling theo attention mask như baseline. Lưu tỷ lệ xóa thực trên câu ngắn. Đây là nhiễu token đầu vào, không mô phỏng lỗi nhận dạng giọng nói thực.
- Encoder `eval()` và `torch.inference_mode()`. Pilot dùng độ chính xác tương đương clean. Chỉ dùng AMP sau khi kiểm tra parity. Nếu OOM giảm batch một nửa, giữ nguyên preprocessing. Không rút bớt frame hoặc cắt ngắn clip để che lỗi.

## 4. Resume, kiểm định và bàn giao CPU

**Cấu trúc** — `runs/<run_id>/<dataset>/<modality>/<corruption>/<severity>/seed_42/part_00000.npz`. Mỗi shard bắt đầu khoảng 128 mẫu, điều chỉnh sau pilot. Chỉ lưu `sample_id`, `clean_row`, feature của kênh thay đổi và `valid`. Không nhân bản toàn bộ clean NPZ cho từng mức.

- Ghi file tạm tại runtime, đọc lại và tính SHA-256, copy tới Drive dưới tên tạm, xác minh hash ở đích rồi công bố manifest hoàn tất cuối cùng. Resume dựa trên hash và ID khớp, không dựa riêng vào file tồn tại. Không ghi đè shard của run khác. Test ngắt sau một shard và chạy lại, chỉ shard thiếu hoặc lỗi được xử lý lại.
- `jobs.csv` ghi expected, done, failed, skipped, thời gian, mẫu/giây, bytes, peak GPU memory, model revision và đường dẫn manifest. ETA từng kênh = số mẫu còn lại / throughput đo được, cộng thời gian staging. Không nhân số lượt extraction theo số seed FL.
- C thử clean no-op qua cùng pipeline. Đối chiếu trên cùng ID bằng max absolute error và cosine. Ngưỡng pilot đề xuất cosine ≥ 0.999 với vector khác 0, kiểm tra riêng vector 0. Nếu sai, kiểm tra decode, checkpoint, pooling, precision. Khi không tái tạo được cache cũ, dùng baseline clean tái trích xuất cùng pipeline, báo sai khác và cách ly khỏi kết quả lịch sử.
- C kiểm tra 100% ID theo manifest, shape, NaN/Inf, duplicate, số lỗi và mức nhiễu. Không bỏ âm thầm mẫu lỗi hoặc gán vector 0. So sánh theo cohort chung, ghi cả mẫu bị loại và lý do. Kiểm tra hash các modality không bị thay đổi.
- Adapter local đọc clean rồi ghép theo ID và kiểm tra clean_row. Áp dụng overlay chỉ trên split đã chỉ định **sau khi xác định split và trước biến đổi feature theo thống kê train**. Nếu chỉ test nhiễu, local fitting, donor weights, checkpoint, T và α phải giống clean. Với CREMA-D dùng cùng quy tắc pooling `a_layers` như loader gốc. Không đụng file clean.
- C chạy smoke một seed trên CREMA S1 và MELD F nếu có. Kiểm tra no-op tái tạo kết quả clean, ID test trùng, kênh bị mask không làm đổi prediction khi bị nhiễu. Với test-only, tái sử dụng checkpoint nếu đã lưu đủ trọng số. Chỉ có probability cũ thì phải chạy lại inference với model được tái dựng.
- D báo cáo `Δ Brier = noisy − clean` ghép cặp theo client, macro/weighted F1, accuracy, NTR và Harm so Local chịu cùng nhiễu. Chốt contrast trước khi xem score. Trung bình seed trong client, gom theo speaker cho MELD, exact sign-flip khi G ≤ 12 và Holm theo family. Không coi seed nhiễu là client mới.

### Lệnh mục tiêu sau khi viết code

Chạy từ `MER_Full/`. Các script và tham số sau là yêu cầu cho agent implement, chưa có sẵn ở mốc đối chiếu.

```bash
python colab/build_index.py --config colab/gpu_config.json --dataset crema
python colab/extract.py --config colab/gpu_config.json --dataset crema --mode pilot --resume
python colab/verify.py --config colab/gpu_config.json --dataset crema --mode pilot
python colab/extract.py --config colab/gpu_config.json --dataset crema --mode priority --resume
python colab/extract.py --config colab/gpu_config.json --dataset crema --mode full --resume
python colab/verify.py --config colab/gpu_config.json --dataset crema --mode full
```

Lặp lại cho `meld` nếu dữ liệu đã sẵn sàng. Bật full sau khi pilot đạt yêu cầu và kiểm tra ngân sách. Không yêu cầu chạy lại các condition priority đã hoàn tất.

## 5. Các đợt GPU tiếp theo

| Job | Điều kiện bắt đầu | Đầu ra và kiểm thử |
|---|---|---|
| G01 · Dataset thứ ba | IEMOCAP đã được cấp quyền và được phép xử lý trong môi trường này | Chốt mapping lớp, session, speaker, cách lấy video đúng người nói và split trước extraction. Pilot một session, kiểm tra alignment A/V/T rồi tạo adapter E26 riêng. Với unseen clients, tách theo session để tránh cùng hội thoại. Nếu thiếu quyền, ghi BLOCKED và chuyển sang phần khả thi |
| G03 · Audio | G02 đã có clean control, có yêu cầu mở rộng | Thử WavLM Base+ trên cùng clip, giữ các kênh khác cố định. Khóa checkpoint, layer và pooling trước chạy |
| G04 · Video | Như G03 | Thử DINOv2 ViT-S/14, ghi cách pooling, dùng cùng frame ID và adapter cho chiều feature mới |
| G05 · Text | MELD đã có index tin cậy | Thử DeBERTa-v3-base, khóa tokenizer, truncation và pooling. Chỉ đổi text |
| G06 · Nonlinear | Sau khi khóa thuật toán và có ngân sách | So head tuyến tính với MLP nhỏ có cùng giao diện block và split. Kiểm thử aggregation theo block trên dữ liệu giả trước khi benchmark. Không trộn thay encoder và head trong cùng ablation |

G03–G05 chỉ trích xuất clean trước. Không nhân toàn bộ grid G02 với backbone mới. G06 có thể pilot CPU trước khi sử dụng GPU.

## 6. Definition of done và nhật ký

- [ ] A lập index và xác nhận đường dẫn, quyền, SHA, config, số ID khớp và lý do loại mẫu.
- [ ] B bàn giao notebook chạy được từ runtime mới, lệnh CLI và test resume. Pilot thực có log GPU, ETA, dung lượng và clean parity.
- [ ] C xác minh shard sau tải về và adapter local chạy được với một điều kiện nhiễu. Gửi gói ưu tiên cho D ngay khi PASS.
- [ ] B xuất `handoff/<run_id>/` gồm `manifest.json`, `checksums.sha256`, `jobs.csv`, `failures.csv`, `environment.txt`, `README.md`, `verify_report.json` cùng shard hoặc đường dẫn riêng hợp lệ. Không đưa dataset vào Git.
- [ ] C cập nhật `COLAB_STATUS.md` với số job hoàn tất, blocker, lệnh resume và nơi nhận dữ liệu. D chỉ ghi kết quả E18b vào báo cáo sau khi thực sự chạy FL trên local.
- [ ] Phân biệt TODO, READY_TO_RUN, PILOT_PASS, PARTIAL, BLOCKED, VERIFIED. Không suy từ việc trích xuất thành công rằng mô hình đã robust.

| Job | Trạng thái lúc giao | Việc đầu tiên |
|---|---|---|
| G00 | TODO | Kiểm kê raw data, cache, SHA và mapping MELD |
| G02 | TODO | Pilot clean + noisy, ưu tiên audio CREMA-D 10 dB |
| G01 | TODO | Kiểm tra quyền và dữ liệu IEMOCAP |
| G03–G06 | BACKLOG | Chờ yêu cầu mở rộng |

**Mẫu báo cáo cuối phiên** — Ghi job, run_id, SHA, trạng thái, số mẫu đúng/tổng, lỗi, thời gian GPU thực đo, dung lượng đã dùng, ETA còn lại, đường dẫn handoff và chính xác một lệnh chạy tiếp. Nếu không truy cập được Colab, ghi rõ phần đã test ở local và bước còn cần người dùng thao tác.

