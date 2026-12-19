# COLAB_STATUS · G00 / G02 (E18b input corruption)

Status values: TODO, READY_TO_RUN, PILOT_PASS, PARTIAL, BLOCKED, VERIFIED. Plan: `docs/COLAB_GPU_PLAN.md`. Code: `MER_Full/colab/`.
Extraction succeeding says nothing about robustness: no E18b result exists yet (FL runs stay on the local CPU).

| Job | Status | Note |
|---|---|---|
| G00 | VERIFIED (local) | Index of both datasets matches the clean caches row by row; config, notebook, scripts, tests in `MER_Full/colab/` |
| G02 pilot | PILOT_PASS (Colab T4, run `g02_s42_v2_pilot`) | 32 + 32 IDs, clean + audio 10 dB + blur σ 2 + 20 % token drop; verify VERIFIED for CREMA-D and MELD |
| G02 priority | READY_TO_RUN | Needs full raw media on Drive (below) and budgets (`max_minutes`, `max_output_gb`) or `CONFIRM=True` |
| G02 full | READY_TO_RUN | Same; start after priority is verified |
| G01, G03–G06 | TODO / BACKLOG | Not started |

## 2026-12-18 · stage 1: G00 inventory and index (local, WSL CPU)

* Repo HEAD `cb6830ff25d921aa9d471bcadda93484d888c85d` (G02 code committed on top of it, local only, not pushed).
* Raw media present locally: CREMA-D 7442 `.flv` (`data/crema_raw`, SHA-256 manifest `data/crema_full_manifest.txt`),
  MELD `data/meld/MELD.Raw` (train/dev/test mp4 + CSVs). No modality is BLOCKED.
* `build_index.py` (written to `data/kltn_gpu_local/manifests/`, gitignored):
  * CREMA-D: 7440 eligible = 7440 clean rows, `name/sid/y` identical, 2 excluded (`prepare_full.EXCLUDE`), 91 clients,
    test (MTI/TAI/TIE/TSI at XX) 2175, train 5265. Sizes match the manifest. Clean cache SHA-256 `b767d09d…a0f221da`.
  * MELD: 13708 CSV rows, 13669 eligible = clean rows, `y, split, speaker, dialogue, season` identical row by row,
    39 excluded (1 without video file, 38 decode failures listed in the cache's `failed`), no duplicate
    `split/Dialogue_ID/Utterance_ID`; train 9957, dev 1105, test 2607. Clean cache SHA-256 `d9883d37…9e6cc4`.
* Tests `python -m tests.test_g02`: 0 failed, locally (before the ffmpeg pin) and on Colab (final code) (corruption maths and nesting, RNG, grid, ffmpeg pin, pilot IDs,
  extraction with an interrupted run + resume, hash-mismatch recovery, key protection, verify, local adapter).
  The local CPU pilot was stopped on request (machine busy with E15); the pilot ran on Colab instead.

## 2026-12-18 · stage 2: pilot on Colab (Colab Pro, authuser=1, Tesla T4 15 GB, 2 vCPU, 12 GB RAM)

Inputs: a private pilot pack (code, index, the 64 pilot clips, clean caches reduced to the pilot rows) uploaded to the
runtime; outputs and checkpoints on Drive `MyDrive/KLTN_colab/G02/` (runs/, handoff/, logs/). Colab environment:
Python 3.13, torch 2.14.1+cu130, transformers 5.24.1 (local cache built with torch 2.6.0, transformers 4.57.1).

**Pilot v1 (`g02_s42_v1_pilot`) — FAIL, kept as record.** CREMA-D VERIFIED, but MELD audio clean parity failed: min cosine
0.99490, mean 0.99943 (threshold 0.999). Diagnosis on the same 32 clips: GPU vs CPU on Colab identical (cosine 1.0), so
not device numerics; Colab's default imageio-ffmpeg ships ffmpeg 9.0.2, the clean caches were decoded with ffmpeg 7.0.2;
with `imageio-ffmpeg==0.6.0` (ffmpeg 7.0.2) on the T4 the MELD audio matches the cache (min cosine 0.9999999, max abs
error 1.5e-6). Fix: ffmpeg version pinned in `gpu_config.json` (`ffmpeg_version` 7.0.2), checked by `extract.py` before
any work, recorded in every condition key; the notebook installs `imageio-ffmpeg==0.6.0`.

**Pilot v2 (`g02_s42_v2_pilot`) — PILOT_PASS.** `verify.py`: CREMA-D VERIFIED, MELD VERIFIED, 0 problems; 32/32 valid,
no NaN/Inf, no duplicates, hashes and `clean_row` match.

| Dataset | Condition | cos to clean cache min / mean | max abs err | Check |
|---|---|---|---|---|
| CREMA-D | a/none/clean | 1.0 / 1.0 | 0.00098 (float16 rounding) | parity PASS |
| CREMA-D | v/none/clean | 1.0 / 1.0 | 1e-6 | parity PASS |
| CREMA-D | a/awgn/snr10 | 0.445 / 0.670 | — | SNR error 0.0 dB, silent 0 |
| CREMA-D | v/blur/sigma2 | 0.889 / 0.922 | — | |
| MELD | a/none/clean | 1.0 / 1.0 | 1e-6 | parity PASS |
| MELD | v/none/clean | 1.0 / 1.0 | 2e-6 | parity PASS |
| MELD | t/none/clean | 1.0 / 1.0 | 5e-6 | parity PASS |
| MELD | a/awgn/snr10 | 0.643 / 0.833 | — | SNR error 0.0 dB, silent 0 |
| MELD | v/blur/sigma2 | 0.782 / 0.891 | — | |
| MELD | t/drop/p0.2 | 0.966 / 0.988 | — | mean drop rate per sentence 0.227 (rounding on short sentences) |

The cosines of noisy conditions are descriptive only; no severity is chosen from them.

**Resume on Drive (real kill).** `g02_resume_test2_pilot` (MELD, shard size 8): `timeout -s KILL 25` stopped the run
after the audio shards; the rerun skipped both audio conditions (32/32 hash-checked), computed video and text, and
verify returned VERIFIED. A first attempt on CREMA-D (`g02_resume_test_pilot`) finished before the 35 s kill; its rerun
recomputed nothing (all 4 conditions skipped).

Peak GPU memory 0.44–0.53 GB. Notes: transformers 5 reports unused wav2vec2 pre-training weights (quantizer,
project_q) and a newly initialised RoBERTa pooler; neither is used (time-mean of hidden states, masked mean of the last
layer), and clean parity is exact.

## Runtime and storage estimate (measured on the T4 pilot, `colab/estimate.py`)

Per sample: CREMA-D audio decode 0.019 s + 0.028 s per condition; video decode 0.069 s + 0.019 s; MELD audio decode
0.39 s + 0.034 s; video decode 0.36 s + 0.022 s; text 0.005 s. Bytes per sample: CREMA-D audio 20.1 kB (13 layers
float16), video 2.2 kB; MELD audio 3.2 kB, text 3.2 kB, video 2.2 kB.

| Dataset | Mode / cohort | Samples | Conditions | GPU wall-clock (h) | Output (GB) |
|---|---|---|---|---|---|
| CREMA-D | priority / all | 7440 | 2 | 0.28 | 0.15 |
| CREMA-D | full / all (incl. clean control) | 7440 | 16 | 0.92 | 0.99 |
| CREMA-D | full / test_only | 2175 | 16 | 0.27 | 0.29 |
| MELD | priority / all | 13669 | 3 | 3.10 | 0.11 |
| MELD | full / all (incl. clean control) | 13669 | 21 | 4.58 | 0.72 |
| MELD | full / test_only | 3712 | 21 | 1.24 | 0.20 |

Full matrix, cohort all, both datasets: about 5.5 h on one T4 and 1.7 GB on Drive, plus staging (CREMA-D download
~0.6 GB; MELD.Raw.tar.gz ~10 GB copy and extraction, not yet measured) and model loading. MELD is decode-bound on the 2
vCPU runtime (`prepare_meld.load` decodes audio and video for each modality pass). Caveats: 32 clips per dataset; the MELD
pilot clips average 3.3 s, the throughput of the full set may differ; times exclude model loading (~10 s per encoder).

## 2026-12-18 · stage 3: raw media downloaded on Colab (no upload from the local machine)

`stage.py` now downloads from the public sources when Drive holds no copy: the CREMA-D manifest is rebuilt from the
repository's Git LFS pointers (Colab result byte-identical to the local manifest, SHA-256 `539665ef…9e973f3`, 7442
clips), the clips come through `fetch_full.py` (SHA-256 and size per clip), and `MELD.Raw.tar.gz` is downloaded with
curl (10,878,146,150 bytes, size-checked; 3 min 25 s on the Colab runtime, about 50 MB/s). Copies go to
`MyDrive/KLTN_colab/G02/raw/` (`crema_full_manifest.txt`, `MELD.Raw.tar.gz`, `crema_raw.tar` once the CREMA-D download
ends). Observed during the run: CREMA-D 2861/7442 clips after 4 min, 0 failed (occasional HTTP 500 from GitHub, retried).
The run was not watched to the end; if `crema_raw.tar` is missing on Drive, cell 1 downloads again (resumable).

## 2026-12-18 · stage 4: full run started (T4, notebook `G02_extract_full.ipynb`)

Notebook copy with `MODE='full'`, `max_minutes=480`, `max_output_gb=4`, code from `KLTN_code.zip` = commit `20aefcf`
(the run records `git_sha` as `zip:unknown`; the shard keys carry the code hash). Staging reused the Drive copies
(CREMA-D 7442 clips OK, MELD extracted); index PASS for both datasets (CREMA 7440 eligible, MELD 13669, clean cache
SHA-256 unchanged); tests 0 failed; CUDA Tesla T4. CREMA-D full: 59 shards × 16 conditions, audio ~0.28 min per shard.
Local `MELD.Raw.tar.gz` SHA-256 `a56b4407d574195cbce470d86f9c9d72fcfea59b0e34502ecd4babee4a5c613e` (Drive copies only
size-checked). Results, verification and hand-off: not yet available.

## 2026-12-19 · stage 7: local check of the hand-off (role C) PASS

- Downloaded `handoff/`, `manifests/`, `runs/` from Drive to `data/g02_handoff/` (zip 1.66 GB, not in Git). The
  Colab runtime was deleted afterwards (no compute units in use).
- `sha256sum -c` of `handoff/g02_s42_v2/checksums.sha256`: all 3191 shards OK.
- `colab/verify.py --mode full` re-run locally against the local clean caches (`--set paths.*`, report in
  `data/g02_handoff/local_verify/`): CREMA-D and MELD **VERIFIED, 0 problems**.
- Smoke `python -m experiments.smoke_g02` (protocol v2, seed 0, 3 rounds, local + fedmsplit, CREMA S1 and MELD F;
  log `data/g02_handoff/local_verify/smoke_g02.txt`): **0 failed**. `load_clean` equals `e06.load('emb')`; the
  clean (no-op) overlay covers every test row (CREMA 2175, MELD dev+test 3712), leaves training rows untouched and
  moves test predictions by at most 2.1e-5; with every noisy condition tried (CREMA a/awgn 10 and −5 dB, v/blur σ2;
  MELD t/drop 0.2, a/awgn 10 dB, v/blur σ2) the validation predictions, clients and test labels are identical to
  clean and states without the corrupted modality keep exactly the same test predictions.
- Smoke Δ Brier (own state, 3 rounds, one seed: not results): CREMA a/awgn 10 dB +0.75, −5 dB +0.86, v/blur +0.10;
  MELD t/drop +0.02, a/awgn +0.05, v/blur −0.002. The large CREMA audio shift is worth a look before E18b.
- Next (role D, local CPU): E18b with the locked protocol; G02 package is cleared for use.

## 2026-12-19 · stage 6: G02 full COMPLETE and VERIFIED (run `g02_s42_v2`)

- CREMA-D full: COMPLETE, 7440 samples, 59 shards × 16 conditions, 0 failures.
- MELD full: COMPLETE, 13669 samples, 107 shards × 21 conditions; after the resume 219 shards published in 144.8 min
  on the T4, 0 failures.
- `verify.py` (full, both datasets): every condition PASS (no FAIL line; e.g. MELD t/drop p0.1/0.2/0.3 drop rate
  0.081/0.188/0.322, v/bright x0.25 cosine to clean mean 0.915), "VERIFIED 0 problems".
- Hand-off: `MyDrive/KLTN_colab/G02/handoff/g02_s42_v2/` (manifest, checksums, jobs, failures, environment,
  verify_report, README). Shards: `MyDrive/KLTN_colab/G02/runs/g02_s42_v2/`.
- Not done yet: local check (role C) after download, adapter smoke on CREMA S1 / MELD F, then E18b on CPU (role D).

## 2026-12-19 · stage 5: full run resumed after a stop (real resume on a fresh runtime)

The user stopped the runtime on 2026-12-18 during MELD audio. Fresh T4 runtime, same notebook, *Run all*: staging
re-extracted raw media from Drive, index PASS again, tests 0 failed. CREMA-D full: **COMPLETE**, 0 shards recomputed
(all 59 × 16 shards hash-checked, 7.0 min), 0 failures. MELD full (107 shards, 21 conditions): audio shards 0–101
kept, extraction resumed at `part_00102`. Remaining: MELD audio tail, text, video (decode-bound, roughly 2 h), then
verification and hand-off. Results: not yet verified.

## 2026-12-18 · G01: IEMOCAP mirror downloaded locally (audio + text only)

On the user's request, `AbstractTTS/IEMOCAP` (Hugging Face, unofficial mirror, revision `9f1696a1…`) was downloaded to
`data/iemocap_hf/<revision>/` (1.4 GB, 3 parquet files, SHA-256 OK; not in Git). 10039 utterances, 5 sessions, soft
labels and transcripts, **no video**. Details and caveats in `PROVENANCE.md` next to the data. G01 stays BLOCKED for
A/V/T: the licence of the mirror must be confirmed by the user and video needs the official release.

## What the user must do next

Default Drive folder is now `MyDrive/KLTN_colab/G02/` (notebook `DRIVE`, config `drive_root`).
1. Upload to `MyDrive/KLTN_colab/`: `crema_full_emb.npz` (local `MER_Full/crema_full_emb.npz`) and `meld_emb.npz`
   (local `data/meld_emb.npz`).
2. Upload `data/KLTN_code.zip` (this commit's code, built locally) to `MyDrive/KLTN_colab/G02/code/`, or push and clone.
3. Open `MER_Full/colab/G02_extract.ipynb` on a GPU runtime, set `MODE='full'` (covers priority and the clean control)
   and budgets, e.g. `OVERRIDES=['max_minutes=480', 'max_output_gb=4']`, then *Run all*. Raw media need no upload.

Resume command (from `MER_Full/` on Colab):
`python colab/extract.py --config colab/gpu_config.json --dataset crema --mode full --resume --set max_minutes=480 --set max_output_gb=4`
