# G00/G02 · Input corruption before the frozen encoders (Colab GPU)

Code for jobs G00 and G02 of `docs/COLAB_GPU_PLAN.md`. FL experiments stay on the local CPU; this directory only produces
corrupted embeddings that the local adapter overlays on the clean caches. The clean caches
(`crema_full_emb.npz`, `meld_emb.npz`) are read, never written.

| File | Role |
|---|---|
| `G02_extract.ipynb` | Thin Colab notebook, cells 0–6 of the plan (config, Drive/code/inputs, index, CUDA + tests, pilot, shards, verify + hand-off) |
| `gpu_config.json` | Paths (all configurable, `{drive_root}` references), seed 42, shard size, batch sizes, models, budgets, condition grid, pilot and priority packages |
| `corrupt.py` | The corruptions: AWGN at a target SNR, Gaussian blur, grey occlusion, brightness, token deletion; SHA-256 RNG per (dataset, sample, kind, seed), nested across severities |
| `common.py` | Config, index helpers, decoders (reuse `prepare_full.audio/frames`, `prepare_meld.load`), encoders (same arithmetic as the clean scripts), atomic shard publishing |
| `stage.py` | Input check per modality and staging of raw media to the runtime disk |
| `build_index.py` | Private `samples.csv` + `<dataset>_index.json`; row-by-row match with the clean cache |
| `extract.py` | Shard extraction with resume and budgets; `jobs.csv`, `failures.csv`, per-condition `manifest.json` |
| `verify.py` | 100 % ID / hash / shape / NaN / severity checks, clean parity (cosine ≥ 0.999), hand-off export |
| `estimate.py` | ETA and storage for priority/full from the measured pilot |
| `../experiments/load_corruption.py` | Local adapter: overlay one corrupted modality on the test rows of the clean features, by sample ID |
| `../tests/test_g02.py` | CPU tests (stub encoders, synthetic media): corruptions, resume after interruption, hash-mismatch recovery, verification, adapter |

## Commands (from `MER_Full/`)

```bash
python -m tests.test_g02
python colab/build_index.py --config colab/gpu_config.json --dataset crema
python colab/extract.py --config colab/gpu_config.json --dataset crema --mode pilot --resume
python colab/verify.py --config colab/gpu_config.json --dataset crema --mode pilot
python colab/estimate.py --config colab/gpu_config.json --dataset crema --staging-min 15
python colab/extract.py --config colab/gpu_config.json --dataset crema --mode priority --resume   # needs budgets or --confirm
python colab/extract.py --config colab/gpu_config.json --dataset crema --mode full --resume       # needs budgets or --confirm
python colab/verify.py --config colab/gpu_config.json --dataset crema --mode full
```

Any config entry can be overridden: `--set paths.drive_root=/data/kltn_gpu --set device=cpu --set cpu_threads=2`.

## Layout

```
<drive_root>/manifests/{crema,meld}_samples.csv, *_index.json        private: sample IDs, no absolute paths
<drive_root>/runs/<run_id>[_pilot]/<dataset>/<mod>/<kind>/<severity>/seed_42/part_00000.npz + manifest.json
<drive_root>/runs/<run_id>[_pilot]/jobs.csv, failures.csv, environment.json, verify_report_<dataset>.json
<drive_root>/handoff/<run_id>[_pilot]/manifest.json, checksums.sha256, jobs.csv, failures.csv, environment.txt,
                                      verify_report.json, README.md
```

A shard holds `sample_id` (unicode), `clean_row` (int64), `x` (only the corrupted modality, clean dtype: CREMA-D audio
`[n,13,768]` float16 like `a_layers`, MELD audio/text `[n,768]` float32, video `[n,512]` float32), `valid` (bool) and
`info_*` (achieved SNR and silent flag, frame count and occluded area, content/dropped token counts). Read with
`allow_pickle=False`.

## Sample keys

* CREMA-D: `sample_id` = clip stem = clean `name`; `clean_row` = row of `crema_full_emb.npz`; test rows = phrases
  MTI/TAI/TIE/TSI at level XX (protocol test set).
* MELD: `sample_id` = `split/Dialogue_ID/Utterance_ID` from the original CSVs; rows follow `prepare_meld.table`, minus the
  clip without video file and the 38 clips listed in the cache's `failed` (39 excluded, reasons in the index). Every
  eligible row matches `y, split, speaker, dialogue, season` of `meld_emb.npz`; test rows = dev + test.

## Resume and safety

* Shards are written to the runtime disk, re-read, hashed, copied to Drive under a temporary name, hash-checked there,
  then renamed; the manifest is updated last. A shard is skipped only when its manifest entry, file size, SHA-256 and ID
  list all match.
* Each condition manifest carries a key (code hash, encoder revision, preprocessing, dtype, cohort IDs, seed). A run whose
  key differs refuses to write into it: change `run_id` instead. Shards of another run are never overwritten.
* `priority` and `full` run only with `max_minutes` and `max_output_gb` set, or `--confirm`; budgets are checked after
  every shard and the run stops with status PARTIAL.
