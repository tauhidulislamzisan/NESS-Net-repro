# NESS-Net reproduction

An independent reproduction of NESS-Net, trained from scratch (no released NESS-Net checkpoints used).

- **Paper:** Y. Zheng, H. Li, S. Shu, K. Xu, M. Sarem, "NESS-Net: An NAMLab Edge-Guided and Scribble-Supervised Swin-Transformer Net for RGB-D Salient Object Detection", *IEEE TCSVT* 36(7), 2026. DOI 10.1109/TCSVT.2026.3673067.
- **Upstream code:** https://github.com/EricLie-c/NESS-Net, commit `7b3d6316` (the first commit in this repo's history that isn't mine).
- **Backbone init:** Swin-B ImageNet-22k weights `swin_base_patch4_window12_384_22k.pth` from Microsoft's official Swin release, as in the paper. `NESS_general_35.pth` and `NESS_refinement_30.pth` were **not** used.

## What I changed in the authors' code

One commit, "Make upstream code run on 1-2 GPU machines". It changes no model code, loss or hyperparameter:

| Change | Why |
|---|---|
| Removed hard-coded `CUDA_VISIBLE_DEVICES` in train.py, utils.py, test.py, mutual_stage_picsgen.py and losses/smooth_loss.py | They name GPUs on the authors' server. The one in smooth_loss.py is set on import, so it overrode the shell setting in train.py |
| `DataParallel` uses every visible GPU instead of `[0, 1]` (`utils.wrap_parallel`) | Works with 1 or 2 GPUs; on a machine with no GPU it uses a plain wrapper with the same `module.` keys |
| `--resume`, plus a `NESS_*_last.pth` checkpoint (model, optimizer, teacher) every epoch | Upstream can't resume after an interruption |
| `--refine_epoch` (default 30), `--num_workers` (default 12) | Were hard-coded; defaults unchanged |
| test.py and eval/main.py run every dataset folder | Upstream only tested LFSD and NJU2K |
| `--general_model` default `_30` → `_35`; pseudo-label default path fixed | Match the paper and README |
| Print how many Swin-B tensors loaded | `strict=False` would hide a silent load failure |
| `import onnx` removed; `pydensecrf` optional in test.py; CPU fallback; eval `--cuda` flag fixed | Install and portability fixes |

The same changes are in `repro/ness-net-repro.patch`. `repro/run_all.sh` runs the whole pipeline (general stage → pseudo-labels → refinement → test → eval) and resumes if re-run.

## Run

```bash
bash repro/run_all.sh 2>&1 | tee -a run.log
```

Data goes in `dataset/train_data/` and `dataset/test_data/` (Baidu Pan links in the upstream README).

## Hardware and results

To be filled in after training: GPU, PyTorch/CUDA versions, run time, any deviation from the paper, and the score table next to the paper's Table II.
