#!/usr/bin/env bash
# NESS-Net reproduction, full pipeline: general stage -> pseudo-labels -> refinement -> test -> eval.
# Safe to re-run after a cloud session stops: each training stage resumes from its *_last.pth.
#
# Before running:
#   1. git clone https://github.com/EricLie-c/NESS-Net && cd NESS-Net
#      git checkout 7b3d6316fab568637315751ce406c41d6b75e93a   # the commit this patch was tested on
#      git apply /path/to/ness-net-repro.patch
#   2. Put the authors' train set in ./dataset/train_data and test set in ./dataset/test_data
#      (Baidu Pan links in the README, extraction code: ness).
#   3. Run this script from the NESS-Net folder:  bash /path/to/run_all.sh 2>&1 | tee -a run.log
#
# Do NOT download the authors' NESS_general / NESS_refinement checkpoints: Prof. Zheng asked for our own training.
set -euo pipefail

CK=./checkpoints
GEN_EPOCH=${GEN_EPOCH:-35}   # paper: 35 (must be a multiple of 5: checkpoints are saved every 5 epochs)
REF_EPOCH=${REF_EPOCH:-30}   # paper: 30 (also a multiple of 5)
TRAIN_ARGS=${TRAIN_ARGS:-}   # extra train.py flags, e.g. "--batchsize 4"; leave empty to match the paper
SWIN=swin_base_patch4_window12_384_22k.pth
mkdir -p "$CK"

nvidia-smi || { echo "No GPU visible. Stop."; exit 1; }
python -c "import torch; print('torch', torch.__version__, 'GPUs:', torch.cuda.device_count())"

# ImageNet-22k Swin-B weights (official Microsoft release; the paper starts from these too)
if [ ! -f "$SWIN" ]; then
  wget -q --show-progress "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/$SWIN"
fi

# ---- Stage 1: general stage, 35 epochs on scribbles -------------------------------------
if [ ! -f "$CK/NESS_general_$GEN_EPOCH.pth" ]; then
  RESUME=""; [ -f "$CK/NESS_general_last.pth" ] && RESUME="--resume $CK/NESS_general_last.pth"
  python train.py --output_dir "$CK" --general_stage --epoch "$GEN_EPOCH" $TRAIN_ARGS $RESUME
fi

# ---- Pseudo-labels for stage 2 (general model + denseCRF) --------------------------------
N_IMG=$(ls dataset/train_data/img | wc -l)
N_PSEUDO=0
[ -d dataset/train_data/gt_refinement ] && N_PSEUDO=$(find dataset/train_data/gt_refinement -type f | wc -l)
if [ "$N_PSEUDO" -lt "$N_IMG" ]; then
  python mutual_stage_picsgen.py --model_path "$CK/NESS_general_$GEN_EPOCH.pth" --general_stage
fi

# ---- Stage 2: refinement, 30 epochs on pseudo-labels with the teacher model --------------
if [ ! -f "$CK/NESS_refinement_$REF_EPOCH.pth" ]; then
  RESUME=""; [ -f "$CK/NESS_refinement_last.pth" ] && RESUME="--resume $CK/NESS_refinement_last.pth"
  python train.py --output_dir "$CK" --general_model "$CK/NESS_general_$GEN_EPOCH.pth" --refine_epoch "$REF_EPOCH" $TRAIN_ARGS $RESUME
fi

# ---- Test on every dataset in dataset/test_data/img, then evaluate ------------------------
python test.py --model_path "$CK/NESS_general_$GEN_EPOCH.pth" --general_stage --save_dir ./results_general
python test.py --model_path "$CK/NESS_refinement_$REF_EPOCH.pth" --save_dir ./results
cd eval
python main.py --pred_root_dir ../results_general/ --save_dir ./scores_general
python main.py --pred_root_dir ../results/ --save_dir ./scores_refinement
echo "Done. Scores are in eval/scores_general and eval/scores_refinement (paper uses the adp-* columns)."
