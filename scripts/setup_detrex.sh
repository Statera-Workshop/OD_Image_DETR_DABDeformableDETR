#!/usr/bin/env bash
# Env detr_detrex: detrex projects (CUDA ops built with conda CUDA 12.4; system CUDA untouched)
set -eo pipefail
source "$(dirname "$0")/paths.sh"
eval "$(conda shell.bash hook)"
ENV=detr_detrex
conda env list | grep -q "^$ENV " || conda create -y -n $ENV python=3.10
conda env config vars set -n $ENV PYTHONNOUSERSITE=1 PHYSICAL_AI_ROOT=$PHYSICAL_AI_ROOT >/dev/null
conda activate $ENV
python -m pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
printf "torch==2.5.1\ntorchvision==0.20.1\nnumpy<2\n" > /tmp/cons_detrex.txt
command -v nvcc >/dev/null && nvcc --version | grep -q "12.4" || conda install -y -q -c nvidia/label/cuda-12.4.1 cuda-toolkit
export CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST="8.9" FORCE_CUDA=1
mkdir -p "$UP" "$CKPT/detrex"
[ -d "$UP/detrex" ] || git clone -q https://github.com/IDEA-Research/detrex.git "$UP/detrex"
cd "$UP/detrex" && git checkout -q e244e6c3da3e84566728c52c21fb061d23ce0e2f && git submodule update -q --init --recursive
python -m pip install -q "numpy<2" wheel ninja gdown opencv-python-headless -c /tmp/cons_detrex.txt
python -m pip install -q --no-build-isolation -e detectron2 -c /tmp/cons_detrex.txt
python -m pip install -q --no-build-isolation -e . -c /tmp/cons_detrex.txt
D=$CKPT/detrex; S=https://github.com/IDEA-Research/detrex-storage/releases/download
get(){ [ -s "$D/$1" ] || wget -q -O "$D/$1" "$2" || rm -f "$D/$1"; }
gd(){ [ -s "$D/$1" ] || gdown -q "$2" -O "$D/$1" || rm -f "$D/$1"; }
get anchor_detr_r50_50ep.pth $S/v0.3.0/anchor_detr_r50_50ep.pth
get dab_deformable_detr_r50_50ep_49AP.pth $S/v0.2.0/dab_deformable_detr_r50_50ep_49AP.pth
get deta_r50_5scale_12ep_bs8.pth $S/v0.4.0/deta_r50_5scale_12ep_bs8.pth
get converted_dn_deformable_detr_r50_50ep.pth $S/v0.1.0/converted_dn_deformable_detr_r50_50ep.pth
get h_deformable_detr_r50_two_stage_12ep_modified_train_net.pth $S/v0.4.0/h_deformable_detr_r50_two_stage_12ep_modified_train_net.pth
get focus_detr_swin_tiny_224_4scale_12ep.pth $S/v0.1.1/focus_detr_swin_tiny_224_4scale_12ep.pth
gd aligndetr_r50_12ep.pth 12xSxD_Z9KI8bejSlO1td1XcZ-Ns00rTi
gd sqr_dab_detr_r50_50ep.pth 1Zz298GPYvDfF1RjSTk1e_ZoBy3NtXxWd
if [ ! -s "$D/focus_detr_r50_4scale_12ep.pth" ]; then
  wget -q -O /tmp/fd.zip https://github.com/linxid/Focus-DETR-mindspore/releases/download/Focus-DETR/focus_detr_r50_4scale_12ep.zip \
   && unzip -o -q /tmp/fd.zip -d /tmp/fd && f=$(find /tmp/fd -name "*.pth" | head -1) && [ -n "$f" ] && cp "$f" "$D/focus_detr_r50_4scale_12ep.pth" || true
fi
(cd "$D" && sha256sum *.pth > SHA256SUMS)
python -c "import detrex, detectron2, torch; from detrex.layers import MultiScaleDeformableAttention; print('detrex ok', torch.__version__)"
echo "SETUP_DETREX_OK"
