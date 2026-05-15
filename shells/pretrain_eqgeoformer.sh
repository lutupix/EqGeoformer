#!/usr/bin/env bash
# EqGeoformer self-supervised pre-training.
#
# Tasks trained jointly (configurable via lambda weights):
#   1. Graph-level energy regression  (λ_reg)      — default ON
#   2. 3D coordinate denoising        (λ_denoise)  — default ON
#   3. Masked atom prediction         (λ_mask)     — default OFF
#   4. Cross-view contrastive         (λ_contrast) — default OFF
#
# Usage:
#   bash pretrain_eqgeoformer.sh
#   data_path=./datasets save_path=./logs/eqgeoformer_pretrain bash pretrain_eqgeoformer.sh
#
# Environment variables (all optional, defaults shown):
#   lr, end_lr, warmup_steps, total_steps, layers, hidden_size, ffn_size,
#   num_head, batch_size, update_freq, seed, clip_norm,
#   data_path, save_path, dropout, act_dropout, attn_dropout,
#   weight_decay, droppath_prob, noise_scale, mode_prob,
#   mask_ratio, lambda_reg, lambda_mask, lambda_denoise, lambda_contrast,
#   contrastive_temperature, contrast_proj_dim, num_atoms_vocab,
#   num_workers, disable_validation, use_cpu
#
ulimit -c unlimited

[ -z "${lr}" ]               && lr=2e-4
[ -z "${end_lr}" ]           && end_lr=1e-9
[ -z "${warmup_steps}" ]     && warmup_steps=30000
[ -z "${total_steps}" ]      && total_steps=300000
[ -z "${layers}" ]           && layers=8
[ -z "${hidden_size}" ]      && hidden_size=768
[ -z "${ffn_size}" ]         && ffn_size=768
[ -z "${num_head}" ]         && num_head=32
[ -z "${batch_size}" ]       && batch_size=512
[ -z "${update_freq}" ]      && update_freq=1
[ -z "${num_workers}" ]      && num_workers=16
[ -z "${seed}" ]             && seed=1
[ -z "${clip_norm}" ]        && clip_norm=5
[ -z "${data_path}" ]        && data_path='./datasets/pcq-pos'
[ -z "${save_path}" ]        && save_path='./logs/eqgeoformer_pretrain'
[ -z "${dropout}" ]          && dropout=0.0
[ -z "${act_dropout}" ]      && act_dropout=0.1
[ -z "${attn_dropout}" ]     && attn_dropout=0.1
[ -z "${weight_decay}" ]     && weight_decay=0.0
[ -z "${sandwich_ln}" ]      && sandwich_ln="false"
[ -z "${droppath_prob}" ]    && droppath_prob=0.1
[ -z "${noise_scale}" ]      && noise_scale=0.1
[ -z "${mode_prob}" ]        && mode_prob="0.2,0.2,0.6"
[ -z "${dataset_name}" ]     && dataset_name="PCQM4M-LSC-V2-3D"
[ -z "${num_3d_bias_kernel}" ] && num_3d_bias_kernel=128
# Pre-training-specific
[ -z "${mask_ratio}" ]            && mask_ratio=0.15
[ -z "${lambda_reg}" ]            && lambda_reg=1.0
[ -z "${lambda_mask}" ]           && lambda_mask=0.0
[ -z "${lambda_denoise}" ]        && lambda_denoise=1.0
[ -z "${lambda_contrast}" ]       && lambda_contrast=0.0
[ -z "${contrastive_temperature}" ] && contrastive_temperature=0.1
[ -z "${contrast_proj_dim}" ]     && contrast_proj_dim=256
[ -z "${num_atoms_vocab}" ]       && num_atoms_vocab=512
[ -z "${holdout_ratio}" ]         && holdout_ratio=0.0909

# Wandb logging
[ -z "${wandb_project}" ]        && wandb_project="eqgeoformer-pretrain"

# FP16 disabled by default (vector stream operations overflow in fp16)
# Set fp16_args="--fp16" to enable
[ -z "${fp16_args}" ]            && fp16_args=""
[ -z "${use_cpu}" ]              && use_cpu="false"
if [[ "${use_cpu}" == "true" ]]; then
  cpu_args="--cpu"
else
  cpu_args=""
fi
[ -z "${disable_validation}" ]   && disable_validation="false"
if [[ "${disable_validation}" == "true" ]]; then
  validation_args="--disable-validation"
else
  validation_args=""
fi

[ -z "${MASTER_PORT}" ]          && MASTER_PORT=10086
[ -z "${OMPI_COMM_WORLD_SIZE}" ] && OMPI_COMM_WORLD_SIZE=1

echo -e "\n\n"
echo "==================================MP==========================================="
if [[ "${use_cpu}" == "true" ]]; then
  [ -z "${n_gpu}" ] && n_gpu=1
else
  [ -z "${n_gpu}" ] && n_gpu=$(nvidia-smi -L | wc -l)
fi
echo "n_gpu: ${n_gpu}"
echo "MASTER_PORT: ${MASTER_PORT}"
echo "OMPI_COMM_WORLD_SIZE: ${OMPI_COMM_WORLD_SIZE}"

if [[ -z "${OMPI_COMM_WORLD_SIZE}" ]]; then
  ddp_options=""
else
  if (( $OMPI_COMM_WORLD_SIZE == 1 )); then
    ddp_options=""
  else
    ddp_options="--nnodes=$OMPI_COMM_WORLD_SIZE --node_rank=$OMPI_COMM_WORLD_RANK --master_addr=$MASTER_ADDR"
  fi
fi
echo "ddp_options: ${ddp_options}"
echo "==============================================================================="

hyperparams=lr-$lr-tsteps-$total_steps-wsteps-$warmup_steps-L$layers-D$hidden_size-H$num_head-BS$((batch_size*n_gpu*OMPI_COMM_WORLD_SIZE*update_freq))-SEED$seed-ns$noise_scale-lr$lambda_reg-ld$lambda_denoise-ho$holdout_ratio
save_dir=$save_path/$hyperparams
tsb_dir=$save_dir/tsb
mkdir -p $save_dir

echo "save_dir: ${save_dir}"
echo "data_path: ${data_path}"

# Build conditional flags
if ( $sandwich_ln == "true" ); then
  action_args="--sandwich-ln "
else
  action_args=""
fi

export NCCL_ASYNC_ERROR_HADNLING=1
export OMP_NUM_THREADS=1

python -m torch.distributed.launch \
    --nproc_per_node=$n_gpu \
    --master_port=$MASTER_PORT \
    $ddp_options \
    train.py \
    --user-dir $(realpath ./EqGeoformer) \
    --data-path $data_path \
    --num-workers $num_workers --ddp-backend=legacy_ddp \
    --dataset-name $dataset_name \
    --batch-size $batch_size --data-buffer-size 20 \
    $cpu_args \
    $validation_args \
    --task eqgeoformer_pretrain \
    --criterion eqgeoformer_pretrain \
    --arch eqgeoformer_pretrain \
    --num-classes 1 \
    --pretrain \
    --add-3d --num-3d-bias-kernel $num_3d_bias_kernel \
    --noise-scale $noise_scale \
    --mask-ratio $mask_ratio \
    --lambda-reg $lambda_reg \
    --lambda-mask $lambda_mask \
    --lambda-denoise $lambda_denoise \
    --lambda-contrast $lambda_contrast \
    --contrastive-temperature $contrastive_temperature \
    --contrast-proj-dim $contrast_proj_dim \
    --num-atoms-vocab $num_atoms_vocab \
    --holdout-ratio $holdout_ratio \
    --lr $lr --end-learning-rate $end_lr \
    --lr-scheduler polynomial_decay --power 1 \
    --warmup-updates $warmup_steps \
    --total-num-update $total_steps \
    --max-update $total_steps \
    --update-freq $update_freq \
    --encoder-layers $layers \
    --encoder-attention-heads $num_head \
    --encoder-embed-dim $hidden_size \
    --encoder-ffn-embed-dim $ffn_size \
    --droppath-prob $droppath_prob \
    --attention-dropout $attn_dropout \
    --act-dropout $act_dropout \
    --dropout $dropout \
    --weight-decay $weight_decay \
    --optimizer adam --adam-betas '(0.9, 0.999)' --adam-eps 1e-8 \
    $action_args \
    --clip-norm $clip_norm \
    --mode-prob $mode_prob \
    --seed $seed \
    --tensorboard-logdir $tsb_dir \
    --save-dir $save_dir \
    --keep-last-epochs 5 \
    --validate-interval 5 \
    ${fp16_args}
