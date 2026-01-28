#!/bin/bash
#SBATCH --job-name=vae_train
#SBATCH --account=bgex-delta-cpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --output=logs/vae_train_%j.out
#SBATCH --error=logs/vae_train_%j.err

set -e

echo "============================================"
echo "VAE Training Job Started"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo "============================================"

# Load CUDA module
module load cuda/12.8

# Activate conda environment
source /projects/bgex/miniconda3/etc/profile.d/conda.sh
conda activate ladir

# Set environment variables
export CUDA_VISIBLE_DEVICES=0,1,2,3
export WANDB_PROJECT="ladir-vae"

# Navigate to project directory
cd /u/ezhao5/LaDiR

# Run distributed training with torchrun
python -m torch.distributed.run \
    --nproc_per_node=4 \
    --nnodes=1 \
    --master_port=29500 \
    vae/train_vae.py \
    --run_name vae_train_dartmath \
    --model_name_or_path "meta-llama/Llama-3.1-8B" \
    --lora_r 512 \
    --lora_alpha 256 \
    --lora_dropout 0.05 \
    --output_dir "/projects/bgex/ladir_checkpoints/vae" \
    --input_type "full_format" \
    --test_size 100 \
    --max_steps 30000 \
    --num_train_epochs 10 \
    --learning_rate 2e-5 \
    --lr_scheduler_type "cosine" \
    --lr_scheduler_kwargs '{"num_cycles": 1}' \
    --warmup_steps 1000 \
    --optim "adamw_torch" \
    --weight_decay 0.03 \
    --eval_strategy "no" \
    --save_strategy "steps" \
    --save_steps 5000 \
    --ddp_backend "nccl" \
    --fsdp "hybrid_shard auto_wrap" \
    --fsdp_config '{"backward_prefetch": "backward_pre", "forward_prefetch": true, "cpu_ram_efficient_loading": true, "sync_module_states": true, "transformer_layer_cls_to_wrap": ["LlamaDecoderLayer"], "use_orig_params": true, "activation_checkpointing": true}' \
    --notes "VAE training on DART-MATH dataset"

echo "============================================"
echo "VAE Training Complete"
echo "Date: $(date)"
echo "============================================"
