

python protomotions/train_agent.py \
    --robot-name g1 \
    --simulator isaaclab \
    --experiment-path examples/experiments/masked_mimic/transformer_bm.py \
    --experiment-name g1_masked_mimic_from_bm \
    --motion-file output/chunk_slurmrank.pt \
    --expert-model-path data/pretrained_models/motion_tracker/g1-bones-deploy/last.ckpt \
    --ngpu 8 --nodes 3 \
    --num-envs 8192 \
    --batch-size 16384 \
    --training-max-steps 10000000000000 \
    --use-slurm --use-wandb
