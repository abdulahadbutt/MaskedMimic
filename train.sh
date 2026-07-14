

python protomotions/train_agent.py \
    --robot-name g1 \
    --simulator isaaclab \
    --experiment-path examples/experiments/masked_mimic/transformer_bm.py \
    --experiment-name g1_masked_mimic_from_bm \
    --motion-file output_2gpu/chunk_slurmrank.pt \
    --expert-model-path data/pretrained_models/motion_tracker/g1-bones-deploy/last.ckpt \
    --ngpu 2 --nodes 1 \
    --num-envs 1 \
    --batch-size 1 \
    --training-max-steps 10000000000000 \
    --use-slurm --use-wandb
