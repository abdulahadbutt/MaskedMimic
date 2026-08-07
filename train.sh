

# The VM image forces NCCL onto GCP's "gIB" RDMA network plugin (for A3/A3-Ultra
# nodes with dedicated RDMA NICs). This box is a single-node 8x RTX PRO 6000 machine
# with no RDMA NICs, so gIB fails to register and NCCL init errors out. Unset it so
# NCCL falls back to sockets/P2P, which is all a single-node job needs.
unset NCCL_NET
export NCCL_SOCKET_IFNAME=ens3
export LD_LIBRARY_PATH=/usr/local/nvidia/lib64:$LD_LIBRARY_PATH

# PM_MEMDEBUG=1 source train.sh
# python protomotions/train_agent.py \
#     --robot-name g1 \
#     --simulator isaaclab \
#     --experiment-path examples/experiments/masked_mimic/transformer_bm.py \
#     --experiment-name g1_masked_mimic_from_bm \
#     --motion-file output_8gpu/chunk_slurmrank.pt \
#     --expert-model-path data/pretrained_models/motion_tracker/g1-bones-deploy/last.ckpt \
#     --ngpu 8 \
#     --num-envs 1024 \
#     --batch-size 16384 \
#     --training-max-steps 10000000000000



python protomotions/train_agent.py \
    --robot-name g1 \
    --simulator isaaclab \
    --experiment-path examples/experiments/masked_mimic/transformer_bm.py \
    --experiment-name g1_masked_mimic_from_bm_lesstanh \
    --motion-file output_8gpu/chunk_slurmrank.pt \
    --expert-model-path data/pretrained_models/motion_tracker/g1-bones-deploy/last.ckpt \
    --ngpu 8 \
    --num-envs 1024 \
    --batch-size 16384 \
    --training-max-steps 10000000000000 \
    --overrides agent.distributed_sync_every_n_epochs=10 \
    --use-wandb