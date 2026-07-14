# for RANK in $(seq 0 23); do
#     python data/scripts/convert_g1_csv_to_proto.py \
#         --input-dir bones-seed/g1/csv \
#         --output-dir output/chunk_$(printf '%02d' $RANK) \
#         --input-fps 120 --output-fps 30 \
#         --apply-motion-filter \
#         --robot-type g1 --euler-order xyz \
#         --num-rank 24 --slurm-rank $RANK &
# done
# wait

# for RANK in $(seq 0 23); do
#     python protomotions/components/motion_lib.py \
#         --motion-path output/chunk_$(printf '%02d' $RANK)/ \
#         --output-file output/chunk_$(printf '%02d' $RANK).pt
# done


# * For 2 gpu
# for RANK in 0 1; do
#     python data/scripts/convert_g1_csv_to_proto.py \
#         --input-dir bones-seed/g1/csv \
#         --output-dir output2gpu/chunk_$(printf '%02d' $RANK) \
#         --input-fps 120 --output-fps 30 \
#         --apply-motion-filter \
#         --robot-type g1 --euler-order xyz \
#         --num-rank 2 --slurm-rank $RANK &
# done
# wait

# for RANK in 0 1; do
#     python protomotions/components/motion_lib.py \
#         --motion-path output2gpu/chunk_$(printf '%02d' $RANK)/ \
#         --output-file output2gpu/chunk_$(printf '%02d' $RANK).gept
# done


# * For mergin 24 chunks to 8
# python scripts/merge_motion_chunks.py \
#     --input-dir output/ \
#     --output-dir output_8gpu/ \
#     --num-output-chunks 8

# * For mergin 24 chunks to 2
python scripts/merge_motion_chunks.py \
    --input-dir output/ \
    --output-dir output_2gpu/ \
    --num-output-chunks 2