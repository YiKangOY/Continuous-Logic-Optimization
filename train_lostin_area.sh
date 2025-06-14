#!/bin/bash
echo "Begin"
device=$(awk -F': ' '/device/{print $2}' config.yaml)
design_name=$(awk -F': ' '/design_name/{print $2}' config.yaml)
design_index=$(awk -F': ' '/design_index/{print $2}' config.yaml)
data_folder=${design_name}_${design_index}
dest_path=$(awk -F': ' '/dest_path/{print $2}' config.yaml)
seed=$(awk -F': ' '/^  seed: [0-9]+/{print $2}' config.yaml)

python -u ./model/mtl_model/trains/train_lostin_area.py \
  --data_folder  ./dataset/epfl_sequence_dataset/${data_folder} \
  --dest_folder ${dest_path}/model_output/lostin \
  --graph_folder ./dataset/epfl_graph_dataset \
  --batch_size 256 \
  --epochs 500 \
  --device ${device} \
  --emb_dim 50 \
  --graph_emb 8 \
  --seed ${seed} \