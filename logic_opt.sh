#!/bin/bash
echo "Begin"
device=$(awk -F': ' '/device/{print $2}' config.yaml)
design_name=$(awk -F': ' '/design_name/{print $2}' config.yaml)
design_index=$(awk -F': ' '/design_index/{print $2}' config.yaml)
data_folder=${design_name}_${design_index}
dest_path=$(awk -F': ' '/dest_path/{print $2}' config.yaml)
seed=$(awk -F': ' '/^  seed: [0-9]+/{print $2}' config.yaml)

python ./utils/prepare_data_max.py

python -u ./model/mtl_model/trains/multi_train.py \
  --data_folder  ./dataset/epfl_sequence_dataset/${data_folder} \
  --dest_folder ${dest_path}/${design_name}/model_output \
  --graph_folder ./dataset/epfl_graph_dataset \
  --lr 0.0005 \
  --batch_size 256 \
  --epochs 500 \
  --device ${device} \
  --if_std 0 \
  --model MTF_2_WITHOUT_GNN \
  --mode both \
  --layer_num 2 \
  --num_heads 4 \
  --emb_dim 50 \
  --graph_emb 8 \
  --seed ${seed} \

python ./model/denoising_diffusion_pytorch/trains/train_diffusion_model.py

python ./continuous_logic_synthesis/continuous_logic_synthesis_with_diffusion.py

python ./utils/get_result.py

python ./continuous_logic_synthesis/continuous_logic_synthesis_without_diffusion.py

python ./utils/tsne.py