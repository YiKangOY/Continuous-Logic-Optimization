#!/bin/bash
echo "Begin"
device=$(awk -F': ' '/device/{print $2}' config_cnn.yaml)
design_name=$(awk -F': ' '/design_name/{print $2}' config_cnn.yaml)
design_index=$(awk -F': ' '/design_index/{print $2}' config_cnn.yaml)
data_folder=${design_name}_${design_index}
dest_path=$(awk -F': ' '/dest_path/{print $2}' config_cnn.yaml)
seed=$(awk -F': ' '/^  seed: [0-9]+/{print $2}' config_cnn.yaml)
performance=$(awk -F': ' '/performance/{print $2}' config_cnn.yaml)

python ./utils/prepare_data_min_max.py

python -u ./model/mtl_model/trains/train_cnn.py \
  --data_folder  ./dataset/epfl_sequence_dataset/${data_folder} \
  --dest_folder ${dest_path}/model_output/run_multi_modelMTF_layer2_lr0.0005_batch256_gemb8_emb50_std0_epo500_num_heads4 \
  --graph_folder ./dataset/epfl_graph_dataset \
  --batch_size 256 \
  --epochs 500 \
  --device ${device} \
  --emb_dim 50 \
  --seed ${seed} \
  --performance ${performance}\
  
python ./model/denoising_diffusion_pytorch/trains/train_diffusion_model_cnn.py

python ./continuous_logic_synthesis/continuous_logic_synthesis_with_diffusion_cnn.py

python ./utils/get_result_cnn.py
