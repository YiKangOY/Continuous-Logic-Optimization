import os
import sys
import pickle
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.autograd import grad
import json

# Append paths for importing modules
sys.path.append(os.path.join(os.path.dirname("__file__"), '.'))
sys.path.append(os.path.join(os.path.dirname("__file__"), '..'))

from utils.config import config, device
from utils.data_manager import DataManager
from eval_env.mtl_env import env_init


def main(args, env, data_manager, device):    
    num_iterations = args["num_iterations"]
    eta = args["eta"]
    with open(os.path.join(args['dest_path'],args['design_name'],"k_"+str(args["k"]),"data_list_QoR_with_diffusion.pkl"), 'rb') as f:
        data = pickle.load(f)
    initial_embedding = json.loads(data['x_embedding'][0])
    print(initial_embedding)
    x_embedding = torch.tensor(initial_embedding,requires_grad=True).to(device)
    x_embedding = torch.tensor(initial_embedding,requires_grad=True)

    pbar = tqdm(total=num_iterations, desc="Initializing", unit="iteration")
    data_list = {
        "flow": [], "pred_d": [], "pred_a": [], "pred_qor": [],
        "real_d": [], "real_a": [], "real_qor": [], "loss": [],"x_embedding":[]
    }
    
    for i in range(num_iterations):
        with torch.enable_grad():
            x_embedding_data = json.dumps(x_embedding.cpu().detach().tolist())
            x_embedding = x_embedding.detach().requires_grad_()
            output = env.run_mtl(x_embedding, skip_embedding=True)  # Ensure this supports batch size
            res_d, res_a = env.denomalize_data(output[0], output[1])
            res_q = env.calculate_qor(res_d, res_a)
            loss = res_q.mean()  # Take the mean or sum as necessary for batch loss
            grad_design = grad(loss, x_embedding)[0]
        print(x_embedding)

        x_embedding = x_embedding - 1e6 * grad_design

        print('-----------------')
        
        data_list['x_embedding'].append(x_embedding_data)
        # data_list['flow'].append(x_reversed.numpy())  # Append the entire batch
        data_list['pred_d'].append(res_d.detach().numpy())
        data_list['pred_a'].append(res_a.detach().numpy())
        data_list['pred_qor'].append(res_q.detach().numpy())
        data_list['loss'].append(loss.detach().numpy())
        
        pbar.update(1)

    pbar.close()

    
    for key in data_list.keys():
        data_list[key] = np.array(data_list[key])

    # Save data_list
    with open(os.path.join(args["dest_path"],args["design_name"],"k_"+str(args["k"]), "data_list_without_diffusion.pkl"), 'wb') as f:
        pickle.dump(data_list, f)


if __name__ == '__main__':
    config['continuous_logic_synthesis_without_diffusion'].update(config["continuous_logic_synthesis_with_diffusion"])
    config['continuous_logic_synthesis_without_diffusion'].update(config["settings"])
    args=config['continuous_logic_synthesis_without_diffusion']
    data_folder=os.path.join(args["sequence_dataset_path"],args["design_name"]+"_"+args["design_index"])
    data_manager = DataManager(data_folder=data_folder,device=device)
    
    env = env_init()

    main(args, env, data_manager, device)
