import torch
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import pickle
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), '.'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from utils.config import config, device
from utils.data_manager import DataManager
# from eval_env.mtl_env import MTLEnv, env_init
from model.denoising_diffusion_pytorch.denoising_diffusion_pytorch_1d_cnn import GaussianDiffusion1D, Unet1D
from eval_env.mtl_env_cnn import MTLEnv, env_init

import time
import pandas as pd


def get_loss_fn(env, perf):
    """Create a loss function for optimization based on weights and values."""
    def loss_fn(delays, areas):
        qors=env.calculate_qor(delays, areas)
        if perf == 'QoR':
            losses = qors
        elif perf == 'Delay':
            losses = delays
        elif perf == 'Area':
            losses = areas
        else:
            raise ValueError("Invalid perf value. Must be 'QoR', 'Delay', or 'Area'.")
        return losses,qors
    return loss_fn


def main(args,env, data_manager, device):
    perf=args['performance']

    model = env.model

    unet_model = Unet1D(
        dim = 64,
        dim_mults = (1, 5),
        channels = 1
    ).to(device)

    diffusion = GaussianDiffusion1D(
        unet_model,
        seq_length = args["emb_dim"],
        command_num= args["command_num"],
        timesteps = args["timesteps"],
        objective = 'pred_noise',
        auto_normalize = False
    ).to(device)
    design_path=os.path.join(args['dest_path'],args['design_name'])
    diffusion.load_state_dict(torch.load(os.path.join(design_path, 'model_output/diffusion_model.pth'), map_location=device))
    diffusion.eval()

    # Prepare loss function
    loss_fn = get_loss_fn(env,perf)
    # Sample sequences using the diffusion model

    start_time = time.time()
    sampled_seq,losses,data = diffusion.sample(data_manager=data_manager,batch_size=args["batch_size"]*args["command_num"], loss_fn=loss_fn, surrogate_model=env, inv_eta=args['eta'],n=args['n'])
    end_time = time.time()
    sample_time = end_time - start_time

    dest_path=os.path.join(design_path,f"k_{env.k}")
    os.makedirs(dest_path, exist_ok=True)

    for key in data.keys():
        data[key] = np.array(data[key])

    # loss曲线
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Continuous Logic Synthesis with Difussion Loss Curve')
    plt.savefig(os.path.join(dest_path,f"loss_{perf}.png"))
    # plt.show()

    # PLOT
    flows=data['flow']
    pred_qors=data['pred_qor'].T
    pred_d=data['pred_d'].T
    pred_a=data['pred_a'].T

    real_delays=[]
    real_areas=[]
    real_qors=[]

    start_time = time.time()
    real_flow,real_d,real_a,real_qor=env.run_abc_multi(flows[-1],is_tensor=True,thread_num=1)
    end_time = time.time()
    abc_time = end_time - start_time

    time_data = {
        'sample_time': [sample_time],
        'abc_time': [abc_time]
    }
    time_df = pd.DataFrame(time_data)
    time_df.to_csv(os.path.join(dest_path, "time.csv"), index=False)
    print(time_df)

    real_delays.append(real_d)
    real_areas.append(real_a)
    real_qors.append(real_qor)

    real_qor=np.array(real_qors).T
    real_d=np.array(real_delays).T
    real_a=np.array(real_areas).T
    data['real_qor']=real_qor
    data['real_d']=real_d
    data['real_a']=real_a

    with open(os.path.join(dest_path, f"data_list_{perf}_with_diffusion.pkl"), 'wb') as f:
        pickle.dump(data, f)

    pred_qor = data['pred_qor']
    pred_d = data['pred_d']
    pred_a = data['pred_a']
    real_qor = data['real_qor']
    real_d = data['real_d']
    real_a = data['real_a']

    # Determine which performance metric to use for selecting the best index
    if perf == 'QoR':
        selected_real = data['real_qor'].T
        selected_pred = data['pred_qor'].T
        ylabel = 'QoR'
        pred_min_index = selected_pred[:, -1].argmin()
    elif perf == 'Delay':
        selected_real = data['real_d'].T
        selected_pred = data['pred_d'].T
        ylabel = 'Delay'
        pred_min_index = selected_pred[:, -1].argmin()
    elif perf == 'Area':
        selected_real = data['real_a'].T
        selected_pred = data['pred_a'].T
        ylabel = 'Area'
        pred_min_index = selected_pred[:, -1].argmin()
    else:
        raise ValueError("Invalid perf value. Must be 'QoR', 'Delay', or 'Area'.")
    # Extract the best real and predicted values based on the selected index
    best_real_qor = data['real_qor'][pred_min_index].item()
    best_pred_qor = data['pred_qor'].T[:, -1][pred_min_index].item()
    best_real_d = data['real_d'][pred_min_index].item()
    best_pred_d = data['pred_d'].T[:, -1][pred_min_index].item()
    best_real_a = data['real_a'][pred_min_index].item()
    best_pred_a = data['pred_a'].T[:, -1][pred_min_index].item()
    print("===========")
    print(pred_min_index)
    print(selected_real[-1],selected_pred[:,-1])
    print(best_real_qor,best_pred_qor)
    print(best_real_d,best_pred_d)
    print(best_real_a,best_pred_a)

    # Calculate the number of subplots required
    num_flows = len(selected_pred)
    cols = int(np.ceil(np.sqrt(num_flows)))
    rows = int(np.ceil(num_flows / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(7 * cols, 5 * rows), constrained_layout=True)
    if rows == 1 or cols == 1:
        axs = np.array([axs]).reshape(rows, cols)

    # Plot the data for each flow
    for index, (p_value, p_qor, p_d, p_a) in enumerate(zip(selected_pred, pred_qor.T, pred_d.T, pred_a.T)):
        ax = axs[index // cols, index % cols]
        ax.plot(p_value, label=f'Predicted {ylabel}', linestyle='-')
        # ax.plot(r_value, label=f'Real {ylabel}', linestyle='--')
        ax.scatter(p_value.shape[0], selected_real[-1][index],marker='*', color='red')

        ax.set_xlabel('Epoch', fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)

        r_q=real_qor[index].item()
        r_d=real_d[index].item()
        r_a=real_a[index].item()
        ax.set_title(
            f'Batch {index}\nLast QoR: {r_q:.3f} ({p_qor[-1]:.3f})\n'
            f'Delay: {r_d:.3f} ({p_d[-1]:.3f}) Area: {r_a:.3f} ({p_a[-1]:.3f})',
            fontsize=16
        )
        ax.legend(fontsize=12)
        ax.grid(True)

    # Turn off unused subplots
    for i in range(rows * cols):
        if i >= num_flows:
            axs[i // cols, i % cols].axis('off')

    # Set the overall figure title
    fig.suptitle(
        f"Using nn.Embedding.\nBest QoR: {best_real_qor:.3f} ({best_pred_qor:.3f})\n"
        f"Delay: {best_real_d:.3f} ({best_pred_d:.3f}) Area: {best_real_a:.3f} ({best_pred_a:.3f})",
        fontsize=20, fontweight='bold'
    )

    # Save the figure
    plt.savefig(os.path.join(dest_path, f"./result_{perf}.png"), dpi=300)
    # plt.show()




if __name__ == '__main__':
    config['continuous_logic_synthesis_with_diffusion'].update(config["settings"])
    config['continuous_logic_synthesis_with_diffusion'].update(config["diffusion"])
    config['continuous_logic_synthesis_with_diffusion'].update(config["mtl_model"])

    args=config['continuous_logic_synthesis_with_diffusion']
    data_folder=os.path.join(args["sequence_dataset_path"],args["design_name"]+"_"+args["design_index"])
    data_manager = DataManager(data_folder=data_folder,device=device)

    env = env_init(k=float(args['k']))

    main(args, env,data_manager, device)
