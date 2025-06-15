import argparse
import torch
import matplotlib.pyplot as plt
import sys,os
sys.path.append(os.path.join(os.path.dirname("__file__"), '.'))
sys.path.append(os.path.join(os.path.dirname("__file__"), '..'))
from utils.data_manager_min_max import DataManager
from model.denoising_diffusion_pytorch.denoising_diffusion_pytorch_1d_single import Unet1D, GaussianDiffusion1D, Trainer1D, Dataset1D
from utils.config_cnn import config, device
from eval_env.mtl_env_cnn import MTLEnv


def main(args,model,data_manager,device):
    unet_model = Unet1D(
        dim = 64,
        dim_mults = (1, 5),
        channels = 1
    ).to(device)
    diffusion = GaussianDiffusion1D(
        unet_model,
        seq_length = args["emb_dim"],
        timesteps = args["timesteps"],
        objective = 'pred_noise',
        auto_normalize = False
    ).to(device)

    train, valid, test = data_manager.prepare_datasets()
    flows,labels=data_manager.convert_to_tensors(train)

    with torch.no_grad():
        flows_emb=model.embedding(flows.int())
    flows_emb = flows_emb.flatten(start_dim=0, end_dim=1).unsqueeze(1)
    # flows_emb = flows_emb.flatten(start_dim=0, end_dim=1).unique(dim=0).unsqueeze(1)

    dataset = Dataset1D(flows_emb)
    trainer = Trainer1D(
        diffusion,
        dataset = dataset,
        train_batch_size = args["train_batch_size"],
        train_lr = args["train_lr"],
        train_num_steps = args["train_num_steps"],         # total training steps
        gradient_accumulate_every = 2,    # gradient accumulation steps
        ema_decay = 0.995,                # exponential moving average decay
        amp = True,                       # turn on mixed precision
    )
    losses=trainer.train()
    torch.save(diffusion.state_dict(), os.path.join(args["dest_path"],args["design_name"],'model_output/diffusion_model.pth'))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curve')
    plt.savefig(os.path.join(args["dest_path"],args["design_name"],"diffusion_model_loss.png"))
    # plt.show()

if __name__ == "__main__":
    settings=config["settings"]
    data_folder=os.path.join(settings["sequence_dataset_path"],settings["design_name"]+"_"+settings["design_index"])
    data_manager = DataManager(data_folder=data_folder,device=device)

    model_settings=config['surrogate_model']
    model_path=config['surrogate_model']['model_path']
    model,_=MTLEnv.load_checkpoint(model_settings["input_dim"], model_settings["emb_dim"], model_settings["graph_emb"], model_settings["layers"], model_settings["num_heads"],model_path)
    model.eval()

    config['diffusion'].update(config["settings"])
    config['diffusion'].update(config["surrogate_model"])
    main(config['diffusion'],model,data_manager,device)
    