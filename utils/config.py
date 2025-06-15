import yaml
import torch
import sys,os,shutil
sys.path.append(os.path.join(os.path.dirname("__file__"), '.'))
sys.path.append(os.path.join(os.path.dirname("__file__"), '..'))
from utils.random_seed import set_seed
import pandas as pd

def get_best_model_epoch(df, maximize=False):
    column1 = 'MAPE delay'
    column2 = 'MAPE area'
    c_sum = df[column1] + df[column2]
    min_row = df.loc[c_sum.idxmin()]
    epoch=int(min_row['Epochs'])
    return epoch

# def get_best_model_epoch(df, maximize=False):
#     column1 = 'MAPE'
#     min_row = df.loc[df[column1].idxmin()]
#     epoch=int(min_row['Epochs'])
#     return epoch

def load_config():
    with open("./config.yaml", 'r') as file:
        config = yaml.safe_load(file)
    if config['settings']['device'] == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:'+str(config['settings']['device']) if torch.cuda.is_available() else 'cpu')
    if not os.path.isfile(config['surrogate_model']['model_path']) or len(config['surrogate_model']['model_path'])==0:
        design_name = config["settings"]["design_name"]
        dest_path = config["settings"]["dest_path"]
        design_path=os.path.join(dest_path,design_name)
        model_path=os.path.join(design_path,"model_output")
        test_log_path = os.path.join(model_path,"logs/testLog.csv")
        try:
            test_log_df = pd.read_csv(test_log_path)        
            best_model_epoch = get_best_model_epoch(test_log_df)        
            if best_model_epoch:
                config['surrogate_model']['model_path'] = os.path.join(model_path,f"model_batch_256_epo{best_model_epoch}.pt")
        except FileNotFoundError:
            print(f"{test_log_path} not found.")
    return config, device

config,device = load_config()
set_seed(config['settings']['seed'])

design_name = config["settings"]["design_name"]
dest_path = config["settings"]["dest_path"]
design_path=os.path.join(dest_path,design_name)
scripts_output_path=os.path.join(design_path,'scripts')
os.makedirs(os.path.join(design_path,'model_output'), exist_ok=True)
os.makedirs(scripts_output_path, exist_ok=True)

shutil.copy("./config.yaml",scripts_output_path)
