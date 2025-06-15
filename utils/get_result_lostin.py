import yaml
import subprocess
from multiprocessing import Process, Queue, Lock
import time
import pandas as pd
import os
import pickle
import numpy as np
import sys
sys.path.append(os.path.join(os.path.dirname("__file__"), '.'))
sys.path.append(os.path.join(os.path.dirname("__file__"), '..'))
from utils.config_lostin import config

def get_best_result(data,perf,opt_perf):
    # Determine which performance metric to use for selecting the best index
    if perf == 'QoR':
        selected_real = data[opt_perf].T
        ylabel = 'QoR'
    elif perf == 'Delay':
        selected_real = data[opt_perf].T
        ylabel = 'Delay'
    elif perf == 'Area':
        selected_real = data[opt_perf].T
        ylabel = 'Area'
    else:
        raise ValueError("Invalid perf value. Must be 'QoR', 'Delay', or 'Area'.")
    pred_min_index = selected_real[0].argmin()

    best_real_qor = data['real_qor'][pred_min_index].item()
    best_real_d = data['real_d'][pred_min_index].item()
    best_real_a = data['real_a'][pred_min_index].item()
    return best_real_a,best_real_d,best_real_qor

def main():    
    design_name=config["settings"]["design_name"]    
    design_index=config["settings"]["design_index"]    
    performance = config["settings"]["performance"]
    k_value = config["continuous_logic_synthesis_with_diffusion"]["k"]
    dest_path = config["settings"]["dest_path"]
    design_path=os.path.join(dest_path,design_name)
    output_path=os.path.join(design_path,f"k_{k_value}")

    temp={"design":[],"area_k":[],"delay_k":[],"area":[],"delay":[],"area_sample_time":[],"area_abc_time":[],"delay_sample_time":[],"delay_abc_time":[]}
    best_real_a=float("inf")
    best_real_d=float("inf")
    best_real_a_k=None
    best_real_d_k=None
    best_real_a_sample_time=None
    best_real_d_sample_time=None
    best_real_a_abc_time=None
    best_real_d_abc_time=None
    with open(os.path.join(design_path,f"k_{k_value}", f"data_list_{performance}_with_diffusion.pkl"), 'rb') as f:
        data = pickle.load(f)
    real_a,_,_=get_best_result(data,performance,'real_a')
    _,real_d,_=get_best_result(data,performance,'real_d')
    if real_a<best_real_a:
        best_real_a=real_a
        best_real_a_k=str(k_value)
        df_a_time=pd.read_csv(os.path.join(output_path, "time.csv"))
        best_real_a_sample_time=df_a_time.iloc[0]["sample_time"]
        best_real_a_abc_time=df_a_time.iloc[0]["abc_time"]
        
    if real_d<best_real_d:
        best_real_d=real_d
        best_real_d_k=str(k_value)
        df_d_time=pd.read_csv(os.path.join(output_path, "time.csv"))
        best_real_d_sample_time=df_d_time.iloc[0]["sample_time"]
        best_real_d_abc_time=df_d_time.iloc[0]["abc_time"]

        temp["design"].append(design_name)        
        temp["area_k"].append(best_real_a_k)
        temp["delay_k"].append(best_real_d_k)
        temp["area"].append(best_real_a)
        temp["delay"].append(best_real_d)    
        temp['area_sample_time'].append(best_real_a_sample_time)
        temp['area_abc_time'].append(best_real_a_abc_time)
        temp['delay_sample_time'].append(best_real_d_sample_time)
        temp['delay_abc_time'].append(best_real_d_abc_time)
    df = pd.DataFrame(temp)
    df['average_sample_time'] = (df['area_sample_time'] + df['delay_sample_time']) / 2
    df['average_abc_time'] = (df['area_abc_time'] + df['delay_abc_time']) / 2
    df.to_csv(os.path.join(output_path,"./best_result.csv"), index=False)

if __name__ == "__main__":
    main()