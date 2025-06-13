import torch
import numpy as np
import random
import os

def set_seed(seed=33):
    random.seed(seed)       
    np.random.seed(seed)    
    torch.manual_seed(seed) 
    print(f"seed{seed}")
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)          
        torch.cuda.manual_seed_all(seed)      
        torch.backends.cudnn.deterministic = True 
        torch.backends.cudnn.benchmark = False
        print(f"gpu seed{seed}")
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ":4096:2"
    
if __name__ =="__main__":
    set_seed(33)