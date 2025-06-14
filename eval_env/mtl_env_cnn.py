import torch
from torch_geometric.loader import DataLoader
import torch.optim as optim
from subprocess import check_output
from multiprocessing import Pool
import numpy as np
import pandas as pd
import re
import sys, os
sys.path.append(os.path.join(os.path.dirname("__file__"), '.'))
sys.path.append(os.path.join(os.path.dirname("__file__"), '..'))
from utils.config_cnn import load_config
# from model.mtl_model.utils.gnn_cross import MTFormer_MLP_2,MTFormer_MLP_2_WITHOUT_GNN
from model.mtl_model.trains.train_cnn import CNN_Regression

from model.mtl_model.utils.dataset_pyg import PygGraphPropPredDataset

def inverse_min_max_normalize(column, min_val, max_val):
    return column * (max_val - min_val) + min_val

def env_init(device="cpu", k=5, is_cnn=False):
    config,_=load_config()
    settings = config["settings"]
    data_folder = os.path.join(
        settings["sequence_dataset_path"],
        f"{settings['design_name']}_{settings['design_index']}"
    )
    
    df = pd.read_csv(os.path.join(data_folder, 'min_max.csv'))
    row = df.loc[0]
    
    normalize_data = (
        row['area_min'], 
        row['area_max'], 
        row['delay_min'], 
        row['delay_max']
    )
    
    model_path = config['diffusion']['mtl_model_path']
    design_path = settings['design_path']
    graph_path=settings['graph_dataset_path']
    model_settings=config['mtl_model']
    seq_length=settings['design_index']
    padding_num=model_settings['input_dim']-1
    
    design_index=settings['design_index']
    design_index = int(str(ord(design_index[0]) - ord('a'))+design_index[1])+7
    print(design_index,model_path)
    print(normalize_data)

    from eval_env.action_space_simple import ACTION_SPACES
    actions=ACTION_SPACES['standard']
    env = MTLEnv(model_settings,design_index,seq_length,normalize_data,model_path,design_path,graph_path,actions,device,padding_num=padding_num,k=k,is_cnn=is_cnn)

    return env

class MTLEnv:
    def __init__(self,model_settings,design_index,command_len,normalize_data,model_path,design_path,graph_path,action_space,device,padding_num=38,k=5,is_cnn=False):
        self.command_len=command_len
        self.design_index=design_index
        self.normalize_data=normalize_data
        self.device = device
        self.model_path=model_path
        self.design_path=design_path
        self.graph_path=graph_path
        self.action_space=action_space
        self.action_index = {action.act_id: index for index, action in enumerate(self.action_space)}
        self.padding_num=padding_num
        
        self.k=k
        if not is_cnn:
            self.model_settings=model_settings
            self.model,_=self.load_checkpoint(self.model_settings["input_dim"], self.model_settings["emb_dim"], self.model_settings["graph_emb"], self.model_settings["layers"], self.model_settings["num_heads"],self.model_path, device=self.device)
            self.model.eval()
            pyg_dataset = PygGraphPropPredDataset(root = self.graph_path, name = 'vgraph')
            graph_loader = DataLoader(pyg_dataset, batch_size=80, shuffle=False)
            for graph_batch in graph_loader:
                self.graph_batch = graph_batch.to(self.device)

            # resyn2
            reference_flow="b; rw; rf; b; rw; rwz; b; rfz; rwz; b"
            self.ref_flow,self.ref_delay,self.ref_area=self.run_abc(reference_flow)
            print(self.ref_flow,self.ref_delay,self.ref_area)
        # with torch.no_grad():
            # ref_flow_tensor=self.transfer_flow([self.ref_flow],True)
            # ref_d,ref_a=self.run_mtl(ref_flow_tensor)
            # print(self.denomalize_data(ref_d,ref_a))
        self.delay, self.area, self.edge, self.nd, self.lev, self.i, self.o = self.run_abc_cnn("")
        print(self.delay, self.area, self.edge, self.nd, self.lev, self.i, self.o)
        print("Finish Init")
        
    def get_cnn_metrics(self, stats):
        lines = stats.decode("utf-8").split('\n')
        
        line = lines[-2]

        ob = re.search(r'delay *= *[0-9]+.?[0-9]*', line)
        delay = float(ob.group().split('=')[1].strip())
            
        ob = re.search(r'area *= *[0-9]+.?[0-9]*', line)
        area = float(ob.group().split('=')[1].strip())

        ob = re.search(r'nd *= *[0-9]*', line)
        nd = int(ob.group().split('=')[1].strip())

        ob = re.search(r'edge *= *[0-9]*', line)
        edge = int(ob.group().split('=')[1].strip())

        ob = re.search(r'lev *= *[0-9]*', line)
        lev = int(ob.group().split('=')[1].strip())

        ob = re.search(r'i/o *= *[0-9]* */ *[0-9]*', line)
        io = ob.group().split('=')[1].strip().split('/')
        i = int(io[0])
        o = int(io[1])

        return delay, area, edge, nd, lev, i, o

    @staticmethod
    def load_checkpoint(input_dim,emb_dim,graph_emb,layers,num_heads,load_path, optimizer=None, device='cpu'):
        # model = MTFormer_MLP_2(input_dim=input_dim, emb_dim=emb_dim, graph_emb=graph_emb, layers = layers, num_heads=num_heads).to(device)
        # model = MTFormer_MLP_2_WITHOUT_GNN(input_dim=input_dim, emb_dim=emb_dim, graph_emb=graph_emb, layers = layers, num_heads=num_heads).to(device)
        # model = Hybridmodel(input_dim=input_dim, emb_dim=emb_dim, graph_emb=graph_emb).to(device)
        env = env_init(is_cnn=True)
        model = CNN_Regression(env)
        if load_path==None:
            return
        state_dict = torch.load(load_path, map_location=device)
        print(f'Model loaded from <== {load_path}')
        model.load_state_dict(state_dict['model_state_dict'])
        if optimizer:
            optimizer.load_state_dict(state_dict['optimizer_state_dict'])
        return model, optimizer

    def transfer_flow(self,flow_list,is_str=False):
        if is_str:
            flow_list = [[self.action_index[command.strip()] for command in f.strip().split(";")] for f in flow_list]
        else:
            flow_list = [f for f in flow_list]
        flow_lens = [len(flow) for flow in flow_list]
        # padding
        flow_list=[f+(25-flow_lens[i])*[self.padding_num] for i,f in enumerate(flow_list)]
        flow_tensor = torch.tensor(flow_list, device=self.device)
        return flow_tensor

    def convert_actions(self,data):
        converted_data = []
        for sublist in data:
            converted_sublist = [self.action_space[index].act_id for index in sublist]
            converted_data.append("; ".join(converted_sublist))
        return converted_data
    
    def run_abc(self,flow,is_tensor=False):
        stats = self.call_abc(self.design_path,flow)
        delay, area = self.get_metrics_abc(stats)
        return flow,delay,area

    def run_abc_cnn(self,flow,is_tensor=False):
        stats = self.call_abc(self.design_path,flow)
        return self.get_cnn_metrics(stats)

        
    def run_abc_multi(self, flows, is_tensor=False, thread_num=5):
        # Convert flows to list if they are tensors
        if is_tensor:
            flows = self.convert_actions(flows.tolist())
        
        # Cache dictionary for storing results to avoid recomputation
        cache = {}
        
        # Lists to store the results for each flow
        res_flow, res_delay, res_area, res_qor = [], [], [], []
        
        # Initialize a thread pool for parallel computation
        with Pool(thread_num) as pool:
            tasks = {}
            
            # Submit asynchronous computation tasks for each unique flow
            for flow in flows:
                if flow not in tasks:
                    tasks[flow] = pool.apply_async(self.run_abc, (flow, is_tensor))
            
            # Retrieve and cache the results after all tasks complete
            pool.close()
            pool.join()
        
        # Process results for each flow
        for flow in flows:
            if flow not in cache:
                # Cache results not previously stored
                _, delay, area = tasks[flow].get()
                cache[flow] = (delay, area)
            
            delay, area = cache[flow]  # Retrieve from cache
            
            # Store results and compute QoR
            res_flow.append(flow)
            res_delay.append(delay)
            res_area.append(area)
            res_qor.append(self.calculate_qor(delay, area))
        
        # Convert results to numpy arrays
        return np.array(res_flow), np.array(res_delay), np.array(res_area), np.array(res_qor)

    def call_abc(self,input_file, command):
        abc_binary = 'abc'
        abc_command = 'read ' + input_file + '; strash; ' + command + '; read 7nm_lvt_ff.lib; map; ps;'
        try:
            print([abc_binary, '-c', abc_command])
            proc = check_output([abc_binary, '-c', abc_command])
            return proc
        except Exception as e:
            return None

    def get_metrics_abc(self,stats):
        lines = stats.decode("utf-8").split('\n')
        print(lines)
        for i in range(len(lines)):
            if len(lines[i])>5 and lines[i][:5]=='Area ':
                break
        # line=lines[i+1].split(':')[-1].strip()
        line = lines[-2]

        ob = re.search(r'delay *= *[0-9]+.?[0-9]*', line)
        delay = float(ob.group().split('=')[1].strip())

        ob = re.search(r'area *= *[0-9]+.?[0-9]*', line)
        area = float(ob.group().split('=')[1].strip())

        return delay, area
        
    def random_generation(self, num):
        samples = set()
        while len(samples) < num:
            new_sample = tuple(np.random.randint(0, 2, self.n))
            samples.add(new_sample)
        return np.array(list(samples))

    def run_mtl(self,flow,skip_embedding=False):
        # graph_label = torch.full((flow.shape[0],), self.design_index).to(self.device)
        # output,text_emb = self.model(flow, graph_label, self.graph_batch,skip_embedding)
        padding_emb = self.model.embedding(torch.tensor([self.padding_num]).to(flow.device))
        padding_emb = padding_emb.repeat(30, 5, 1)
        flow = torch.cat([flow, padding_emb], dim=1)
        output,text_emb = self.model(flow,skip_embedding)
        return output

    def denomalize_data(self,output_d,output_a):
        # min_max
        area_min=self.normalize_data[0]
        area_max=self.normalize_data[1]
        delay_min=self.normalize_data[2]
        delay_max=self.normalize_data[3]
        output_d=inverse_min_max_normalize(output_d,delay_min,delay_max)
        output_d *= 5000
        output_a=inverse_min_max_normalize(output_a,area_min,area_max)
        output_a *= 10000
        return output_d,output_a

    def calculate_qor(self,delay,area):
        qor = self.k * delay / self.ref_delay + area / self.ref_area
        return qor

    def reverse_embedding_grad(self,embbed_data):
        # 反向查找嵌入向量对应的索引
        output_indices = []
        rev_list=[]
        for i in range(embbed_data.shape[0]):  # 遍历每个批次
            batch_output_indices = []
            batch_rev_list=[]
            for j in range(embbed_data.shape[1]):  # 遍历每个输入
                rev_0=(embbed_data[i, j] - self.model.embedding.weight).abs().sum(1)[:7]
                rev_1 = torch.zeros_like(rev_0, dtype=torch.bool)
                rev_1[torch.argmin(rev_0)] = True
                rev=rev_1.nonzero(as_tuple=False)
                # rev = ((embbed_data[i, j] - self.model.embedding.weight).abs().sum(1) < 1e-6).nonzero(as_tuple=False)
                batch_output_indices.append(rev.item())  # 获取索引的值
                batch_rev_list.append(rev_0)
            output_indices.append(batch_output_indices)
            rev_list.append(torch.stack(batch_rev_list))
        return torch.tensor(output_indices, device=self.device),torch.stack(rev_list)

if __name__ =="__main__":
    pass
