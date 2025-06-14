### Libraries
import numpy as np
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd
import torch

# Preliminaries
# torchtext 0.6.0
from torchtext.data import Field, TabularDataset, BucketIterator
from torch.utils.tensorboard import SummaryWriter   

# Models
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch.nn.functional as F
from torch.nn import ReLU, Linear, BatchNorm1d, ModuleList

# Training
import torch.optim as optim

# Evaluation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# graph loading dependency
from torch_geometric.data import DataLoader
import sys
sys.path.insert(0, './model/mtl_model/utils')

from dataset_pyg import PygGraphPropPredDataset
from gnn import GNN

### dir
import os
#data_folder = 'lstm/data_area_transductive_standard'
destination_folder = 'dist_model_ckt/test'

import random

# # Hybrid model
# class Hybridmodel(nn.Module):
#     def __init__(self, input_dim, emb_dim, hidden_dim=128, graph_emb=11):
#         super(Hybridmodel, self).__init__()

#         self.embedding = nn.Embedding(input_dim, emb_dim)
#         self.lstm = nn.LSTM(input_size=emb_dim, hidden_size=hidden_dim, num_layers=3,
#                             batch_first=True, bidirectional=True)

#         self.linear = nn.ModuleList([
#             nn.Linear(hidden_dim * 2, 200),  # 双向LSTM输出维度是hidden_dim的两倍
#             nn.Linear(200, 100),
#             nn.Linear(100, 1)
#         ])

#         self.norm = nn.ModuleList([
#             nn.BatchNorm1d(200),
#             nn.BatchNorm1d(100)
#         ])

#     def forward(self, text, text_len, graph_batch, skip_embedding=False):
#         if not skip_embedding:
#             text_emb = self.embedding(text)
#         else:
#             text_emb = text

#         # packed_input = nn.utils.rnn.pack_padded_sequence(text_emb, text_len, batch_first=True, enforce_sorted=False)
#         output, _ = self.lstm(text_emb)
#         # output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)

#         out = output[:, -1, :]

#         flow_fea = F.relu(self.norm[0](self.linear[0](out)))
#         flow_fea = F.dropout(flow_fea, p=0.4, training=self.training)

#         flow_fea = F.relu(self.norm[1](self.linear[1](flow_fea)))
#         flow_fea = F.dropout(flow_fea, p=0.4, training=self.training)

#         flow_out = self.linear[2](flow_fea)
#         flow_out = torch.squeeze(flow_out, 1)

#         return flow_out, text_emb

# class Hybridmodel(nn.Module):
#     def __init__(self, input_dim, emb_dim, hidden_dim=64, graph_emb=11):
#         super(Hybridmodel, self).__init__()

#         self.embedding = nn.Embedding(input_dim, emb_dim)
#         self.lstm = nn.LSTM(input_size=emb_dim, hidden_size=hidden_dim, num_layers=2,
#                             batch_first=True, bidirectional=False)

#         # self.gmodel = GNN(gnn_type = 'gin', num_tasks = 1, num_layer = 2, emb_dim = graph_emb, drop_ratio = 0.5, virtual_node = False)

#         self.linear=ModuleList()
#         self.linear.append(Linear(hidden_dim, 100))
#         # self.linear.append(Linear(hidden_dim + graph_emb, 100))
#         self.linear.append(Linear(100,100))
#         self.linear.append(Linear(100,1))

#         # self.norm=ModuleList()
#         # self.norm.append(BatchNorm1d(100))
#         # self.norm.append(BatchNorm1d(100))


#     def forward(self, text, text_len, graph_batch,skip_embedding=False):
#         if not skip_embedding:
#             text_emb = self.embedding(text)
#         else:
#             text_emb = text
#         text_emb = self.embedding(text)
#         output, _ = self.lstm(text_emb)

#         # packed_output, _ = self.lstm(packed_input)
#         # packed_input = pack_padded_sequence(text_emb, text_len, batch_first=True, enforce_sorted=False)
#         # packed_output, _ = self.lstm(packed_input)
#         # output, _ = pad_packed_sequence(packed_output, batch_first=True)

#         out = output[:, -1, :]
#         combined_emb=out
#         # g_emb = self.gmodel(graph_batch)
#         # combined_emb = torch.cat((out, g_emb[text[:,0]-7]),1)

#         flow_fea=F.relu(self.linear[0](combined_emb))
#         # flow_fea=self.norm[0](flow_fea)
#         # flow_fea=F.dropout(flow_fea,p=0.4,training=self.training)

#         flow_fea=F.relu(self.linear[1](flow_fea))
#         # flow_fea=self.norm[1](flow_fea)
#         # flow_fea=F.dropout(flow_fea,p=0.4,training=self.training)

#         flow_out=self.linear[2](flow_fea)
#         flow_out = torch.squeeze(flow_out, 1)

#         return flow_out, text_emb
class Hybridmodel(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim=64, graph_emb=11):
        super(Hybridmodel, self).__init__()

        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.lstm = nn.LSTM(input_size=emb_dim, hidden_size=hidden_dim, num_layers=2,
                            batch_first=True, bidirectional=False)

        # self.gmodel = GNN(gnn_type = 'gin', num_tasks = 1, num_layer = 2, emb_dim = graph_emb, drop_ratio = 0.5, virtual_node = False)

        self.linear=ModuleList()
        # self.linear.append(Linear(hidden_dim + graph_emb, 100))
        self.linear.append(Linear(hidden_dim, 100))

        self.linear.append(Linear(100,100))
        self.linear.append(Linear(100,1))

        self.norm=ModuleList()
        self.norm.append(BatchNorm1d(100))
        self.norm.append(BatchNorm1d(100))


    # def forward(self, text, text_len,graph_lable, graph_batch):
    def forward(self, text,graph_lable, graph_batch,skip_embedding=False):
        
        if not skip_embedding:
            text_emb = self.embedding(text)
        else:
            text_emb=text
        # text_emb = self.embedding(text)
        output, _ = self.lstm(text_emb)

        # packed_input = pack_padded_sequence(text_emb, text_len, batch_first=True, enforce_sorted=False)
        # packed_output, _ = self.lstm(packed_input)
        # output, _ = pad_packed_sequence(packed_output, batch_first=True)
        out = output[:, -1, :]

        # g_emb = self.gmodel(graph_batch)
        # combined_emb = torch.cat((out, g_emb[text[:,0]-7]),1)
        # flow_fea=F.relu(self.linear[0](combined_emb))
        flow_fea=F.relu(self.linear[0](out))

        flow_fea=self.norm[0](flow_fea)
        flow_fea=F.dropout(flow_fea,p=0.4,training=self.training)

        flow_fea=F.relu(self.linear[1](flow_fea))
        flow_fea=self.norm[1](flow_fea)
        flow_fea=F.dropout(flow_fea,p=0.4,training=self.training)

        flow_out=self.linear[2](flow_fea)
        flow_out = torch.squeeze(flow_out, 1)

        return flow_out,text_emb

# Save Functions
def save_checkpoint(save_path, model, optimizer, valid_loss):

    if save_path == None:
        return
    
    state_dict = {'model_state_dict': model.state_dict(),
                  'optimizer_state_dict': optimizer.state_dict(),
                  'valid_loss': valid_loss}
    
    torch.save(state_dict, save_path)
    print(f'Model saved to ==> {save_path}')


def save_metrics(save_path, train_loss_list, valid_loss_list, global_steps_list):

    if save_path == None:
        return
    
    state_dict = {'train_loss_list': train_loss_list,
                  'valid_loss_list': valid_loss_list,
                  'global_steps_list': global_steps_list}
    
    torch.save(state_dict, save_path)
    print(f'Model saved to ==> {save_path}')


# Training Function

def training(model, device,
          optimizer,
          train_loader,
          valid_loader,
          graph_loader,
          num_epochs,
          eval_every,
          args,
          writer,
          criterion = nn.MSELoss(),
          file_path = destination_folder,
          best_valid_loss = float("Inf"), best_train_loss = float("Inf")):
    
    # initialize running values
    running_loss = 0.0
    valid_running_loss = 0.0
    global_step = 0
    train_loss_list = []
    valid_loss_list = []
    global_steps_list = []

    # read graphs
    for graph_batch in graph_loader:
        graph_batch = graph_batch.to(device)
    
    # training loop
    model.train()
    for epoch in range(num_epochs):
        # for ((flow, flow_len), labels), _ in train_loader:         
        for ((flow, flow_len), label_d, labels), _ in train_loader:

            labels = labels.to(device)
            # flow = flow.to(device)
            # flow = flow[:, 1:].to(device)
            # flow_len = flow_len.to("cpu")
            graph_lable=flow[:,0].to(device)
            flow = flow[:, 1:].to(device)
            flow_len = (flow_len-1).to("cpu")

            output, text_emb = model(flow, flow_len, graph_lable, graph_batch)

            # Calculate tT loss
            tensor=text_emb ** 2
            tT_loss = tensor.mean(dim=list(range(1, len(tensor.shape))))
            tT_loss = tT_loss.mean() 
            u = 0.01

            loss_0 = criterion(output, labels)
            loss = loss_0 + u * tT_loss
            # print(labels)
            # exit()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
            # update running values
            running_loss += loss.item()
            global_step += 1

            # evaluation step
            y_pred = []
            y_true = []
            relative_error = []
            flow_l = []
            design = []
            if global_step % eval_every == 0:
                model.eval()
                with torch.no_grad():                    
                    # validation loop
                    for ((flow, flow_len), label_d, labels), _ in valid_loader:
                        labels = labels.to(device)
                        graph_lable=flow[:,0].to(device)
                        flow = flow[:, 1:].to(device)                        
                        flow_len = (flow_len-1).to("cpu")
                        output, text_emb = model(flow, flow_len,graph_lable, graph_batch)
                        y_pred.extend(output.tolist())
                        y_true.extend(labels.tolist())
                        rmae = np.abs(np.divide(np.subtract(output.tolist(), labels.tolist()), labels.tolist()))
                        relative_error.extend(rmae)
                        flow_l.extend(flow_len.tolist())
                        # design.extend((flow[:,0]-7).tolist())
                        loss = criterion(output, labels)
                        valid_running_loss += loss.item()

                #OYYK
                output = pd.DataFrame({'flow_length':flow_l, 'labels': y_true, 'prediction': y_pred, 'relative error': relative_error})
                output.to_csv(file_path+'/valid_'+'epo'+str(epoch)+'.csv',index=False)
                # evaluation
                average_train_loss = running_loss / eval_every
                average_valid_loss = valid_running_loss / len(valid_loader)
                train_loss_list.append(average_train_loss)
                valid_loss_list.append(average_valid_loss)
                global_steps_list.append(global_step)

                # resetting running values
                running_loss = 0.0                
                valid_running_loss = 0.0
                model.train()

                # print progress
                print('Epoch [{}/{}], Step [{}/{}], Train Loss: {:.4f}, Valid Loss: {:.4f}'
                      .format(epoch+1, num_epochs, global_step, num_epochs*len(train_loader),
                              average_train_loss, average_valid_loss))
                
                # checkpoint
                # if best_valid_loss + best_train_loss > average_valid_loss + average_train_loss:
                best_valid_loss = average_valid_loss
                best_train_loss = average_train_loss
                save_checkpoint(file_path + '/model_batch_'+str(args.batch_size)+'_epo'+str(epoch)+'.pt', model, optimizer, best_valid_loss)
                save_metrics(file_path + '/metrics_batch_'+str(args.batch_size)+'.pt', train_loss_list, valid_loss_list, global_steps_list)
    
    save_metrics(file_path + '/metrics_batch_'+str(args.batch_size)+'.pt', train_loss_list, valid_loss_list, global_steps_list)
    print('Finished Training!')


 
def set_seed(seed=33):
    """
    设置随机种子以确保实验的可重复性。
    参数:
    seed (int): 用来初始化随机数生成器的种子。
    """
    random.seed(seed)       # Python的内置随机库
    np.random.seed(seed)    # NumPy的随机库
    torch.manual_seed(seed) # PyTorch的随机库
    print(f"seed{seed}")
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)            # PyTorch的CUDA随机库
        torch.cuda.manual_seed_all(seed)        # 如果使用多GPU，为所有GPU设置种子
        torch.backends.cudnn.deterministic = True  # 确保CUDA的行为一致性
        torch.backends.cudnn.benchmark = False     # 如果网络输入数据维度或类型上变化不大，关闭benchmark以避免系统自动寻找最快的操作
        print(f"gpu seed{seed}")
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ":4096:2"

# def testing(model,optimizer, device, test_loader, graph_loader, args):
#     from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
#     from sklearn.metrics import mean_absolute_error, mean_squared_error
#     import matplotlib.pyplot as plt

#     # Load the checkpoint
#     model.to(device)
#     model.eval()

#     # Get the graph_batch
#     for graph_batch in graph_loader:
#         graph_batch = graph_batch.to(device)
#         break  # assuming only one batch

#     y_pred = []
#     y_true = []

#     with torch.no_grad():
#         for ((flow, flow_len), labels), _ in test_loader:
#             labels = labels.to(device)
#             flow = flow.to(device)
#             # flow = flow[:, 1:].to(device)
#             flow_len = flow_len.to("cpu")
#             output,text_emb = model(flow, flow_len, graph_batch)
#             y_pred.extend(output.tolist())
#             y_true.extend(labels.tolist())

#     # Compute evaluation metrics
#     mae = mean_absolute_error(y_true, y_pred)
#     rmse = mean_squared_error(y_true, y_pred, squared=False)
#     print(f"Test MAE: {mae:.4f}")
#     print(f"Test RMSE: {rmse:.4f}")

#     # Generate the scatter plot
#     plt.figure(figsize=(8,8))
#     plt.scatter(y_true, y_pred, alpha=0.5)
#     min_val = min(min(y_true), min(y_pred))
#     max_val = max(max(y_true), max(y_pred))
#     plt.plot([min_val, max_val], [min_val, max_val], 'r--')
#     plt.xlabel('True Values')
#     plt.ylabel('Predicted Values')
#     plt.title('True vs Predicted Values')
#     plt.savefig(args.dest_folder + '/test_scatter_plot_233.png')
#     plt.show()
import re
import datetime
import joblib
import csv
def load_checkpoint(load_path, model, optimizer, device):

    if load_path==None:
        return
    
    state_dict = torch.load(load_path, map_location=device)
    print(f'Model loaded from <== {load_path}')
    
    model.load_state_dict(state_dict['model_state_dict'])
    optimizer.load_state_dict(state_dict['optimizer_state_dict'])
    
    return state_dict['valid_loss']

def testing(model,optimizer, device, test_loader, graph_loader, args):
    os.makedirs(args.dest_folder+'/logs/')
    dest_files = os.listdir(args.dest_folder)
    model_files = [f for f in dest_files if f.endswith(".pt") and f.startswith("model")]
    model_files = sorted(model_files, key=lambda s: int(re.findall(r'\d+', s)[1]))
    
    infer_f = os.listdir(args.dest_folder+'/logs/')
    infer_f = [v for v in infer_f if v.endswith('.csv') and v.startswith('infer')]
    infer_f = sorted(infer_f, key=lambda s: int(re.findall(r'\d+', s)[0]))

    #remove infer files not belong to this run
    model_indices = [int(re.findall(r'\d+', f)[1]) for f in model_files]
    infer_f_indices = [int(re.findall(r'\d+', f)[0]) for f in infer_f]
    for idx in infer_f_indices:
        if idx not in model_indices:
            os.remove(args.dest_folder+'/logs/'+infer_f[idx])

    if len(infer_f) > 0:
        infer_idx = int(re.findall(r'\d+', infer_f[-1])[0])
        max_idx = 0
        for idx in range(len(model_files)):
            epoch_idx = int(re.findall(r'\d+', model_files[idx])[1])
            if epoch_idx > max_idx:
                max_idx = epoch_idx +1
        model_files = model_files[max_idx:len(model_files)]
        print(model_files)
    else:
        with open(args.dest_folder+'/logs/'+'/testLog.csv', 'w') as f:
            writer = csv.writer(f)
            writer.writerow(["Epochs", "MAPE"])
        
    
    for file in model_files:
        load_checkpoint(args.dest_folder + '/'+file, model, optimizer, device)
        y_pred = []
        y_true = []
        relative_error = []
        flow_l = []
        design = []

        for graph_batch in graph_loader:
            graph_batch = graph_batch.to(device)
        global_steps= 0
        model.eval()
        with torch.no_grad():
            for ((flow, flow_len), label_d, labels), _ in test_loader:
                labels = labels.to(device)

                graph_lable=flow[:,0].to(device)
                flow = flow[:, 1:].to(device)
                flow_len = (flow_len-1).to("cpu")

                output, text_emb = model(flow, flow_len, graph_lable, graph_batch)
                output = output.tolist()
                labels = labels.tolist()

                y_pred.extend(labels)
                y_true.extend(labels)
                rmae = np.abs(np.subtract(output, labels))
                relative_error.extend(rmae)
                
                flow_l.extend(flow_len.tolist())
                design.extend((graph_lable-7).tolist())
            global_steps+=1
        # tb_writer.add_scalars(args.dest_folder+"/test_MAPE", {'MAPE delay': np.mean(relative_error_d), 'MAPE area': np.mean(relative_error_a)}, global_steps)
        output = pd.DataFrame({'design_name':design, 'flow_length':flow_l, 'label': y_true, 'prediction': y_pred, 'relative error': relative_error})
        output.to_csv(args.dest_folder+'/logs/'+'infer_epo'+str(int(re.findall(r'\d+', file)[1]))+'.csv',index=False)
        print('relative error', np.mean(relative_error))
        with open(args.dest_folder+'/logs/'+'/testLog.csv', 'a') as f:
            writer = csv.writer(f)
            writer.writerow([int(re.findall(r'\d+', file)[1]), np.mean(relative_error)])
    # Generate the scatter plot
    plt.figure(figsize=(8,8))
    plt.scatter(y_true, y_pred, alpha=0.5)
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--')
    plt.xlabel('True Values')
    plt.ylabel('Predicted Values')
    plt.title('True vs Predicted Values')
    plt.savefig(args.dest_folder+'/logs/'+'/test_scatter_plot.png')
    plt.show()
def main():

    # arguments
    parser = argparse.ArgumentParser(description='Customized model for flow perf prediction')
    parser.add_argument('--device', type=int, default=0, help='which gpu to use if any (default: 0)')
    parser.add_argument('--batch_size', type=int, default=32, help='input batch size for training (default: 32)')
    parser.add_argument('--epochs', type=int, default=1, help='number of epochs to train (default: 300)')
    parser.add_argument('--emb_dim', type=int, default=20, help='dimensionality of input embedding of transformations')
    parser.add_argument('--graph_emb', type=int, default=32, help='dimensionality of hidden units in GNNs')
    parser.add_argument('--dest_folder', type=str)
    parser.add_argument('--data_folder', type=str)
    parser.add_argument('--graph_folder', type=str)
    parser.add_argument('--seed', type=int, help="random seed")
    args = parser.parse_args()
    
    if args.seed is not None:
        set_seed(args.seed)

    data_folder = args.data_folder
    destination_folder = args.dest_folder
    graph_folder=args.graph_folder
    #create dest folders
    if os.path.exists(destination_folder):
        pass
    else:
        os.makedirs(destination_folder)
    writer = SummaryWriter()
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")

    # Load graphs
    pyg_dataset = PygGraphPropPredDataset(root = graph_folder, name = 'vgraph')
    graph_loader = DataLoader(pyg_dataset, batch_size=32, shuffle=False)

    # Fields
    # area_field = Field(sequential=False, use_vocab=False, batch_first=True, dtype=torch.float)
    # flow_field = Field(lower=True, include_lengths=True, batch_first=True)
    # fields = [ ('flow', flow_field), ('area', area_field)]

    delay_field = Field(sequential=False, use_vocab=False, batch_first=True, dtype=torch.float)
    area_field = Field(sequential=False, use_vocab=False, batch_first=True, dtype=torch.float)
    flow_field = Field(lower=True, include_lengths=True, batch_first=True)
    fields = [('flow', flow_field), ('delay', delay_field),('area', area_field)]

    # TabularDataset
    print('Data loading from: {}'.format(data_folder))
    train, valid, test = TabularDataset.splits(path=data_folder, train='train_min_max.csv', validation='valid_min_max.csv', test='test_min_max.csv',
                                           format='CSV', fields=fields, skip_header=True)

    # Iterators
    # train_iter = BucketIterator(train, batch_size=args.batch_size, sort_key=lambda x: len(x.flow), device=device, sort=True, sort_within_batch=True)
    # valid_iter = BucketIterator(valid, batch_size=args.batch_size, sort_key=lambda x: len(x.flow), device=device, sort=True, sort_within_batch=True)
    # test_iter = BucketIterator(test, batch_size=args.batch_size, sort_key=lambda x: len(x.flow), device=device, sort=True, sort_within_batch=True)
    train_iter = BucketIterator(train, batch_size=args.batch_size, device=device, sort=False,shuffle=True)
    valid_iter = BucketIterator(valid, batch_size=args.batch_size, device=device, sort=False,shuffle=True)
    test_iter = BucketIterator(test, batch_size=args.batch_size, device=device, sort=False,shuffle=True)

    (index_train,) = TabularDataset.splits(path=data_folder, train='all_multi.csv', 
                                           format='CSV', fields=fields, skip_header=True)
    flow_field.build_vocab(index_train, min_freq=1, specials_first = False)
    print(vars(flow_field.vocab))

    # Vocabulary
    # flow_field.build_vocab(train, min_freq=1, specials_first = False)
    # print(vars(flow_field.vocab))

    learning_rate=0.0005
    weight_decay=2e-6

    model = Hybridmodel(input_dim=len(flow_field.vocab), emb_dim=args.emb_dim, graph_emb=args.graph_emb).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    training(model = model, device = device, optimizer = optimizer, \
        train_loader = train_iter, valid_loader = valid_iter, graph_loader = graph_loader, writer = writer, eval_every = len(train_iter), \
            num_epochs=500, args = args, file_path=destination_folder)
    
    # checkpoint = torch.load("/data/xiaofeiyu/Inverse_baseline/InverseDesignCommand_scale_step500_seed33_temp_Rounding_embedding_multi_time_batch30_x0/diffussion_generative_inverse_design/results/hyp_a7_8_21_1_seed33_batch10/model_output/run_multi_modelMTF_layer2_lr0.0005_batch256_gemb8_emb50_std0_epo500_num_heads4/model_batch_256_epo499.pt", map_location=device)
    # model.load_state_dict(checkpoint['model_state_dict'])

    testing(model = model,optimizer=optimizer, device = device, test_loader = test_iter, graph_loader = graph_loader, args = args)
    
if __name__ == "__main__":
    main()