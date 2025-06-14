import os
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchtext.data import Field, TabularDataset

class DataManager:
    def __init__(self, data_folder, device,padding_num=79,sequence_length=20,max_command_index=6):
        self.data_folder = data_folder
        self.device = device
        self.padding_num=padding_num
        self.sequence_length=sequence_length
        self.max_command_index=max_command_index

        self.area_field = Field(sequential=False, use_vocab=False, batch_first=True, dtype=torch.float)
        self.delay_field = Field(sequential=False, use_vocab=False, batch_first=True, dtype=torch.float)
        self.flow_field = Field(lower=True, include_lengths=True, batch_first=True)
        self.fields = [ ('flow', self.flow_field), ('delay', self.delay_field), ('area', self.area_field)]
        
    def prepare_datasets(self):
        # Load datasets
        train, valid, test = TabularDataset.splits(
            path=self.data_folder,
            train='train_min_max.csv',
            validation='valid_min_max.csv',
            test='test_min_max.csv',
            format='csv',
            fields=self.fields,
            skip_header=True
        )

        (index_train,) = TabularDataset.splits(path=self.data_folder, train='all_multi.csv', format='CSV', fields=self.fields, skip_header=True)
        self.flow_field.build_vocab(index_train, min_freq=1, specials_first = False)
        print(vars(self.flow_field.vocab))
        return train, valid, test

    def convert_to_tensors(self, dataset):
        # Variables to store field data
        flows = []
        labels=[]

        # Convert each example in the dataset to tensors
        for example in dataset.examples:
            flow_tensor, flow_length = self.flow_field.process([getattr(example, 'flow')])
            if flow_length.item()==self.sequence_length+1:
                flows.append(flow_tensor.squeeze(0)[1:])
                delay_tensor = torch.tensor([float(getattr(example, 'delay'))], dtype=torch.float)
                area_tensor = torch.tensor([float(getattr(example, 'area'))], dtype=torch.float)
                labels.append(torch.cat([delay_tensor, area_tensor]))

        # padding
        # max_len = max([f.size(0) for f in flows])
        # flows = torch.stack([torch.cat([f, torch.full((max_len - f.size(0),), self.padding_num)]) for f in flows])
        flows = torch.stack(flows)
        labels = torch.stack(labels)

        return flows.float(), labels
    
    def normalize_flows(self,flows):
        return flows/self.max_command_index

    def denormalize_flows(self,flows):
        return flows*self.max_command_index

        

if __name__ == "__main__":
    pass