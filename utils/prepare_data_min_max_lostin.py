import pandas as pd
from tqdm import tqdm
import os
from config_lostin import config

def select_data(data,selected_index):
    new_data=data[data['flow'].str.startswith(selected_index)].reset_index(drop=True)
    return new_data

def min_max_normalize(column, min_val, max_val):
    if min_val == max_val:
        return pd.Series(1.0, index=column.index) 
    return (column - min_val) / (max_val - min_val)
    # return column / max_val
    
def get_new_dataset(dataset_name,all_multi,train_df,valid_df,test_df):
    # Min-Max
    train_df['delay'] = pd.to_numeric(train_df['delay'], errors='coerce')
    train_df['area'] = pd.to_numeric(train_df['area'], errors='coerce')
    valid_df['delay'] = pd.to_numeric(valid_df['delay'], errors='coerce')
    valid_df['area'] = pd.to_numeric(valid_df['area'], errors='coerce')
    test_df['delay'] = pd.to_numeric(test_df['delay'], errors='coerce')
    test_df['area'] = pd.to_numeric(test_df['area'], errors='coerce')

    delay_min = train_df['delay'].min()
    delay_max = train_df['delay'].max()
    area_min = train_df['area'].min()
    area_max = train_df['area'].max()
    train_df['delay'] = min_max_normalize(train_df['delay'], delay_min, delay_max)
    train_df['area'] = min_max_normalize(train_df['area'], area_min, area_max)
    valid_df['delay'] = min_max_normalize(valid_df['delay'], delay_min, delay_max)
    valid_df['area'] = min_max_normalize(valid_df['area'], area_min, area_max)
    test_df['delay'] = min_max_normalize(test_df['delay'], delay_min, delay_max)
    test_df['area'] = min_max_normalize(test_df['area'], area_min, area_max)

    if not os.path.exists(dataset_name):
        os.mkdir(dataset_name)
    all_multi.to_csv(os.path.join(dataset_name,'all_multi.csv'), index=False)
    train_df.to_csv(os.path.join(dataset_name,'train_min_max.csv'), index=False)
    valid_df.to_csv(os.path.join(dataset_name,'valid_min_max.csv'), index=False)
    test_df.to_csv(os.path.join(dataset_name,'test_min_max.csv'), index=False)
    df = pd.DataFrame({
    'delay_min': [delay_min],
    'delay_max': [delay_max],
    'area_min': [area_min],
    'area_max': [area_max]
    })
    df.to_csv(os.path.join(dataset_name,'min_max.csv'), index=False)

def main(design_name="mul8_7",design_index="e9",sequence_dataset_path='./'):    
    all_multi_path=os.path.join(sequence_dataset_path,'all_multi.csv')
    train_path=os.path.join(sequence_dataset_path,'train.csv')
    valid_path=os.path.join(sequence_dataset_path,'valid.csv')
    test_path=os.path.join(sequence_dataset_path,'test.csv')

    all_multi = pd.read_csv(all_multi_path)
    train=pd.read_csv(train_path)
    valid=pd.read_csv(valid_path)
    test=pd.read_csv(test_path)

    new_train=select_data(train,design_index)
    new_valid=select_data(valid,design_index)
    new_test=select_data(test,design_index)
    # print(new_train)
    get_new_dataset(os.path.join(sequence_dataset_path,f"{design_name}_{design_index}"),all_multi,new_train,new_valid,new_test)
    print("Sequence Dataset Init")

if __name__ == "__main__":
    settings=config["settings"]
    main(settings["design_name"],settings["design_index"],settings["sequence_dataset_path"])
    