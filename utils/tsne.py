import yaml
import subprocess
from multiprocessing import Process, Queue, Lock
import time
import pandas as pd
import os
import torch
import pickle
import json
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
import sys
sys.path.append(os.path.join(os.path.dirname("__file__"), '.'))
sys.path.append(os.path.join(os.path.dirname("__file__"), '..'))
from utils.config import config, device
from eval_env.mtl_env import env_init

def main():
    design_name=config["settings"]["design_name"]    
    design_index=config["settings"]["design_index"]    
    performance = config["settings"]["performance"]
    k_value = config["continuous_logic_synthesis_with_diffusion"]["k"]
    dest_path = config["settings"]["dest_path"]
    design_path=os.path.join(dest_path,design_name)
    output_path=os.path.join(design_path,f"k_{k_value}")

    print(f"======{design_name}_{design_index}======")
    with open(os.path.join(design_path,f"k_{k_value}", f"data_list_{performance}_with_diffusion.pkl"), 'rb') as f:
        data = pickle.load(f)
    with open(os.path.join(design_path,f"k_{k_value}", f"data_list_without_diffusion.pkl"), 'rb') as f:
        data_without_diffusion = pickle.load(f)
        initial_embedding_without_diffusion = json.loads(data_without_diffusion['x_embedding'][0])
        optimized_embedding_without_diffusion = json.loads(data_without_diffusion['x_embedding'][-1])
        initial_embedding = json.loads(data['x_embedding'][0])
        optimized_embedding = json.loads(data['x_embedding'][-1])
        optimized_sequence = data['flow'][-1]

        # Batch 0
        optimized_embedding_without_diffusion=optimized_embedding_without_diffusion[0]
        initial_embedding =initial_embedding[0]
        optimized_embedding =optimized_embedding[0]
        optimized_sequence= optimized_sequence[0]

        from collections import Counter
        optimized_sequence_count = Counter(optimized_sequence)
        
        env=env_init()
        sequence=torch.tensor([[0,1,2,3,4,5,6]])
        embedding=env.model.embedding(sequence)[0].detach().cpu().tolist()
        from scipy.spatial.distance import euclidean
        distances_euclidean = []
        for i in range(len(embedding) - 1):
            dist = euclidean(embedding[i], embedding[i + 1])
            distances_euclidean.append(dist)
        # print(sum(distances_euclidean))
        # print(len(embedding))
        # print(len(optimized_embedding))

        all_embeddings = np.vstack([embedding, optimized_embedding, optimized_embedding_without_diffusion])
        p=20
        tsne = TSNE(n_components=2, perplexity=p, random_state=23)
        all_embeddings_2d = tsne.fit_transform(all_embeddings)

        plt.scatter(all_embeddings_2d[:len(embedding), 0], all_embeddings_2d[:len(embedding), 1], 
                    color='red', label='Original Embeddings', alpha=1.0)

        plt.scatter(all_embeddings_2d[len(embedding):len(embedding) + len(initial_embedding), 0], 
                    all_embeddings_2d[len(embedding):len(embedding) + len(initial_embedding), 1], 
                    color='green', label='Optimized Embeddings', alpha=0.6)

        plt.scatter(all_embeddings_2d[len(embedding) + len(initial_embedding):len(embedding) + len(initial_embedding) + len(optimized_embedding), 0], 
                    all_embeddings_2d[len(embedding) + len(initial_embedding):len(embedding) + len(initial_embedding) + len(optimized_embedding), 1], 
                    color='blue', label='Optimized Embeddings without Diffusion', alpha=0.6)

        from eval_env.action_space_simple import STD_ACTION_SPACE
        for i in range(len(embedding)):
            plt.annotate(STD_ACTION_SPACE[i].act_id, (all_embeddings_2d[i, 0], all_embeddings_2d[i, 1]), textcoords="offset points", xytext=(5, 5), ha='center')

        count_text = ", ".join([
            f"{STD_ACTION_SPACE[count].act_id}:{optimized_sequence_count[count]}" if count in optimized_sequence_count else f"{STD_ACTION_SPACE[count].act_id}:0"
            for count in range(0, 7)
        ])
        plt.text(0.5, -0.2, count_text, ha='center', va='center', fontsize=10, transform=plt.gca().transAxes)

        plt.title(f't-SNE:{design_name}_{design_index}, Euclidean:{sum(distances_euclidean)}')
        plt.xlabel('Component 1')
        plt.ylabel('Component 2')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_path,f"./tsne_p{p}.png"))
        plt.clf()

if __name__ == "__main__":
    main()
