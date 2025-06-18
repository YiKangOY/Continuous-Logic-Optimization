# Efficient Continuous Logic Optimization with Diffusion Model
Yikang Ouyang, Xiaofei Yu, Jiadong Zhu, Tinghuan Chen, Yuzhe Ma. In 2025 62th ACM/IEEE Design Automation Conference (DAC).

Contact: youyang929 [ $\alpha$ $\tau$ ] connect.hkust-gz.edu.cn (for anti-spam purpose, sorry for the inconvenience)

## Benchmarks
1. EPFL 15 benchmark [EPFL15](https://github.com/lsils/benchmarks)
2. ISCAS 85 Dataset [ISCAS85](https://web.eecs.umich.edu/~jhayes/iscas.restore/benchmark.html)
3. Online adder generator [Adder](https://github.com/IamFlea/AdderCircuitGenerator)
4. In-house multipliers with compressor trees.

## Environment
The required python environment is shown in `requirements.txt`, the python version is 3.9.16. Some packages are out-of-dated so you may install them mannually.
For GPU support, please refer to official channel of PyG and PyTorch and download the version that suits your CUDA version; [PyG](https://anaconda.org/pyg/pyg), [PyTorch](https://anaconda.org/pytorch/pytorch)
CUDA must be install in your computer for GPU support, our cuda version is cuda 11.7.

Opensource EDA tools needed: [yosys](https://github.com/YosysHQ/yosys), [abc](https://github.com/berkeley-abc/abc).


## Code Structure
### 1. Preprocessing RTL into graphs
    ```
    cd 0_prepare_dataset
    ./graph_dataset_gen.sh
    ```
    This will generate graph data for MAPE evaluation, the designs are listed in `0_prepare_dataset/designlist.txt`
    
### 2. Synthesizing sequences 

    You may synthesize sequences to obtain delay and area by your own, or you can directly use our synthesized sequence dataset.
    The library for synthesizing can be found in <https://github.com/scale-lab/DRiLLS/issues/10> or [LOSTIN](https://github.com/lydiawunan/LOSTIN).
    Synthesizing sequence (**This requries many cores and much time**): 
    ```
    cd 0_prepare_dataset/sequence/run_abc
    python run_abc_syn.py
    #After synthesizing with those sequences, you may merge results for each design into a single csv file
    0_prepare_dataset/sequence/process_dataset/collect_design.ipynb
    ```
    
    Alternatively, you can directly use:
    ```
    tar -zxvf designs.tar.gz
    tar -zxvf dataset.tar.gz
    ```

## Continuous Logic Optimization
### 1. Our Method

Run the following script:

```bash
./logic_opt.sh
```

This script performs the following steps:

- Pre-process the dataset  
- Train a [MTL model](https://github.com/YiKangOY/Open-ASAP)  
- Train a diffusion model  
- Run continuous logic optimization using the diffusion model  
- Retrieve results  
- Run continuous logic optimization **without** the diffusion model
- Run t-SNE visualization  

Configuration parameters are specified in `config.yaml`.

### 2. Baseline: [LOSTIN](https://github.com/lydiawunan/LOSTIN) and [CNN](https://github.com/ycunxi/FLowGen-CNNs-DAC18)

Run the following script:

```bash
./logic_opt_lostin.sh
./logic_opt_cnn.sh
```

This script performs the following steps:

- Pre-process the dataset  
- Train a LOSTIN/CNN model  
- Train a diffusion model  
- Run continuous logic optimization using the diffusion model  
- Retrieve results from the diffusion-based optimization  

Configuration parameters are specified in `config_lostin.yaml` and `config_cnn.yaml`.

## Citation
If you find our work helpful, please consider cite our work:
```
@INPROCEEDINGS{Ouyang2025DAC,
  author={Ouyang, Yikang and Yu, Xiaofei and Zhu, Jiadong and Chen, Tinghuan and Ma, Yuzhe},
  booktitle={2025 62th ACM/IEEE Design Automation Conference (DAC)}, 
  title={Efficient Continuous Logic Optimization with Diffusion Model}, 
  year={2025},
  pages={1-7},
}
```