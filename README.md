# Probing for Arithmetic Errors in Language Models

This repository contains the code for the EMNLP 2025 paper "Probing for Arithmetic Errors in Language Models".

Links to the paper: [[arXiv]](https://arxiv.org/abs/2507.12379)


## Repository Structure

The repository is organized around several main components:  
- **generate_response_and_activation**: scripts to generate model responses and extract activations.  
- **train**: training probes on different datasets and setups.  
- **self_correction**: scripts for self-correction experiments.  
- **visualization**: scripts for visualizing probe performance.  
- **test**: scripts to evaluate trained probes.  

Below is an overview of the folder structure:

```
.
├── model.py # model definitions 
├── utils.py 
│
├── generate_response_and_activation # generate responses & activations
│ ├── get_activation_gsm8k.py # extract model activations on gsm8k dataset
│ ├── get_activation_pure.py # extract model activations on pure arithmetic dataset
│ ├── get_model_response_gsm8k.py # generate responses on gsm8k dataset
│ ├── get_model_response_pure.py # generate responses on pure arithmetic dataset
│ ├── gsm_symbolic_addition_only.json # addition-only GSM8K dataset
│ └── ...
│
├── self_correction # self-correction experiments
│ └── self_correction.py
│
├── test # probe & response evaluation scripts
│ ├── test_2_shots_probe_on_gsm8k.py # test whether probes trained on pure arithmetic data generalize
│ ├── test_pure_on_pure.py # test probes trained on pure arithmetic data
│ └── ...
│
├── train # probe training scripts
│ ├── train_probes_on_gsm8k.py
│ ├── train_probes_on_pure.py
│ └── ...
│
└── visualization # visualization utilities
├── pca_and_umap.py 
├── visualize_pure_arithmetic.py # visualize the results of test_pure_on_pure.py
├── visualize_testing_pure_on_gsm8k.py # visualize the results of test_2_shots_probe_on_gsm8k.py
└── ...

```

## Citation

If you use this code in your research, please consider citing us:

```
@inproceedings{sun-etal-2025-arithmeticerrorprobing,
    title = "Probing for Arithmetic Errors in Language Models",
    author = "Sun, Yucheng  and
      Stolfo, Alessandro  and
      Sachan, Mrinmaya",
    journal      = {CoRR},
    year         = {2025},
    url          = {https://doi.org/10.48550/arXiv.2507.12379},
}
```