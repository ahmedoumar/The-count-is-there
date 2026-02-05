# VLM Counting Error Probing

This repository contains code for probing and correcting counting errors in Vision Language Models (VLMs), specifically focusing on models like Qwen-VL.

## Project Structure

- **`arithmetic-error-probing/`**: Main package containing the core logic.
  - **`data/`**: dataset images and metadata.
  - **`generate_response_and_activation/`**: Scripts to generate model responses and extract internal activations.
  - **`train/`**: Scripts to train various probes (Ridge, MLP, Logistic, Circular) and error detectors.
  - **`self_correction/`**: Scripts to perform self-correction using the trained error detectors.
  - **`visualization/`**: Tools for visualizing probing results and error correction performance.
- **`run_pipeline.sh`**: The main entry point script to run the entire pipeline from data generation to self-correction.

## Usage

### Prerequisites

Ensure you have a Python environment set up with the necessary dependencies (PyTorch, Transformers, etc.).

### Running the Pipeline

The primary way to run the experiments is using the provided shell script:

```bash
./run_pipeline.sh
```

This script performs the following steps:
1.  **Get Activations**: Generates model responses and captures hidden states.
2.  **Train Probes**: Trains standard probes (Ridge, MLP, Logistic, Circular).
3.  **Train Error Detectors**: Trains specific error detectors.
4.  **Self-Correction**: Uses the error detectors to guide the model to correct its outputs.

### Configuration

You can modify variables in `run_pipeline.sh` to change the model, dataset, or batch size:

```bash
MODEL_ID="Qwen/Qwen3-VL-8B-Instruct"
DATASET_NAME="sing_col_sing_shape"
BATCH_SIZE=1
```

## Data

The `data` directory contains the image datasets used for the counting tasks. Each subfolder (e.g., `sing_col_sing_shape`) typically contains an `images` folder and a `metadata.jsonl` file.
