import torch
import numpy as np
import json
import os
import sys

# Add the directory containing train_probes_on_counting to path so we can import
sys.path.append("/workspace/Ahmed/arithmetic-error-probing/arithmetic-error-probing/train")
sys.path.append("/workspace/Ahmed/arithmetic-error-probing/arithmetic-error-probing")

from train_probes_on_counting import prepare_error_data_for_layer, parse_response

# Mock id_to_hidden for testing without loading massive file
# We just need it to return something for the IDs we are interested in
class MockIdToHidden(dict):
    def __getitem__(self, key):
        # Return a mock tensor of shape (num_layers, embedding_size)
        # assuming 1 layer for simplicity in this test
        return torch.zeros((1, 10)) 

def test_fix():
    print("Testing fix...")
    
    # Path to the responses file
    metadata_path = "/workspace/Ahmed/arithmetic-error-probing/arithmetic-error-probing/generate_response_and_activation/Qwen3-VL-2B-Instruct_sing_col_sing_shape_responses.json"
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
        
    # Create a mock id_to_hidden that contains all ids
    id_to_hidden = MockIdToHidden()
    for item in metadata:
        id_to_hidden[item['id']] = torch.zeros((1, 10))
        
    # Call the function
    print("Calling prepare_error_data_for_layer...")
    # layer_idx = 0 because our mock only has 1 layer
    X, Y_model, Y_true, Y_binary = prepare_error_data_for_layer(id_to_hidden, 0, metadata, device="cpu")
    
    # Check Y_model values
    y_model_np = Y_model.numpy()
    
    print(f"Y_model shape: {y_model_np.shape}")
    print(f"Min value: {y_model_np.min()}")
    print(f"Max value: {y_model_np.max()}")
    
    if y_model_np.max() > 9 or y_model_np.min() < 0:
        print("FAIL: Found values outside [0, 9]")
    else:
        print("SUCCESS: All values are within [0, 9]")

if __name__ == "__main__":
    test_fix()
