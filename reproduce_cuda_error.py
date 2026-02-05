
import torch
import sys
import os

# Add path to model.py
sys.path.append("arithmetic-error-probing")
from model import train_logistic_probe

def reproduce():
    print("Reproducing CUDA error scenario (or verifying fix)...")
    
    # Create dummy data
    # X: 100 samples, 10 features
    X = torch.randn(100, 10)
    
    # Y: 100 samples, labels 0 to 10 (inclusive)
    # This ensures we have label '10', which triggered the original error
    Y = torch.randint(0, 11, (100,))
    
    # Ensure at least one '10' exists
    Y[0] = 10
    
    print(f"Max label in Y: {Y.max().item()}")
    
    try:
        print("Training logistic probe...")
        # This calls the modified function which should handle num_classes dynamically
        model = train_logistic_probe(X, Y, epochs=10)
        print("Training completed successfully!")
    except Exception as e:
        print(f"Training failed with error: {e}")
        # In a real CUDA environment this might cause a crash, but here we hope to see output
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    reproduce()
