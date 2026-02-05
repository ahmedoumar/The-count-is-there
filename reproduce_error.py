
import json
import sys
import os

# Add the directory to path so we can import self_correction
sys.path.append("/workspace/Ahmed/arithmetic-error-probing/arithmetic-error-probing")
from self_correction.self_correction import generate_analysis_report

def reproduce():
    json_path = "arithmetic-error-probing/generate_response_and_activation/self_correction_results__msg_suspecious__source_error_detector_results_mlp.json"
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    message_type = data["message_type"]
    
    # Reconstruct results dict
    results = {
        "true_positives": {
            message_type: {
                "message": "test message", # Dummy message
                "correction_rate": data["metrics"]["tp_correction_rate"],
                "corrected": 0, # Dummy
                "total": 0, # Dummy
                "still_incorrect": 0, # Dummy
                "details": data["true_positives_correction"]
            }
        },
        "false_positives": {
            message_type: {
                "message": "test message", # Dummy
                "details": data["false_positives_correction"]
            }
        }
    }
    
    print("Running generate_analysis_report...")
    try:
        generate_analysis_report(results, "reproduce_report")
        print("Success!")
    except Exception as e:
        print(f"Caught exception: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    reproduce()
