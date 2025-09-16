"""
python -m generate_response_and_activation.get_activation_gsm8k_with_free_generation \
<model name> <output folder>
"""
import torch
import os
import json
import sys
import re
import random
import gc
from collections import defaultdict
from tqdm import tqdm
from huggingface_hub import login
from utils import random_select_tuples, seed_everything, get_digit
from generate_response_and_activation.general_ps_utils import ModelAndTokenizer
# Set preview mode here
PREVIEW_MODE = True
target_digit_index = "start"

login(token=os.environ.get('HUGGINGFACE_HUB_TOKEN'))

def check_addition_correctness(operands, result):
    """Check if addition operation is correct"""
    if not operands or result is None:
        return False
    expected = sum(operands)
    return get_target_digit(expected, target_digit_index) == get_target_digit(result, target_digit_index)

def get_target_digit(number, index):
    """Get the target digit of a number"""
    return get_digit(number, index)

def is_equation_solving(step_text):
    """Check if step text contains equation solving (contains ' x ')"""
    return ' x ' in step_text.lower()

def check_result_exists_in_output(model_output, step_text, result):
    """Check if the result number exists in the model output. Return True/False instead of raising error."""
    result_str = str(result)
    
    # Find all occurrences of the result number in model output
    positions = []
    start = 0
    while True:
        pos = model_output.find(result_str, start)
        if pos == -1:
            break
        positions.append(pos)
        start = pos + 1
    
    # If no occurrences found at all
    if not positions:
        return False
    
    # Try to find the one that's in the context of the step text
    step_words = step_text.split()[:10]  # First 10 words of step
    
    for pos in positions:
        # Check context around this position
        context_start = max(0, pos - 100)
        context_end = min(len(model_output), pos + 100)
        context = model_output[context_start:context_end]
        
        # Check if step context words appear near this result
        if any(word in context for word in step_words if len(word) > 3):
            return True
    
    # If no context match but positions exist, still consider it valid
    return True

def find_result_position_in_output(model_output, step_text, result):
    """Find the position of the result number in the model output"""
    # Look for the result number in the step text context within model output
    result_str = str(result)
    
    # Find all occurrences of the result number in model output
    positions = []
    start = 0
    while True:
        pos = model_output.find(result_str, start)
        if pos == -1:
            break
        positions.append(pos)
        start = pos + 1
    
    # Try to find the one that's in the context of the step text
    # Look for parts of step text around the result
    step_words = step_text.split()[:10]  # First 10 words of step
    
    for pos in positions:
        # Check context around this position
        context_start = max(0, pos - 100)
        context_end = min(len(model_output), pos + 100)
        context = model_output[context_start:context_end]
        
        # Check if step context words appear near this result
        if any(word in context for word in step_words if len(word) > 3):
            return pos
    
    # If no context match, return the first occurrence
    if positions:
        return positions[0]
    
    # Print detailed error information
    print(f"\n{'='*80}")
    print(f"ERROR: Result {result} not found in model output")
    print(f"{'='*80}")
    print(f"Step text: {step_text}")
    print(f"Result to find: {result}")
    print(f"Model output length: {len(model_output)}")
    print(f"First 500 chars of model output:")
    print(f"'{model_output[:500]}'")
    print(f"Last 500 chars of model output:")
    print(f"'{model_output[-500:]}'")
    
    # Extract numbers separately to avoid backslash in f-string
    numbers_found = re.findall(r'\d+', model_output)
    print(f"All numbers found in model output: {numbers_found}")
    print(f"{'='*80}")
    
    raise ValueError(f"Result {result} not found in model output")

def load_addition_operations():
    """Load all addition operations from analyzed files"""
    output_dir = "arithmetic_error_probing/generate_response_and_activation/gsm8k_response"
    pattern = f"{output_dir}/analyzed_*.json"
    import glob
    files = glob.glob(pattern)
    
    correct_by_target = defaultdict(list)
    wrong_by_target = defaultdict(list)
    filtered_count = 0
    total_operations = 0
    
    for file_path in files:
        print(f"Processing: {file_path}")
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        for variant_name, outputs in data.items():
            for output in outputs:
                if 'step_analysis' not in output:
                    continue
                
                for step in output['step_analysis']:
                    if is_equation_solving(step['step_text']):
                        continue

                    if " - " in step['step_text']:
                        continue

                    
                    for operation in step['operations']:
                        if operation['operation'] != 'addition' or operation['result'] is None or operation['result']==0:
                            continue
                        
                        total_operations += 1
                        
                        # Check if the result actually exists in the model output
                        if not check_result_exists_in_output(output['model_output'], step['step_text'], operation['result']):
                            filtered_count += 1
                            continue
                        
                        is_correct = check_addition_correctness(operation['operands'], operation['result'])
                        target_digit = get_target_digit(operation['result'], target_digit_index)
                        
                        addition_sample = {
                            'operands': operation['operands'],
                            'model_result': operation['result'],
                            'expected_result': sum(operation['operands']),
                            'step_text': step['step_text'],
                            'question': output['question'],
                            'model_output': output['model_output'],
                            'prompt': output['prompt'],
                            'variables': output.get('variables', {}),
                            'is_correct': is_correct,
                            'target_digit': target_digit
                        }
                        
                        if is_correct:
                            correct_by_target[target_digit].append(addition_sample)
                        else:
                            wrong_by_target[target_digit].append(addition_sample)
    
    print(f"Filtered out {filtered_count}/{total_operations} operations where result not found in model output")
    return correct_by_target, wrong_by_target

def sample_by_target_digit(correct_by_target, wrong_by_target, max_per_group=50):
    """Sample up to max_per_group samples from each target digit group"""
    selected_samples = []
    
    print("Sampling correct addition operations:")
    for digit in range(10):
        available = len(correct_by_target[digit])
        to_sample = min(available, max_per_group)
        if available > 0:
            sampled = random.sample(correct_by_target[digit], to_sample)
            selected_samples.extend(sampled)
        print(f"  target digit {digit}: {to_sample}/{available} samples")
    
    print("Sampling wrong addition operations:")
    for digit in range(10):
        available = len(wrong_by_target[digit])
        to_sample = min(available, max_per_group)
        if available > 0:
            sampled = random.sample(wrong_by_target[digit], to_sample)
            selected_samples.extend(sampled)
        print(f"  target digit {digit}: {to_sample}/{available} samples")
    
    return selected_samples

def compute_activations(samples, model_name):
    """Compute activations for all samples"""
    print(f"Loading model: {model_name}")
    
    mt = ModelAndTokenizer(
        model_name=model_name,
        use_4bit=False,
        device='cuda'
    )
    tokenizer = mt.tokenizer
    
    if PREVIEW_MODE:
        print("=== PREVIEW MODE ===")
        print("Showing first 3 samples and their text processing...")
        
        for i, sample in enumerate(samples[:3]):
            print(f"\n{'='*80}")
            print(f"SAMPLE {i+1}")
            print(f"{'='*80}")
            print(f"Operands: {sample['operands']}")
            print(f"Model Result: {sample['model_result']}")
            print(f"Expected Result: {sample['expected_result']}")
            print(f"Is Correct: {sample['is_correct']}")
            print(f"target Digit: {sample['target_digit']}")
            print(f"Step Text: {sample['step_text']}")
            
            # Get the full prompt + model output
            full_text = sample['prompt'] + sample['model_output']
            
            # Find position of the result in the model output
            result_pos_in_output = find_result_position_in_output(
                sample['model_output'], 
                sample['step_text'], 
                sample['model_result']
            )
            
            # Position in full text
            result_pos_in_full = len(sample['prompt']) + result_pos_in_output
            
            # Get text up to (but not including) the result
            text_before_result = full_text[:result_pos_in_full]
            
            print(f"\nText from beginning to before result token:")
            print(f"{'='*60}")
            print(text_before_result)
            print(f"{'='*60}")
            
             
            # Show tokenization info
            tokens = tokenizer.tokenize(text_before_result)
            print(f"Number of tokens: {len(tokens)}")
            print(f"Last 10 tokens: {tokens[-10:] if len(tokens) > 10 else tokens}")
            
            # Show what comes next (the result)
            next_text = full_text[result_pos_in_full:result_pos_in_full+20]
            print(f"Next text (starting with result): '{next_text}'")
        
        # === Batch position verification ===
        print(f"\n=== BATCH POSITION VERIFICATION ===")
        correct_positions = 0
        incorrect_positions = 0
        error_cases = []

        for i, sample in enumerate(samples):
            try:
                result_pos_in_output = find_result_position_in_output(
                    sample['model_output'], 
                    sample['step_text'], 
                    sample['model_result']
                )
                
                # Check if the position is correct
                result_str = str(sample['model_result'])
                found_text = sample['model_output'][result_pos_in_output:result_pos_in_output+len(result_str)]
                
                if found_text == result_str:
                    correct_positions += 1
                else:
                    incorrect_positions += 1
                    if len(error_cases) < 5:  # Only collect first 5 error cases
                        error_cases.append({
                            'sample_idx': i,
                            'expected': result_str,
                            'found': found_text,
                            'position': result_pos_in_output,
                            'context': ['model_output'][max(0, result_pos_in_output-20):result_pos_in_output+30]
                        })
            
            except Exception as e:
                incorrect_positions += 1
                if len(error_cases) < 5:
                    error_cases.append({
                        'sample_idx': i,
                        'error': str(e),
                        'expected': str(sample['model_result'])
                    })

        print(f"Position verification results:")
        print(f"  Correct positions: {correct_positions}/{len(samples)} ({correct_positions/len(samples)*100:.1f}%)")
        print(f"  Incorrect positions: {incorrect_positions}/{len(samples)} ({incorrect_positions/len(samples)*100:.1f}%)")

        if error_cases:
            print(f"\nFirst {len(error_cases)} error cases:")
            for i, case in enumerate(error_cases):
                print(f"  Error {i+1}:")
                if 'error' in case:
                    print(f"    Exception: {case['error']}")
                    print(f"    Expected: '{case['expected']}'")
                else:
                    print(f"    Expected: '{case['expected']}', Found: '{case['found']}'")
                    print(f"    Context: '{case['context']}'")
        
        # === Add this at the end of preview mode, before "=== PREVIEW COMPLETE ===" ===
        print(f"\n=== RESULT VALUE DISTRIBUTION ANALYSIS ===")

        model_results = [sample['model_result'] for sample in samples]
        true_results = [sample['expected_result'] for sample in samples]

        # Digit count distribution
        def get_digit_count(num):
            return len(str(abs(num)))

        def analyze_number_distribution(numbers, name):
            print(f"\n{name} analysis:")
            
            # Digit count distribution
            digit_counts = {}
            for num in numbers:
                digits = get_digit_count(num)
                digit_counts[digits] = digit_counts.get(digits, 0) + 1
            
            print(f"  Number of digits distribution:")
            for digits in sorted(digit_counts.keys()):
                count = digit_counts[digits]
                percentage = count / len(numbers) * 100
                print(f"    {digits}-digit numbers: {count} ({percentage:.1f}%)")
            
            # Uniqueness
            unique_numbers = set(numbers)
            print(f"  Unique numbers: {len(unique_numbers)}/{len(numbers)} ({len(unique_numbers)/len(numbers)*100:.1f}%)")
            
            # Range
            print(f"  Range: {min(numbers)} to {max(numbers)}")
            
            # Most common numbers
            from collections import Counter
            counter = Counter(numbers)
            most_common = counter.most_common(5)
            print(f"  Most frequent numbers:")
            for num, count in most_common:
                print(f"    {num}: appears {count} times")

        analyze_number_distribution(model_results, "Model results")
        analyze_number_distribution(true_results, "True results")

        print(f"\nCorrectness distribution:")
        correct_count = sum(1 for sample in samples if sample['is_correct'])
        wrong_count = len(samples) - correct_count
        print(f"  Correct: {correct_count}/{len(samples)} ({correct_count/len(samples)*100:.1f}%)")
        print(f"  Wrong: {wrong_count}/{len(samples)} ({wrong_count/len(samples)*100:.1f}%)")

        print(f"\n=== 1-DIGIT AND 2-DIGIT RESULTS STEPS ===")
        for digits in [1, 2]:
            digit_samples = [s for s in samples if get_digit_count(s['model_result']) == digits]
            print(f"\n{digits}-digit results ({len(digit_samples)} samples):")
            for i, s in enumerate(digit_samples):
                print(f"  {i+1}. Result: {s['model_result']}, Step: {s['step_text']}")
        print(f"\n=== PREVIEW COMPLETE ===")
        print(f"In full mode, would process {len(samples)} total samples")
        return {}
    
        
    
    else:
        sample_to_hidden = {}
        sample_info_dict = {}
        
        for i, sample in enumerate(tqdm(samples, desc="Computing activations")):
            # Get the full prompt + model output
            full_text = sample['prompt'] + sample['model_output']
            
            # Find position of the result in the model output
            result_pos_in_output = find_result_position_in_output(
                sample['model_output'], 
                sample['step_text'], 
                sample['model_result']
            )
            
            # Position in full text
            result_pos_in_full = len(sample['prompt']) + result_pos_in_output
            
            # Get text up to (but not including) the result
            text_before_result = full_text[:result_pos_in_full]
            
            # Tokenize and get hidden states (matching original code format)
            x = tokenizer.encode(text_before_result, return_tensors='pt', add_special_tokens=False)
            x = x.to(mt.model.device)
            hidden_states = mt.model(x, output_hidden_states=True).hidden_states
            
            # Store only the last token's hidden states (like the reference code)
            new_hidden_states = tuple(tensor[:, -1:].clone() for tensor in hidden_states)
            
            del hidden_states
            
            # Create a unique sample key and store the hidden states directly (like original format)
            sample_key = (sample['target_digit'], sample['is_correct'], i)
            sample_to_hidden[sample_key] = new_hidden_states
            
            # Also store sample info separately for testing
            sample_info_dict[sample_key] = {
                'operands': sample['operands'],
                'model_result': sample['model_result'],
                'expected_result': sample['expected_result'],
                'step_text': sample['step_text'],
                'question': sample['question'],
                'is_correct': sample['is_correct'],
                'target_digit': sample['target_digit']
            }
            
            # Clean up memory
            if i % 50 == 0:
                gc.collect()
                torch.cuda.empty_cache()
        
        return sample_to_hidden, sample_info_dict

def main():
    assert len(sys.argv) == 3, "Usage: python script.py <model_name> <output_folder>"
    
    model_name = sys.argv[1]
    random.seed(42)
    
    print("Loading addition operations from analyzed files...")
    correct_by_target, wrong_by_target = load_addition_operations()
    
    print("\nSampling addition operations...")
    selected_samples = sample_by_target_digit(correct_by_target, wrong_by_target)
    
    print(f"\nTotal selected addition operations: {len(selected_samples)}")
    
    if PREVIEW_MODE:
        print("\n=== RUNNING IN PREVIEW MODE ===")
        compute_activations(selected_samples, model_name)
        print("Preview complete. Set PREVIEW_MODE = False to run full computation.")
    else:
        print("\nComputing activations...")
        sample_to_hidden, sample_info_dict = compute_activations(selected_samples, model_name)
        
        # Save results to the specified folder
        folder = sys.argv[2]
        os.makedirs(folder, exist_ok=True)
        
        # Save activations (matching original format)
        output_file = f"{folder}/{model_name.split('/')[-1]}_addition_activations_by_target_digit.pt"
        torch.save(sample_to_hidden, output_file)
        
        # Save sample info separately for testing
        info_file = f"{folder}/{model_name.split('/')[-1]}_addition_sample_info.pt"
        torch.save(sample_info_dict, info_file)
        
        print(f"\nSaved activations to: {output_file}")
        print(f"Saved sample info to: {info_file}")
        print(f"Total samples with activations: {len(sample_to_hidden)}")

if __name__ == "__main__":
    main()

