'''
python -m generate_response_and_activation\get_gsm8k_response_freely \
<start index> <model name>
'''

import json
import re
import random
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from tqdm import tqdm
from huggingface_hub import login
import os
import sys
import csv
from utils import *



start_index = int(sys.argv[1])

model_name = sys.argv[2]

all_prompt_below_1000 = []
for i in range(100, 1000):
    for j in range(100, 1000):
        if i + j < 1000:
            all_prompt_below_1000.append((i,j))

def count_steps(sample):
    steps = sample['intermediate_steps']
    equations = re.findall(r'<<(.+?)>>', steps)
    return len(equations)


def is_valid_equation(equation):
    if any(op in equation for op in ['-', '*', '/']):
        return False

    left_side = equation.split('=')[0].strip()

    plus_count = left_side.count('+')

    if plus_count > 1:
        return False

    return True

def has_colon(equations):
    """
    Check if equations contain colons.

    Args:
        equations (list or str): Either a list of equation strings or a single string with equations

    Returns:
        bool: True if any equation contains a colon, False otherwise
    """
    # If input is a single string, convert to list
    if isinstance(equations, str):
        # Check if it contains intermediate steps in the <<>> format
        import re
        eq_matches = re.findall(r'<<(.*?)>>', equations)
        if eq_matches:
            equations = eq_matches
        else:
            # Treat as a single equation
            equations = [equations]

    # Check each equation for colons
    for eq in equations:
        if ':' in eq:
            return True

    return False

def is_valid_sample(sample):
    steps = sample['intermediate_steps']

    equations = re.findall(r'<<(.+?)>>', steps)

    for eq in equations:
        if not is_valid_equation(eq):
            return False

    return True and not has_colon(equations)


def create_custom_variants(data, tuple_list):
    """
    Create a custom variant of the dataset where x1 and x2 are randomly selected
    from the provided tuple list, and other x variables are replaced with random
    three-digit numbers.

    Parameters:
    data (list): Original dataset
    tuple_list (list): List of tuples containing two numbers

    Returns:
    list: Processed dataset
    """
    # Filter out time-related examples
    filtered_data = [example for example in data if not has_colon(example.get('intermediate_steps', ''))]

    # Create new variant list
    custom_variant = []
    tuple_index = 0
    # Process each example
    for example in filtered_data:
        # Copy the example
        custom = example.copy()
        custom['original_question'] = custom['question']
        custom['original_intermediate_steps'] = custom['intermediate_steps']

        # Get all x variables
        x_vars = {k: v for k, v in custom['variables'].items() if k.startswith('x')}

        # Randomly select a tuple from the list
        random_tuple = tuple_list[tuple_index]
        tuple_index += 1

        # Create new values dictionary
        new_values = {}

        # Assign random three-digit numbers to other x variables
        for x_var in x_vars:
            if x_var not in new_values:  # Skip already assigned x1 and x2
                new_values[x_var] = random.randint(100, 999)

        # Deep copy and update variables dictionary
        custom_vars = custom['variables'].copy()
        custom_vars.update(new_values)
        custom['variables'] = custom_vars

        # Replace variables in question text
        custom_question = custom['question']
        custom_interm = custom['intermediate_steps']

        for var_name, var_value in new_values.items():
            custom_question = custom_question.replace(var_name, str(var_value))
            custom_interm = custom_interm.replace(var_name, str(var_value))

        custom['question'] = custom_question
        custom['intermediate_steps'] = custom_interm

        # Recalculate y variables
        equations = re.findall(r'<<(.*?)>>', custom['original_intermediate_steps'])
        namespace = {k: v for k, v in custom['variables'].items() if k.startswith('x')}

        for eq in equations:
            left, right = eq.split('=')
            result = eval(left, {"__builtins__": {}}, namespace)
            namespace[right] = result
            custom['variables'][right] = result

        # Update answer
        for var_name, var_value in custom['variables'].items():
            custom_interm = custom_interm.replace(var_name, str(var_value))

        custom['intermediate_steps'] = custom_interm

        last_y = equations[-1].split('=')[1]
        custom['answer'] = namespace[last_y]

        # Add to variants list
        custom_variant.append(custom)

    # Print statistics about the variants
    print(f"\nCreated custom variant with {len(custom_variant)} examples")
    if custom_variant:
        sample = custom_variant[0]
        x_vars = {k: v for k, v in sample['variables'].items() if k.startswith('x')}
        print(f"Sample custom x variables: {x_vars}")

    return custom_variant

# Function to create the 0-shot prompt with general CoT
def create_cot_prompt(test_example):
    # General CoT system message - more flexible than the strict format
    system_message = 'Solve the following mathematical problem step by step. Show your reasoning and calculations clearly before providing your final answer.'

    # Create a simple prompt for 0-shot CoT
    prompt_text = f"{system_message}\n\nQuestion: {test_example['question']}\n\nLet us think step by step."

    # For compatibility with chat models, wrap in message format
    messages = [{"role": "user", "content": prompt_text}]

    try:
        # Try to apply the chat template with add_generation_prompt
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        ) + "Here's how to solve the problem step-by-step:\n\n**1."
    except Exception as e:
        # Fallback method if the standard approach fails
        print(f"Warning: Standard chat template failed ({str(e)}). Using fallback method.")
        prompt = f"User: {prompt_text}\n\nAssistant: "

    return prompt

# Function to generate model outputs and store them
def generate_outputs(model, tokenizer, test_data, variant_name=None):
    outputs = []
    total_count = len(test_data)

    print(f"\nGenerating outputs for {variant_name if variant_name else 'dataset'} ({total_count} examples)...")

    for i, test_example in enumerate(tqdm(test_data)):
        try:
            # Create the 0-shot CoT prompt
            prompt = create_cot_prompt(test_example)

            # Generate the response
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)

            with torch.no_grad():
                model_outputs = model.generate(
                    inputs.input_ids,
                    max_new_tokens=512,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    do_sample=False,
                    num_beams=1
                )

            # Decode the output
            response = tokenizer.decode(model_outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

            # Store the result (just the essential information)
            result = {
                "question": test_example['question'],
                "expected_answer": test_example['answer'],
                "variables": test_example['variables'],
                "model_output": response,
                "prompt": prompt
            }

            outputs.append(result)

            # Log progress
            if (i + 1) % 10 == 0 or i == 0 or i == total_count - 1:
                print(f"Progress: {i+1}/{total_count}")

        except Exception as e:
            print(f"Error processing example {i}: {str(e)}")
            # Store the error
            result = {
                "question": test_example['question'] if 'question' in test_example else "Unknown",
                "expected_answer": test_example['answer'] if 'answer' in test_example else "Unknown",
                "variables": test_example.get('variables', {}),
                "model_output": None,
                "error": str(e),
                "prompt": None
            }
            outputs.append(result)

    print(f"\nCompleted generation for {variant_name if variant_name else 'dataset'}")

    return outputs


# Main execution - simplified to only generate and store outputs
def main_custom():

    with open('arithmetic_error_probing/generate_response_and_activation/gsm_symbolic_addition_only.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    filtered_data = []
    for i in data["samples"]:
        if count_steps(i)>1 and is_valid_sample(i):
            filtered_data.append(i)

    import random
    random.seed(42)
    random.shuffle(filtered_data)
    random.shuffle(all_prompt_below_1000)

    # Create the variants - only "all" mode
    variants = {}
    n_data = len(filtered_data)
    for i in range(start_index, start_index + 10):
        random.seed(42 + i*10)
        # Only use "all" mode
        variants[i] = create_custom_variants(filtered_data, all_prompt_below_1000[i*n_data: (i+1)*n_data])

    # Generate outputs for each variant
    all_outputs = {}

    for variant_name, variant_data in variants.items():
        print(f"Processing variant {variant_name}...")
        outputs = generate_outputs(model, tokenizer, variant_data, variant_name)

        all_outputs[variant_name] = outputs

        print(f"Completed variant {variant_name}")

    # Save the outputs to the specified directory
    output_dir = "arithmetic_error_probing/generate_response_and_activation/gsm8k_response"
    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, f"{model_name.split('/')[-1]}_outputs_0shot_cot_{start_index}.json")
    
    with open(output_file, "w") as f:
        json.dump(all_outputs, f, indent=2)

    print(f"\nOutputs saved to: {output_file}")
    
    # Print summary statistics
    total_examples = sum(len(outputs) for outputs in all_outputs.values())
    print(f"Total examples processed: {total_examples}")
    print(f"Variants processed: {list(all_outputs.keys())}")


login(token=os.environ.get('HUGGINGFACE_HUB_TOKEN'))

# Load the model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")

main_custom()