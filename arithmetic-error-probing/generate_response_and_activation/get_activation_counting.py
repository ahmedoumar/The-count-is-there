import torch
import os
import json
import sys
import random
import argparse
import numpy as np
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForCausalLM
from PIL import Image

# Try importing Qwen3VL, Qwen2.5VL, Qwen2VL, and AutoModel
try:
    from transformers import Qwen3VLForConditionalGeneration
    HAS_QWEN3 = True
except ImportError:
    HAS_QWEN3 = False

try:
    from transformers import Qwen2_5_VLForConditionalGeneration
    HAS_QWEN2_5 = True
except ImportError:
    HAS_QWEN2_5 = False

try:
    from transformers import Qwen2VLForConditionalGeneration
    HAS_QWEN2 = True
except ImportError:
    HAS_QWEN2 = False

try:
    from qwen_vl_utils import process_vision_info
    HAS_QWEN_UTILS = True
except ImportError:
    HAS_QWEN_UTILS = False

# Helper from Qwen-VL docs (fallback if qwen_vl_utils is missing or for specific needs)
def process_vision_info_fallback(messages):
    prompts = []
    images = []
    videos = []
    for message in messages:
        role = message["role"]
        content = message["content"]
        if role != "user":
            continue
            
        if isinstance(content, list):
            for item in content:
                if item["type"] == "image":
                    images.append(item["image"])
                elif item["type"] == "video":
                    videos.append(item["video"])
    return images, videos

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-VL-2B-Instruct", help="HuggingFace model ID")
    parser.add_argument("--data_dir", type=str, default="data/sing_col_sing_shape", help="Path to data directory")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    seed_everything(args.seed)
    
    MODEL_ID = args.model_id
    data_dir = args.data_dir
    BATCH_SIZE = args.batch_size

    # Load metadata
    metadata_path = os.path.join(data_dir, "metadata.jsonl")
    
    if not os.path.exists(metadata_path):
        print(f"Error: {metadata_path} not found.")
        return

    with open(metadata_path, 'r') as f:
        metadata = [json.loads(line) for line in f]

    print(f"Loaded {len(metadata)} samples.")

    # Determine Model Class and Type
    is_qwen3 = "Qwen3" in MODEL_ID
    is_qwen2_5 = "Qwen2.5" in MODEL_ID
    is_qwen2 = "Qwen2" in MODEL_ID and not is_qwen2_5
    
    ModelClass = AutoModelForCausalLM # Default fallback
    
    if is_qwen3:
        if HAS_QWEN3:
            ModelClass = Qwen3VLForConditionalGeneration
            print(f"Detected Qwen3 model, using Qwen3VLForConditionalGeneration")
        else:
            print(f"Detected Qwen3 model but Qwen3VLForConditionalGeneration not found, using AutoModelForCausalLM")
    elif is_qwen2_5:
        if HAS_QWEN2_5:
            ModelClass = Qwen2_5_VLForConditionalGeneration
            print(f"Detected Qwen2.5 model, using Qwen2_5_VLForConditionalGeneration")
        else:
             print(f"Detected Qwen2.5 model but Qwen2_5_VLForConditionalGeneration not found, using AutoModelForCausalLM")
    elif is_qwen2:
        if HAS_QWEN2:
            ModelClass = Qwen2VLForConditionalGeneration
            print(f"Detected Qwen2 model, using Qwen2VLForConditionalGeneration")
        else:
             print(f"Detected Qwen2 model but Qwen2VLForConditionalGeneration not found, using AutoModelForCausalLM")
    else:
        print(f"Model type not explicitly detected from ID, using AutoModelForCausalLM")

    # Load Model and Processor
    print(f"Loading model: {MODEL_ID}")
    try:
        model = ModelClass.from_pretrained(
            MODEL_ID, 
            dtype="auto", 
            trust_remote_code=True,
            low_cpu_mem_usage=True
        ).to("cuda")
        processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    id_to_hidden = {}
    all_generated_ids = []
    
    # Process in batches
    print(f"Processing in batches of {BATCH_SIZE}...")
    for i in tqdm(range(0, len(metadata), BATCH_SIZE)):
        batch_items = metadata[i : i + BATCH_SIZE]
        
        # Prepare batch inputs
        batch_texts = []
        batch_images = [] # Flat list of all images
        batch_videos = []
        
        # We need to construct inputs for the whole batch
        # Qwen2VL/2.5VL processor expects 'text' as list of strings and 'images' as list of all images
        
        for item in batch_items:
            image_path = item['image_path']
            if not os.path.exists(image_path):
                 # Try resolving relative info (same logic as before)
                 if image_path.startswith("arithmetic-error-probing/"):
                        alt_path = image_path.replace("arithmetic-error-probing/", "", 1)
                        if os.path.exists(alt_path):
                            image_path = alt_path
                 if not os.path.exists(image_path):
                    alt_path = os.path.join("..", image_path)
                    if os.path.exists(alt_path):
                        image_path = alt_path
            
            image_path = os.path.abspath(image_path)
            #shape = item['shape']
            
            # Construct prompt
            messages = [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "You are a helpful assistant. Output only the final count in the format {count}."}]
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image_path,
                        },
                        {"type": "text", "text": f"How many object(s) are in this image? Answer:"},
                    ],
                }
            ]
            
            if is_qwen3:
                 # For Qwen3, we might need to handle batching differently if apply_chat_template doesn't return list
                 # HuggingFace usually supports list of list of dicts for apply_chat_template
                 # We will accumulate messages and process later if Qwen3 supports it efficiently
                 # But standard Processor often tokenizes immediately with return_tensors="pt"
                 # To batch, we should pass the list of messages to apply_chat_template
                 pass 
            else:
                # Prepare text and images
                text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                batch_texts.append(text)
                
                if HAS_QWEN_UTILS:
                    image_inputs, video_inputs = process_vision_info(messages)
                else:
                    image_inputs, video_inputs = process_vision_info_fallback(messages)
                
                if image_inputs:
                    batch_images.extend(image_inputs)
                if video_inputs:
                    batch_videos.extend(video_inputs)

        # Tokenize / Process Batch
        inputs = None
        
        try:
            if is_qwen3:
                 # Qwen3: pass list of messages (list of list of dicts)
                 batch_messages = []
                 for item in batch_items:
                     # Re-construct messages as above (code duplicated for clarity/scope, ideally refactor)
                     # Simplified: verify image path again? No, we just need the object. 
                     # Let's clean up logic: Build batch_messages FIRST.
                     pass 
            
            # Refactored Approach: Build batch_messages first
            batch_messages = []
            for item in batch_items:
                image_path = item['image_path']
                # Resolution logic (simplified from above loop)
                # Try finding image in the data directory first
                local_image_path = os.path.join(args.data_dir, "images", item['id'])
                if os.path.exists(local_image_path):
                    image_path = local_image_path
                else:
                    # Fallback resolution logic
                    if not os.path.exists(image_path):
                         if image_path.startswith("arithmetic-error-probing/"):
                                alt_path = image_path.replace("arithmetic-error-probing/", "", 1)
                                if os.path.exists(alt_path): image_path = alt_path
                         if not os.path.exists(image_path):
                            alt_path = os.path.join("..", image_path)
                            if os.path.exists(alt_path): image_path = alt_path
                image_path = os.path.abspath(image_path)
                
                messages = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": "You are a helpful assistant. Output only the final count in the format {count}."}]
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image_path},
                            {"type": "text", "text": f"How many object(s) are in this image? Answer:"},
                        ],
                    }
                ]
                batch_messages.append(messages)
            
            if is_qwen3:
                inputs = processor.apply_chat_template(
                    batch_messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    padding=True
                )
            else:
                batch_texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_messages]
                batch_images = []
                batch_videos = []
                for m in batch_messages:
                    if HAS_QWEN_UTILS:
                        imgs, vids = process_vision_info(m)
                    else:
                        imgs, vids = process_vision_info_fallback(m)
                    if imgs: batch_images.extend(imgs)
                    if vids: batch_videos.extend(vids)
                
                if not batch_videos: batch_videos = None
                
                inputs = processor(
                    text=batch_texts,
                    images=batch_images,
                    videos=batch_videos,
                    padding=True,
                    return_tensors="pt",
                )

            inputs = inputs.to(model.device)

            # Forward pass
            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True)
                
            # Extract hidden states
            # Find last token indices robustly (handling left or right padding)
            # cumsum() -> 1, 2, 3.. for 1s. argmax finds the last index of max value if strictly increasing?
            # No, argmax finds FIRST occurrence of max. 
            # If 0 0 1 1 1 (left pad): cumsum 0 0 1 2 3. Max is 3. Argmax is index 4. CORRECT.
            # If 1 1 1 0 0 (right pad): cumsum 1 2 3 3 3. Max is 3. Argmax is index 2. CORRECT.
            last_token_indices = inputs.attention_mask.cumsum(dim=1).argmax(dim=1)
            
            # Iterate over batch
            for b_idx in range(len(batch_items)):
                item_id = batch_items[b_idx]['id']
                idx = last_token_indices[b_idx]
                
                sample_layers = tuple(
                    layer[b_idx, idx, :].view(1, 1, -1).cpu().clone() 
                    for layer in outputs.hidden_states
                )
                id_to_hidden[item_id] = sample_layers

            # Generate responses
            generated_ids = model.generate(**inputs, max_new_tokens=128)
            
            # Trim input
            generated_ids_trimmed = [
                out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            for gen_seq in generated_ids_trimmed:
                all_generated_ids.append(gen_seq.cpu())

            # Clean up
            del outputs
            del inputs
            del generated_ids
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"Error processing batch starting at {i}: {e}")
            continue

    # Decode all responses
    print(f"Decoding {len(all_generated_ids)} responses...")
    output_texts = processor.batch_decode(
        all_generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    
    for item, text in zip(metadata, output_texts):
        item['model_response'] = text

    # Save hidden states
    model_name_slug = MODEL_ID.split('/')[-1]
    dataset_name_slug = args.data_dir.split('/')[-1]
    output_path = os.path.join("generate_response_and_activation", f"{model_name_slug}_{dataset_name_slug}_hidden_states.pt")
    torch.save(id_to_hidden, output_path)
    print(f"Saved hidden states to {output_path}")
    
    # Save responses
    response_path = os.path.join("generate_response_and_activation", f"{model_name_slug}_{dataset_name_slug}_responses.json")
    with open(response_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved responses to {response_path}")

if __name__ == "__main__":
    main()
