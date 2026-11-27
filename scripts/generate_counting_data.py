
import json
import os
import random
import argparse
from PIL import Image, ImageDraw
from tqdm import tqdm

def generate_image(count, width=512, height=512, available_colors=["blue"], available_shapes=["circle", "square", "triangle"], color_mode="sing_color", shape_mode="diff_shape"):
    """
    Generates an image with `count` non-overlapping shapes.
    
    Args:
        count: Number of objects to place.
        width: Image width.
        height: Image height.
        available_colors: List of allowed colors.
        available_shapes: List of allowed shapes.
        color_mode: 'sing_color' (one random color per image) or 'diff_color' (random color per object).
        shape_mode: 'sing_shape' (one random shape per image) or 'diff_shape' (random shape per object).
    """
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    
    # Grid based approach to avoid overlap
    cell_size = 50 
    # Dynamic cell size check/adjustment could be added here if needed, but keeping simple for now
    
    cols = width // cell_size
    rows = height // cell_size
    
    cells = []
    for r in range(rows):
        for c in range(cols):
            cells.append((r, c))
            
    random.shuffle(cells)
    
    if count > len(cells):
        print(f"Warning: Count {count} exceeds available grid cells {len(cells)}. Overlap may occur or items skipped.")
    
    placed_count = 0
    
    # Determine effectively used properties for this image
    if color_mode == "sing_color":
        # Pick one color for the whole image
        image_colors = [random.choice(available_colors)] * count
    else:
        # Pick random color for each object
        image_colors = [random.choice(available_colors) for _ in range(count)]
        
    if shape_mode == "sing_shape":
        # Pick one shape for the whole image
        image_shapes = [random.choice(available_shapes)] * count
    else:
        # Pick random shape for each object
        image_shapes = [random.choice(available_shapes) for _ in range(count)]
    
    for i, (r, c) in enumerate(cells):
        if placed_count >= count:
            break
            
        # Define bounds in cell with padding
        padding = 10
        x1 = c * cell_size + padding
        y1 = r * cell_size + padding
        x2 = (c + 1) * cell_size - padding
        y2 = (r + 1) * cell_size - padding
        
        current_shape = image_shapes[i]
        current_color = image_colors[i]
        
        if current_shape == "circle":
            draw.ellipse([x1, y1, x2, y2], fill=current_color, outline=current_color)
        elif current_shape == "square":
            draw.rectangle([x1, y1, x2, y2], fill=current_color, outline=current_color)
        elif current_shape == "triangle":
            # Points for triangle
            # Top mid, bottom left, bottom right
            mid_x = (x1 + x2) / 2
            points = [(mid_x, y1), (x1, y2), (x2, y2)]
            draw.polygon(points, fill=current_color, outline=current_color)
            
        placed_count += 1
        
    return img

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic counting data.")
    parser.add_argument("--min_objects", type=int, default=1, help="Minimum number of objects per image.")
    parser.add_argument("--max_objects", type=int, default=10, help="Maximum number of objects per image.")
    parser.add_argument("--num_samples", type=int, default=1000, help="Total number of samples to generate.")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for data. If None, generated based on modes.")
    parser.add_argument("--img_width", type=int, default=512, help="Image width.")
    parser.add_argument("--img_height", type=int, default=512, help="Image height.")
    
    # New arguments
    parser.add_argument("--colors", nargs="+", default=["blue", "red", "green", "yellow", "black", "orange", "purple", "cyan", "magenta", "lime"], help="List of available colors.")
    parser.add_argument("--shapes", nargs="+", default=["circle", "square", "triangle"], help="List of available shapes.")
    parser.add_argument("--color_mode", type=str, choices=["sing_color", "diff_color"], default="sing_color", help="Color mode.")
    parser.add_argument("--shape_mode", type=str, choices=["sing_shape", "diff_shape"], default="diff_shape", help="Shape mode.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    random.seed(args.seed)
    
    # Determine output directory if not provided
    if args.output_dir is None:
        dir_name = f"{args.shape_mode}_{args.color_mode}"
        # original: args.output_dir = os.path.join("arithmetic-error-probing/data", dir_name)
        args.output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", dir_name)
    
    images_dir = os.path.join(args.output_dir, "images")
    metadata_path = os.path.join(args.output_dir, "metadata.jsonl")
    
    os.makedirs(images_dir, exist_ok=True)
    
    num_classes = args.max_objects - args.min_objects + 1
    total_samples = num_classes * args.num_samples
    
    print(f"Generating {total_samples} samples ({args.num_samples} per class) with {args.min_objects}-{args.max_objects} objects...")
    print(f"Modes: {args.shape_mode}, {args.color_mode}")
    print(f"Output directory: {args.output_dir}")
    
    new_metadata = []
    global_idx = 0
    
    with tqdm(total=total_samples) as pbar:
        for count in range(args.min_objects, args.max_objects + 1):
            for _ in range(args.num_samples):
                img_filename = f"{global_idx:06d}.png"
                img_path = os.path.join(images_dir, img_filename)
                
                # Generate image
                img = generate_image(
                    count, 
                    width=args.img_width, 
                    height=args.img_height,
                    available_colors=args.colors,
                    available_shapes=args.shapes,
                    color_mode=args.color_mode,
                    shape_mode=args.shape_mode
                )
                img.save(img_path)
                
                # Prepare metadata entry
                meta_entry = {
                    "id": img_filename,
                    "count": count,
                    "shape_mode": args.shape_mode, 
                    "color_mode": args.color_mode,
                    "dataset_nature": f"{args.shape_mode}_{args.color_mode}",
                    "image_path": img_path
                }
                new_metadata.append(meta_entry)
                global_idx += 1
                pbar.update(1)
        
    # Save metadata.jsonl
    print(f"Saving metadata to {metadata_path}...")
    with open(metadata_path, 'w') as f:
        for entry in new_metadata:
            f.write(json.dumps(entry) + "\n")
            
    print("Done.")

if __name__ == "__main__":
    main()
