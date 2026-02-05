#!/bin/bash

# Directory containing the files - Corrected path based on previous ls
TARGET_DIR="arithmetic-error-probing/generate_response_and_activation"

# Check if directory exists
if [ ! -d "$TARGET_DIR" ]; then
  # Try nested path just in case
  TARGET_DIR="arithmetic-error-probing/arithmetic-error-probing/generate_response_and_activation"
  if [ ! -d "$TARGET_DIR" ]; then
      echo "Directory not found!"
      exit 1
  fi
fi

echo "Renaming files in $TARGET_DIR..."

# Iterate over files in the directory
for file in "$TARGET_DIR"/*; do
  # Skip if it is a directory
  if [ -d "$file" ]; then
    continue
  fi

  # Get the filename
  filename=$(basename "$file")
  
  # Check if right file type (pt or json)
  if [[ "$filename" != *.pt ]] && [[ "$filename" != *.json ]]; then
      continue
  fi
  
  # Check if filename already contains the string to avoid double renaming
  if [[ "$filename" == *"sing_col_sing_shape"* ]]; then
    echo "Skipping $filename (already renamed)"
    continue
  fi

  # Rename logic: Insert before "Qwen"
  if [[ "$filename" == *"Qwen"* ]]; then
    new_filename=$(echo "$filename" | sed 's/Qwen/sing_col_sing_shape_Qwen/')
    mv "$file" "$TARGET_DIR/$new_filename"
    echo "Renamed: $filename -> $new_filename"
  else
    echo "Skipping $filename (pattern 'Qwen' not found)"
  fi
done

echo "Done."
