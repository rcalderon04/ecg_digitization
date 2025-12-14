import os
import sys
import argparse

# Add the generator to python path so imports work
GENERATOR_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../ecg-image-kit/codes/ecg-image-generator'))
sys.path.append(GENERATOR_PATH)

try:
    from gen_ecg_image_from_data import get_parser, run_single_file
except ImportError as e:
    print(f"Error importing generator: {e}")
    print(f"Make sure requirements.txt in {GENERATOR_PATH} are installed.")
    sys.exit(1)

def generate_synthetic_data(input_file, header_file, output_dir, num_images=1, seed=42):
    """
    Generate synthetic ECG images from a single record.
    """
    # Create output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    # Change CWD to generator path because it relies on relative paths for Fonts/Templates
    original_cwd = os.getcwd()
    os.chdir(GENERATOR_PATH)
    
    try:
        parser = get_parser()
        
        for i in range(num_images):
            current_seed = seed + i
            current_index = str(i) # Use index to create unique filenames
            
            print(f"Generating image {i+1}/{num_images} (Seed: {current_seed})")
            
            params = [
                '--input_file', input_file,
                '--header_file', header_file,
                '--output_directory', output_dir,
                '--seed', str(current_seed),
                '--start_index', '0', # Keep fixed at 0 to avoid signal length errors
                '--store_config', '1',
                '--augment',
                '--random_resolution',
                '--random_padding'
            ]
            
            args = parser.parse_args(params)
            run_single_file(args)
            
            # Rename output to -sample-{i} to avoid overwrite
            # buffer is always *-0.png
            base_name = os.path.splitext(os.path.basename(header_file))[0]
            buffer_out = os.path.join(output_dir, f"{base_name}-0.png")
            final_out = os.path.join(output_dir, f"{base_name}-sample-{i}.png")
            
            if os.path.exists(buffer_out):
                 if os.path.exists(final_out):
                     os.remove(final_out)
                 os.rename(buffer_out, final_out)
                
                 # Also rename JSON
                 buffer_json = os.path.join(output_dir, f"{base_name}-0.json")
                 final_json = os.path.join(output_dir, f"{base_name}-sample-{i}.json")
                 if os.path.exists(buffer_json):
                     if os.path.exists(final_json):
                         os.remove(final_json)
                     os.rename(buffer_json, final_json)
            else:
                 print(f"Warning: Expected output {buffer_out} not found for seed {current_seed}")
            
        print(f"Generated {num_images} synthetic images in {output_dir}")
        
    finally:
        os.chdir(original_cwd)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, required=True, help='Path to input signal file (.mat/.dat)')
    parser.add_argument('--header', type=str, required=True, help='Path to header file (.hea)')
    parser.add_argument('--out', type=str, default='synthetic_data', help='Output directory')
    parser.add_argument('--num_images', type=int, default=1, help='Number of images to generate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Ensure absolute paths before changing CWD
    input_abs = os.path.abspath(args.input)
    header_abs = os.path.abspath(args.header)
    out_abs = os.path.abspath(args.out)
    
    generate_synthetic_data(input_abs, header_abs, out_abs, num_images=args.num_images, seed=args.seed)
