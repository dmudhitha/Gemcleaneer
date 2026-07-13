import os
import sys
import argparse
import cv2
from remover import WatermarkRemover

def main():
    parser = argparse.ArgumentParser(description="Gemini Watermark Remover (GWR) CLI Tool")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    # 'remove' subcommand
    remove_parser = subparsers.add_parser("remove", help="Remove watermark from image or video")
    remove_parser.add_argument("input_path", help="Path to input image (.png, .jpg, .jpeg, .webp) or video (.mp4, .mov)")
    remove_parser.add_argument("-o", "--output", help="Specify the output file path or output directory")
    remove_parser.add_argument("--overwrite", action="store_true", help="Overwrite the output file if it exists")
    remove_parser.add_argument("--mode", choices=["auto", "manual"], default="auto", help="Coordinates detection mode (default: auto)")
    remove_parser.add_argument("--coords", help="Manual watermark coordinates in x,y,width,height format (required for manual mode)")
    remove_parser.add_argument("--alpha-gain", type=float, default=None, help="Custom alpha gain factor (default: auto-optimize)")

    args = parser.parse_args()
    
    if args.command == "remove":
        input_path = os.path.abspath(args.input_path)
        if not os.path.exists(input_path):
            print(f"ERROR: Input path does not exist: {input_path}", file=sys.stderr)
            sys.exit(1)
            
        # Determine output path
        output_path = args.output
        if not output_path:
            # Generate default output path
            dir_name, base_name = os.path.split(input_path)
            name, ext = os.path.splitext(base_name)
            output_path = os.path.join(dir_name, f"{name}_clean{ext}")
        else:
            output_path = os.path.abspath(output_path)
            # If output path is a directory, append clean file name
            if os.path.isdir(output_path):
                base_name = os.path.basename(input_path)
                name, ext = os.path.splitext(base_name)
                output_path = os.path.join(output_path, f"{name}_clean{ext}")
                
        # Validate overwrite option
        if os.path.exists(output_path) and not args.overwrite:
            print(f"ERROR: Output file already exists: {output_path}. Use --overwrite to replace it.", file=sys.stderr)
            sys.exit(1)
            
        # Check input extension
        ext = os.path.splitext(input_path.lower())[1]
        image_exts = {".png", ".jpg", ".jpeg", ".webp"}
        video_exts = {".mp4", ".mov"}
        
        remover = WatermarkRemover()
        
        if ext in image_exts:
            print(f"[*] Processing image: {input_path}")
            img = cv2.imread(input_path)
            if img is None:
                print(f"ERROR: Failed to read image file: {input_path}", file=sys.stderr)
                sys.exit(1)
                
            try:
                img_restored, meta = remover.process_image(
                    img, mode=args.mode, coords=args.coords, alpha_gain=args.alpha_gain
                )
            except Exception as e:
                print(f"ERROR during image processing: {e}", file=sys.stderr)
                sys.exit(1)
                
            # Create output directories if they don't exist
            out_dir = os.path.dirname(output_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
                
            success = cv2.imwrite(output_path, img_restored)
            if success:
                print(f"[+] SUCCESS: Saved clean image to {output_path}")
                print(f"    Watermark Bounding Box: x={meta['x']}, y={meta['y']}, w={meta['width']}, h={meta['height']}")
                if "alpha_gain" in meta:
                    print(f"    Alpha Gain Strength: {meta['alpha_gain']:.2f}")
                if "confidence" in meta:
                    print(f"    Detection Confidence: {meta['confidence']:.4f}")
            else:
                print(f"ERROR: Failed to write output image to {output_path}", file=sys.stderr)
                sys.exit(1)
                
        elif ext in video_exts:
            print(f"[*] Processing video frame-by-frame: {input_path}")
            try:
                meta = remover.process_video(
                    input_path, output_path, mode=args.mode, coords=args.coords,
                    overwrite=args.overwrite, alpha_gain=args.alpha_gain
                )
                print(f"[+] SUCCESS: Saved clean video to {output_path}")
                print(f"    Dimensions: {meta['width']}x{meta['height']}, FPS: {meta['fps']}, Frames: {meta['total_frames']}")
                print(f"    Watermark Bounding Box: x={meta['x']}, y={meta['y']}, w={meta['w']}, h={meta['h']}")
                if "alpha_gain" in meta:
                    print(f"    Alpha Gain Strength: {meta['alpha_gain']:.2f}")
            except Exception as e:
                print(f"ERROR during video processing: {e}", file=sys.stderr)
                sys.exit(1)
        else:
            print(f"ERROR: Unsupported media file extension: {ext}", file=sys.stderr)
            sys.exit(1)

if __name__ == "__main__":
    main()
