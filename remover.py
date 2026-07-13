# Core Watermark Remover logic
import cv2
import numpy as np
import base64
import io
import os
from PIL import Image
from tqdm import tqdm

B64_48 = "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"
B64_96 = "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"
B64_96_20260520 = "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"

class WatermarkRemover:
    def __init__(self):
        # Load the base alpha maps from embedded base64 assets
        self.alpha_maps = {}
        self.alpha_maps[48] = self._load_mask(B64_48)
        self.alpha_maps[96] = self._load_mask(B64_96)
        self.alpha_maps["96-20260520"] = self._load_mask(B64_96_20260520)

    def _load_mask(self, b64_str):
        # Decodes base64 string to a numpy float32 alpha map
        png_bytes = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(png_bytes))
        img_np = np.array(img)
        # Calculate alpha map by taking the max channel and normalizing to [0, 1]
        if len(img_np.shape) == 3:
            alpha_map = np.max(img_np, axis=2).astype(np.float32) / 255.0
        else:
            alpha_map = img_np.astype(np.float32) / 255.0
        return alpha_map

    def get_alpha_map(self, size):
        if size in self.alpha_maps:
            return self.alpha_maps[size]
        
        # If size is not standard, interpolate from standard 96x96 mask
        alpha96 = self.alpha_maps[96]
        if isinstance(size, int):
            alpha_resized = cv2.resize(alpha96, (size, size), interpolation=cv2.INTER_LINEAR)
            self.alpha_maps[size] = alpha_resized
            return alpha_resized
        return alpha96

    def detect_watermark_config(self, width, height):
        # Resolution tier mapping based on GargantuaX catalog config
        # Default fallback configurations:
        # Width & Height > 1024 => 96x96 watermark with 64 margin
        # Else => 48x48 watermark with 32 margin
        
        # Exception checking for known resolutions
        # e.g., 2816x1536 uses 96x96 watermark with 192 margin and '20260520' variant
        if width == 2816 and height == 1536:
            return {
                "logoSize": 96,
                "marginRight": 192,
                "marginBottom": 192,
                "alphaVariant": "96-20260520"
            }
        elif width == 1408 and height == 768:
            return {
                "logoSize": 46,
                "marginRight": 32,
                "marginBottom": 32
            }
        elif width > 1024 and height > 1024:
            return {
                "logoSize": 96,
                "marginRight": 64,
                "marginBottom": 64
            }
        else:
            return {
                "logoSize": 48,
                "marginRight": 32,
                "marginBottom": 32
            }

    def calculate_watermark_position(self, width, height, config):
        logo_size = config["logoSize"]
        margin_r = config["marginRight"]
        margin_b = config["marginBottom"]
        return {
            "x": width - margin_r - logo_size,
            "y": height - margin_b - logo_size,
            "width": logo_size,
            "height": logo_size
        }

    def detect_adaptive_watermark_region(self, img_bgr, default_config, threshold=0.30):
        # Perform coarse-to-fine template matching in the bottom-right corner.
        # We take a scanning region of up to 400x400 from the bottom-right.
        height, width, _ = img_bgr.shape
        scan_h = min(height, 400)
        scan_w = min(width, 400)
        
        # Crop scanning region and convert to grayscale
        roi = img_bgr[height - scan_h:, width - scan_w:]
        roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        
        # Calculate Sobel gradient magnitude of the ROI
        sobel_x = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)
        roi_grad = cv2.magnitude(sobel_x, sobel_y)
        
        # We will check the candidate templates (48x48 and 96x96)
        candidates = []
        for size in [48, 96]:
            alpha = self.get_alpha_map(size)
            
            # Compute gradient magnitude of the template
            tpl_x = cv2.Sobel(alpha, cv2.CV_32F, 1, 0, ksize=3)
            tpl_y = cv2.Sobel(alpha, cv2.CV_32F, 0, 1, ksize=3)
            tpl_grad = cv2.magnitude(tpl_x, tpl_y)
            
            # Run template matching for both spatial and gradient domains
            if roi_gray.shape[0] >= size and roi_gray.shape[1] >= size:
                res_spatial = cv2.matchTemplate(roi_gray, alpha, cv2.TM_CCOEFF_NORMED)
                res_grad = cv2.matchTemplate(roi_grad, tpl_grad, cv2.TM_CCOEFF_NORMED)
                
                # Combine scores (60% spatial correlation, 40% gradient correlation)
                res_combined = res_spatial * 0.6 + res_grad * 0.4
                _, max_val, _, max_loc = cv2.minMaxLoc(res_combined)
                
                candidates.append({
                    "size": size,
                    "confidence": max_val,
                    "local_x": max_loc[0],
                    "local_y": max_loc[1]
                })
        
        # Find the best candidate matching above the threshold
        best_candidate = None
        if candidates:
            candidates.sort(key=lambda c: c["confidence"], reverse=True)
            best_candidate = candidates[0]
            
        if best_candidate and best_candidate["confidence"] >= threshold:
            # Map back to original image coordinates
            size = best_candidate["size"]
            x = (width - scan_w) + best_candidate["local_x"]
            y = (height - scan_h) + best_candidate["local_y"]
            return {
                "found": True,
                "x": x,
                "y": y,
                "width": size,
                "height": size,
                "confidence": best_candidate["confidence"]
            }
            
        # Fall back to default catalog configurations
        pos = self.calculate_watermark_position(width, height, default_config)
        return {
            "found": False,
            "x": pos["x"],
            "y": pos["y"],
            "width": pos["width"],
            "height": pos["height"],
            "confidence": 0.0
        }

    def find_optimal_alpha_gain(self, img_bgr, x, y, w, h, alpha_map):
        height, width, _ = img_bgr.shape
        x1 = max(0, min(x, width - 1))
        y1 = max(0, min(y, height - 1))
        x2 = max(0, min(x + w, width))
        y2 = max(0, min(y + h, height))
        
        roi_w = x2 - x1
        roi_h = y2 - y1
        if roi_w <= 6 or roi_h <= 6:
            return 1.0
            
        crop = img_bgr[y1:y2, x1:x2]
        bg_color = (crop[0:4, 0:4].mean(axis=(0,1)) + crop[0:4, -4:].mean(axis=(0,1))) / 2.0
        
        best_gain = 1.0
        min_diff = float('inf')
        candidates = [0.3, 0.45, 0.55, 0.6, 0.7, 0.85, 1.0, 1.15]
        
        # Save print flag state to suppress prints during optimization sweep
        old_print = getattr(self, '_printed_gain', False)
        self._printed_gain = True
        
        for gain in candidates:
            temp_roi = crop.copy()
            temp_roi = self.remove_watermark_roi(temp_roi, 0, 0, roi_w, roi_h, alpha_map, alpha_gain=gain)
            cx, cy = roi_w // 2, roi_h // 2
            center_color = temp_roi[max(0, cy-4):min(roi_h, cy+4), max(0, cx-4):min(roi_w, cx+4)].mean(axis=(0,1))
            
            diff = np.sqrt(np.sum((center_color - bg_color) ** 2))
            if diff < min_diff:
                min_diff = diff
                best_gain = gain
                
        # Restore print state
        self._printed_gain = old_print
        return best_gain

    def remove_watermark_roi(self, img_bgr, x, y, w, h, alpha_map, alpha_gain=1.0, logo_val_override=None):
        if not hasattr(self, '_printed_gain'):
            print(f"DEBUG: remove_watermark_roi received alpha_gain = {alpha_gain}")
            self._printed_gain = True
        # Mathematically reverse the alpha blending on the selected ROI
        # Formula: C_src = (C_out - alpha * C_watermark) / (1 - alpha)
        
        # Ensure coordinates are within image boundaries
        height, width, _ = img_bgr.shape
        x1 = max(0, min(x, width - 1))
        y1 = max(0, min(y, height - 1))
        x2 = max(0, min(x + w, width))
        y2 = max(0, min(y + h, height))
        
        roi_w = x2 - x1
        roi_h = y2 - y1
        if roi_w <= 0 or roi_h <= 0:
            return img_bgr
            
        # Get matching alpha map section, resize if necessary
        alpha_section = alpha_map[:roi_h, :roi_w]
        if alpha_section.shape[0] != roi_h or alpha_section.shape[1] != roi_w:
            alpha_section = cv2.resize(alpha_map, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)
            
        # Compute magnitude and check noise floor (3 / 255)
        alpha_magnitude = np.abs(alpha_section)
        signal_alpha = np.maximum(0.0, alpha_magnitude - (3.0 / 255.0)) * alpha_gain
        
        # Binary mask of pixels where watermark is active
        mask = signal_alpha >= 0.002
        if not np.any(mask):
            return img_bgr  # No watermark pixels detected in the mask
            
        # Get target alpha values (clamp to MAX_ALPHA = 0.99)
        alpha = np.minimum(alpha_magnitude * alpha_gain, 0.99)
        one_minus_alpha = 1.0 - alpha
        
        # Determine watermark color (LOGO_VALUE). Standard is white (255)
        # If alpha_map has negative values, it indicates dark polarity (logo_value = 0)
        if logo_val_override is not None:
            logo_val = np.full_like(alpha_section, logo_val_override)
        else:
            logo_val = np.where(alpha_section < 0, 0.0, 255.0)
            
        # Crop region of interest, convert to float for precise division
        roi = img_bgr[y1:y2, x1:x2].astype(np.float32)
        
        # Expand dims for broadcasting over 3 color channels (BGR)
        mask_3d = np.expand_dims(mask, axis=2)
        alpha_3d = np.expand_dims(alpha, axis=2)
        logo_3d = np.expand_dims(logo_val, axis=2)
        one_minus_alpha_3d = np.expand_dims(one_minus_alpha, axis=2)
        
        # Apply Reverse Alpha Blending formula
        restored = (roi - alpha_3d * logo_3d) / one_minus_alpha_3d
        restored = np.clip(np.round(restored), 0, 255).astype(np.uint8)
        
        # Write back to image using np.where to broadcast boolean mask over 3 channels
        roi_uint8 = img_bgr[y1:y2, x1:x2]
        img_bgr[y1:y2, x1:x2] = np.where(mask_3d, restored, roi_uint8).astype(np.uint8)
        
        return img_bgr

    def process_image(self, img_bgr, mode="auto", coords=None, alpha_gain=None):
        # Process a single image (numpy BGR array)
        height, width, _ = img_bgr.shape
        default_config = self.detect_watermark_config(width, height)
        
        metadata = {}
        if mode == "manual" and coords:
            try:
                x, y, w, h = map(int, coords.split(","))
                metadata["x"] = x
                metadata["y"] = y
                metadata["width"] = w
                metadata["height"] = h
                metadata["detection"] = "manual"
                alpha_variant = default_config.get("alphaVariant", w)
                alpha_map = self.get_alpha_map(alpha_variant)
            except Exception as e:
                raise ValueError("Invalid coordinates format. Expected x,y,width,height.") from e
        else:
            # Auto-detection mode
            det = self.detect_adaptive_watermark_region(img_bgr, default_config)
            x, y, w, h = det["x"], det["y"], det["width"], det["height"]
            metadata["x"] = x
            metadata["y"] = y
            metadata["width"] = w
            metadata["height"] = h
            metadata["detection"] = "auto"
            metadata["confidence"] = det.get("confidence", 0.0)
            
            # Retrieve appropriate alpha map (variant-aware)
            variant = default_config.get("alphaVariant", w)
            alpha_map = self.get_alpha_map(variant)
            
        # Perform auto-optimization of alpha_gain if not specified
        if alpha_gain is None:
            alpha_gain = self.find_optimal_alpha_gain(img_bgr, x, y, w, h, alpha_map)
            metadata["alpha_gain"] = alpha_gain
            
        # Perform removal
        img_processed = self.remove_watermark_roi(
            img_bgr, x, y, w, h, alpha_map, alpha_gain=alpha_gain
        )
        return img_processed, metadata

    def process_video(self, input_path, output_path, mode="auto", coords=None, overwrite=False, alpha_gain=None):
        # Process a video frame-by-frame using OpenCV and tqdm
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input video file not found: {input_path}")
            
        if os.path.exists(output_path) and not overwrite:
            raise FileExistsError(f"Output file already exists: {output_path}. Use --overwrite to replace it.")
            
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise IOError(f"Could not open input video container: {input_path}")
            
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Check output codec (standard MP4)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # We can perform auto-detection on the first frame to fix coordinates for the whole video
        # (This is highly performant and avoids jitter across frames)
        ret, frame = cap.read()
        if not ret:
            cap.release()
            out.release()
            raise IOError("Empty video file or failed to read the first frame.")
            
        # Detect watermark configuration using the first frame
        default_config = self.detect_watermark_config(width, height)
        if mode == "manual" and coords:
            x, y, w, h = map(int, coords.split(","))
            variant = default_config.get("alphaVariant", w)
        else:
            det = self.detect_adaptive_watermark_region(frame, default_config)
            x, y, w, h = det["x"], det["y"], det["width"], det["height"]
            variant = default_config.get("alphaVariant", w)
            
        alpha_map = self.get_alpha_map(variant)
        
        # Perform auto-optimization of alpha_gain if not specified
        if alpha_gain is None:
            alpha_gain = self.find_optimal_alpha_gain(frame, x, y, w, h, alpha_map)
        
        # Reset capture to beginning
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Progress bar
        with tqdm(total=total_frames, desc="Processing Video Frames", unit="fr") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                # Apply watermark removal to current frame
                frame_restored = self.remove_watermark_roi(
                    frame, x, y, w, h, alpha_map, alpha_gain=alpha_gain
                )
                out.write(frame_restored)
                pbar.update(1)
                
        cap.release()
        out.release()
        return {"width": width, "height": height, "fps": fps, "total_frames": total_frames, "x": x, "y": y, "w": w, "h": h, "alpha_gain": alpha_gain}
