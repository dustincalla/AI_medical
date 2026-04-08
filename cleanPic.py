import os

import numpy as np

import cv2

from PIL import Image

import easyocr
import sys
import logging

# Suppress EasyOCR logging and warnings
logging.getLogger('easyocr').setLevel(logging.ERROR)

# Initialize EasyOCR reader for English text detection
try:
    # Redirect stdout to suppress Unicode progress bar encoding issues on Windows
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    sys.stdout = old_stdout
    HAS_EASYOCR = True
    print("EasyOCR initialized successfully")
except Exception as e:
    sys.stdout = old_stdout
    print(f"Warning: Could not initialize EasyOCR - {e}")
    HAS_EASYOCR = False

# Global configuration
USE_SMALL_DATASET = False  # Set to True for small test dataset (10 images per category), False for full dataset


class cleanPic:

    def __init__(self, data_path , result_path , separate_file):
        print(f"Initializing CleanPic with data path: {data_path}")
        print(f"setting result path to: {result_path}")
        self.data_path = data_path
        self.result_path = result_path
        self.separate_file = separate_file
        self.max_images_per_category = 10 if USE_SMALL_DATASET else None
        if USE_SMALL_DATASET:
            print("Using small dataset mode: Limiting to 10 images per category")  

     # reduces noise and blurriness in the image using 
    # OpenCV's bilateral filter and unsharp masking techniques.
    def remove_noise(self, img):

        # Convert PIL image to numpy array (RGB format)
        img_array = np.array(img)
            
        # Convert RGB to BGR for cv2 processing
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Apply bilateral filter to remove noise while preserving edges (better than median blur)
        denoised = cv2.bilateralFilter(img_bgr, 9, 75, 75)
        
        # Apply unsharp masking to reduce blur and enhance details
        gaussian = cv2.GaussianBlur(denoised, (0, 0), 2.0)
        sharpened = cv2.addWeighted(denoised, 1.5, gaussian, -0.5, 0)

        # Convert back to RGB
        cleaned_rgb = cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)
            
        # Convert back to PIL Image and save
        cleaned_img = Image.fromarray(cleaned_rgb.astype('uint8'))
        
        return cleaned_img
    
    # Resize the image to the target size using PIL's resize method with anti-aliasing for better quality.
    # This ensures that all images are standardized to the same dimensions for training the model.
    def resize_image(self, img):
        
        # Set the target image size for resizing
        target_size=(1920, 1080)

        # Resize the image to the target size
        # Use Pillow >=10 resampling enum with fallback for older versions
        try:
            resample = Image.Resampling.LANCZOS
        except AttributeError:
            resample = Image.LANCZOS
        resized_img = img.resize(target_size, resample)
        
        return resized_img
    
    def pad_image(self, img):
        # Pad the image to ensure it is square (if needed)
        width, height = img.size
        max_dim = max(width, height)
        padded_img = Image.new("RGB", (max_dim, max_dim), (0, 0, 0))  # Black padding
        padded_img.paste(img, ((max_dim - width) // 2, (max_dim - height) // 2))
        
        return padded_img

    def normalize_image(self, img):
        # Normalize the image pixel values to the range [0, 1]
        img_array = np.array(img).astype('float32') / 255.0
        normalized_img = Image.fromarray((img_array * 255).astype('uint8'))
        
        return normalized_img

    def remove_letters(self, img):
        #checks if EasyOCR is available before attempting to remove text from the image. If EasyOCR is not available, it prints a message and returns the original image without modification. This allows the code to continue functioning even if the OCR library cannot be used, while still providing feedback about the missing functionality.
        if not HAS_EASYOCR:
            print("EasyOCR not available - skipping text removal")
            return img
        
        # Convert PIL image to numpy array
        img_array = np.array(img)
        
        # Convert to BGR for OpenCV processing
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_array
        
        # Detect text using EasyOCR
        try:
            results = reader.readtext(img_bgr)
            print(f"Found {len(results)} text regions")
        except Exception as e:
            print(f"Error detecting text: {e}")
            return img
        
        # Create a mask for text regions
        mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)
        
        # Draw rectangles around detected text from EasyOCR results
        for detection in results:
            # EasyOCR returns (bbox, text, confidence)
            bbox = detection[0]  # bounding box as list of 4 points
            confidence = detection[2]  # confidence score
            
            if confidence > 0.6:  # Confidence threshold 60% - increased for fewer false positives
                # Convert bbox points to rectangle coordinates
                pts = np.array(bbox, dtype=np.int32)
                x_min = int(np.min(pts[:, 0]))
                y_min = int(np.min(pts[:, 1]))
                x_max = int(np.max(pts[:, 0]))
                y_max = int(np.max(pts[:, 1]))
                
                # Add padding around text region (reduced from 5 to 2 for less aggressive removal)
                x_min = max(0, x_min - 2)
                y_min = max(0, y_min - 2)
                x_max = min(img_bgr.shape[1], x_max + 2)
                y_max = min(img_bgr.shape[0], y_max + 2)
                
                # Draw rectangle on mask
                cv2.rectangle(mask, (x_min, y_min), (x_max, y_max), 255, -1)
        
        # Apply morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        # Use inpainting to remove text regions
        if np.any(mask):
            inpainted = cv2.inpaint(img_bgr, mask, 3, cv2.INPAINT_TELEA)
        else:
            inpainted = img_bgr
        
        # Convert back to RGB
        inpainted_rgb = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)
        
        # Convert back to PIL Image
        result_img = Image.fromarray(inpainted_rgb.astype('uint8'))
        
        return result_img
    
    def mirror_image(self, img):
        # Mirror the image horizontally
        mirrored_img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return mirrored_img
    
    def save_to_folder(self, img, output_path):
        # Construct full file path including results folder
        full_output_path = os.path.join(self.result_path, output_path)

        # Create the output directory (including any subdirectories) if it doesn't exist
        os.makedirs(os.path.dirname(full_output_path), exist_ok=True)
        
        print(f"---Saving cleaned image to {full_output_path} ---")
        
        # Save the image
        img.save(full_output_path)
        print(f"Image saved successfully to: {full_output_path}")

    def should_mirror_image(self, rel_path):
        data_root_name = os.path.basename(os.path.normpath(self.data_path)).lower()

        if data_root_name == "train":
            return True
        if data_root_name in {"val", "test"}:
            return False

        rel_parts = os.path.normpath(rel_path).split(os.sep)
        return bool(rel_parts) and rel_parts[0].lower() == "train"

    def process_data(self):

        # Walk the input directory recursively to mirror the folder structure.
        supported_exts = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
        image_files = []  # list of (full_path, relative_path_from_data_root)

        for dirpath, _, filenames in os.walk(self.data_path):
            for name in filenames:
                if os.path.splitext(name)[1].lower() in supported_exts:
                    full_path = os.path.join(dirpath, name)
                    rel_path = os.path.relpath(full_path, self.data_path)
                    image_files.append((full_path, rel_path))

        print(f"Found {len(image_files)} images in {self.data_path}")

        if not image_files:
            print("No supported images found. Expected one of: .png, .jpg, .jpeg, .bmp, .tif, .tiff")
            return

        # Process all discovered images, preserving relative sub-folder layout
        for i, (full_path, rel_path) in enumerate(image_files):
            with Image.open(full_path) as img:

                # # Resize the cleaned image to the target size
                # cleaned_bgr = self.resize_image(img)

                # # Apply noise removal and sharpening
                # cleaned_bgr = self.remove_noise(cleaned_bgr)

                # # Pad the image to ensure it is square (if needed)
                # cleaned_bgr = self.pad_image(cleaned_bgr)

                # # Normalize the image pixel values to the range [0, 1]
                # cleaned_bgr = self.normalize_image(cleaned_bgr)

                # Remove letters from the image using OCR and inpainting
                cleaned_bgr = self.remove_letters(img)

            # Build output path mirroring the input sub-folder structure
            rel_dir = os.path.dirname(rel_path)
            source_name = os.path.splitext(os.path.basename(rel_path))[0]
            output_path = os.path.join(rel_dir, f"{source_name}_cleaned.png")
            self.save_to_folder(cleaned_bgr, output_path)

            if self.should_mirror_image(rel_path):
                mirrored_bgr = self.mirror_image(cleaned_bgr)
                mirrored_output_path = os.path.join(rel_dir, f"{source_name}_mirrored.png")
                self.save_to_folder(mirrored_bgr, mirrored_output_path)
            print(f"Processed image {i+1}/{len(image_files)}")