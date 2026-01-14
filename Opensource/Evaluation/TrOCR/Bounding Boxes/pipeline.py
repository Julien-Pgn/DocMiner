"""
Script to connect text line detection with TrOCR for full document OCR.
"""

from model import TextLineDetector
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image, ImageDraw
import os
import matplotlib.pyplot as plt

# Suppress TensorFlow messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

def detect_and_ocr(image_path, detector_model_path, trocr_model_path):
    """
    Detect text lines in document and perform OCR on each line
    
    Args:
        image_path: Path to document image
        detector_model_path: Path to trained YOLO detector
        trocr_model_path: Path to TrOCR model
    """
    print(f"\n=== Processing: {image_path} ===")
    
    # 1. Load text line detector
    print("1. Loading text line detector...")
    detector = TextLineDetector(data_dir='dummy')
    detector.load_model(detector_model_path)
    
    # 2. Detect text lines
    print("2. Detecting text lines...")
    results = detector.predict(image_path, conf=0.3)
    
    # 3. Load TrOCR
    print("3. Loading TrOCR...")
    processor = TrOCRProcessor.from_pretrained(trocr_model_path, use_fast=True)
    model = VisionEncoderDecoderModel.from_pretrained(trocr_model_path)
    
    # 4. Perform OCR on each detected line
    print("4. Performing OCR on detected lines...")
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    
    full_text = []
    for result in results:
        boxes = result.boxes
        print(f"\nFound {len(boxes)} text lines")
        
        for i, box in enumerate(boxes):
            # Get bounding box coordinates (xyxy format)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = box.conf[0].item()
            
            # Crop text line
            cropped = image.crop((x1, y1, x2, y2))
            
            # Perform OCR
            pixel_values = processor(cropped, return_tensors="pt").pixel_values
            generated_ids = model.generate(pixel_values)
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
            skiper = ['.', ',', ';', ':', '!', '?', '-', '_', '—', '(', ')', '[', ']', '{',
                    '}', '"', "'", '«', '»', '“', '”', '‘', '’', '…', '/', '\\', '|', '@',
                        '#', '$', '%', '^', '&', '*', '+', '=', '<', '>', '~', '`', 'â', '€', '¢', '•', ' ']
            char_count = 0
            for char in text:
                if char in skiper:
                    char_count += 1
            if char_count >= len(text)*0.9 or text.strip() == '':
                count += 1
                continue
            draw.rectangle([x1, y1, x2, y2], outline='green', width=2)
            draw.text((x1, y1 - 10), text, fill='green')
            full_text.append(text)
        
    plt.imshow(image)
    plt.axis('off')
    plt.show()

    print("\n=== Full Document Text ===")
    print("\n".join(full_text))
    
    return full_text


if __name__ == "__main__":

    detector_model = r"C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\OpenSource\TR\bounding boxes\text_detection_text_line_filtered\text_line_text_line_filtered_model5\weights\best.pt"
    trocr_model = r"C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\OpenSource\TR\trocr-base-printed"
    test_image = r"E:\15 - Fomration\OCR\ImageAndXML_Data\00920576.tif"
    # Detect and OCR
    detect_and_ocr(test_image, detector_model, trocr_model)
