"""
Script to connect text line detection with TrOCR for full document OCR.
"""

from model import TextLineDetector
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image, ImageDraw
import os
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# Suppress TensorFlow messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
def group_boxes(boxes, threshold=20):
    """
    Group bounding boxes into larger text zones when their edges are close.

    Rules for two boxes to be grouped:
      - They horizontally overlap (or nearly touch) **and** their vertical gap is <= threshold; or
      - They vertically overlap (or nearly touch) **and** their horizontal gap is <= threshold.

    Args:
        boxes: YOLO result boxes (each has .xyxy tensor)
        threshold: Maximum edge gap (pixels) to consider boxes connected

    Returns:
        grouped_boxes: list[list[box]] original box objects per group
        containers:   list[(x1, y1, x2, y2)] merged rectangles per group
    """

    if not boxes:
        return [], []

    # Extract numeric coords once for efficiency
    coords = []  # (x1, y1, x2, y2)
    for b in boxes:
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        coords.append((x1, y1, x2, y2))

    def overlaps_or_close(a1, a2, b1, b2, gap):
        """Check if intervals [a1,a2] and [b1,b2] overlap or are within gap."""
        return not (a2 + gap < b1 or b2 + gap < a1)

    def connected(idx_a, idx_b):
        """Check if boxes at idx_a and idx_b are connected based on grouping rules."""
        x1a, y1a, x2a, y2a = coords[idx_a]
        x1b, y1b, x2b, y2b = coords[idx_b]

        # Horizontal overlap and small vertical gap
        vertical_gap = max(0, max(y1b - y2a, y1a - y2b))
        horizontal_overlap = overlaps_or_close(x1a, x2a, x1b, x2b, gap=0)

        # Vertical overlap and small horizontal gap
        horizontal_gap = max(0, max(x1b - x2a, x1a - x2b))
        vertical_overlap = overlaps_or_close(y1a, y2a, y1b, y2b, gap=0)

        return (horizontal_overlap and vertical_gap <= threshold) or (
            vertical_overlap and horizontal_gap <= threshold
        )

    # Build connectivity graph and BFS to get groups
    n = len(boxes)
    visited = [False] * n
    groups = []

    for i in range(n):
        if visited[i]:
            continue
        queue = [i]
        visited[i] = True
        group_idx = []
        while queue:
            cur = queue.pop()
            group_idx.append(cur)
            for j in range(n):
                if visited[j] or j == cur:
                    continue
                if connected(cur, j):
                    visited[j] = True
                    queue.append(j)
        groups.append(group_idx)

    grouped_boxes = []
    containers = []
    for idx_group in groups:
        grouped_boxes.append([boxes[i] for i in idx_group])
        xs1 = [coords[i][0] for i in idx_group]
        ys1 = [coords[i][1] for i in idx_group]
        xs2 = [coords[i][2] for i in idx_group]
        ys2 = [coords[i][3] for i in idx_group]
        containers.append((min(xs1), min(ys1), max(xs2), max(ys2)))

    print(f"Number of grouped boxes: {len(containers)}")
    return grouped_boxes, containers

def detect_and_ocr(image_path, detector_model_path, trocr_model_path):
    """
    Detect text lines in document and perform OCR on each line
    
    Args:
        image_path: Path to document image
        detector_model_path: Path to trained YOLO detector
        trocr_model_path: Path to TrOCR model
    """
    detector = TextLineDetector(data_dir='dummy')
    detector.load_model(detector_model_path)
    results = detector.predict(image_path, conf=0.3)
    
    processor = TrOCRProcessor.from_pretrained(trocr_model_path, use_fast=True)
    model = VisionEncoderDecoderModel.from_pretrained(trocr_model_path)
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    # Regroup the closest boxes into text zone. Based on the distance between boxes's edges.
    # Then sort boxes in each zone from top to bottom.
    for result in results:
        boxes = result.boxes
        grouped_boxes, countainer = group_boxes(boxes, threshold=20)
        # Flatten grouped boxes back into result.boxes
        result.countainer = countainer

    full_text = []
    for result in results:
        boxes = result.boxes
        countainer = result.countainer
        for countained in tqdm(countainer, desc="Processing text zones"):
            x1c, y1c, x2c, y2c = countained
            zone_text = []
            for box in boxes:
                # Get bounding box coordinates (xyxy format)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                # Check if box is inside the current container
                if not (x1 >= x1c and y1 >= y1c and x2 <= x2c and y2 <= y2c):
                    continue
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
                    continue
                draw.rectangle([x1, y1, x2, y2], outline='green', width=2)
                draw.text((x1, y1 - 10), text, fill='green')
                full_text.append(text)
                zone_text.append(text)
            draw.rectangle([x1c, y1c, x2c, y2c], outline='red', width=2)
            print(f"\nText zone OCR result:\n" + "\n".join(zone_text))
            

    plt.imshow(image)
    plt.axis('off')
    plt.show()

    # print("\n=== Full Document Text ===")
    # print("\n".join(full_text))
    
    return full_text


if __name__ == "__main__":

    detector_model = r"C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\OpenSource\TR\bounding boxes\text_detection_text_line_filtered\text_line_text_line_filtered_model5\weights\best.pt"
    trocr_model = r"C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\OpenSource\TR\trocr-base-printed"
    test_image = r"E:\15 - Fomration\OCR\ImageAndXML_Data\00920576.tif"
    # Detect and OCR
    detect_and_ocr(test_image, detector_model, trocr_model)
