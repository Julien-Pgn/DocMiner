"""
Script to connect text line detection with TrOCR for full document OCR.
"""

import io
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from tqdm import tqdm

from src.Categorie import load_input
from src.Utils.model import TextLineDetector

class BB_OCR:
    def __init__(self, 
                 detector_model_path=r"C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\OpenSource\TR\bounding boxes\text_detection_text_line_filtered\text_line_text_line_filtered_model5\weights\best.pt", 
                 trocr_model_path=r"C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\OpenSource\TR\trocr-base-printed"):
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
        self.detector_model_path = detector_model_path
        self.trocr_model_path = trocr_model_path
    def group_boxes(self, boxes, threshold=20):
        """
        Group bounding boxes into larger text zones when their edges are close.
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
        return grouped_boxes, containers

    def detect_and_ocr(self, image_path=None, image=None):
        """
        Detect text lines in document and perform OCR on each line.
        Then group lines into text zones and classify each zone.
        Args:
            image_path: Path to document image
            image: PIL Image object
        """
        ##
        cat_model = load_input()
        cat_model.load_model()
        ##

        detector = TextLineDetector()
        detector.load_model(self.detector_model_path)

        # Accept either a file path or a file-like object (e.g., Streamlit UploadedFile)
        temp_path = None
        if image_path is None:
            if image is None:
                raise ValueError("Provide either image_path or image file-like object")

            # Read bytes from the file-like object and persist to a temp file for YOLO
            if hasattr(image, "seek"):
                image.seek(0)
            if hasattr(image, "getvalue"):
                image_bytes = image.getvalue()
            else:
                image_bytes = image.read()
            suffix = Path(getattr(image, "name", "upload")).suffix or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(image_bytes)
                temp_path = tmp.name
            image_path = temp_path
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            if hasattr(image, "seek"):
                image.seek(0)
        else:
            image = Image.open(image_path).convert("RGB")

        results = detector.predict(image_path, conf=0.3)
        
        processor = TrOCRProcessor.from_pretrained(self.trocr_model_path, use_fast=True)
        model = VisionEncoderDecoderModel.from_pretrained(self.trocr_model_path)
        draw = ImageDraw.Draw(image)
        # Regroup the closest boxes into text zone. Based on the distance between boxes's edges.
        # Then sort boxes in each zone from top to bottom.
        for result in results:
            boxes = result.boxes
            grouped_boxes, countainer = self.group_boxes(boxes, threshold=20)
            # Flatten grouped boxes back into result.boxes
            result.countainer = countainer

        full_text = []
        indexed_text = {}
        for result in results:
            boxes = result.boxes
            countainer = result.countainer
            for countained in countainer:
                x1c, y1c, x2c, y2c = countained
                zone_text = []
                skipper_count = 0
                boxes_count = 0
                for box in boxes:
                    # Get bounding box coordinates (xyxy format)
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    # Check if box is inside the current container
                    if not (x1 >= x1c and y1 >= y1c and x2 <= x2c and y2 <= y2c):
                        continue
                    confidence = box.conf[0].item()
                    boxes_count += 1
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
                        skipper_count += 1
                        continue
                    draw.rectangle([x1, y1, x2, y2], outline='green', width=2)
                    draw.text((x2, y1 - 10), text, fill='green')
                    full_text.append(text)
                    zone_text.append(text)
                label, pred_id = cat_model.predictor_instance.predict(" ".join(zone_text))
                # Add rectangle around the text zone with the predicted category
                if boxes_count == skipper_count:
                    continue
                draw.rectangle([x1c, y1c, x2c, y2c], outline='red', width=2)
                draw.text((x1c, y1c - 10), label, fill='red')
                indexed_text[f"Zone ({x1c},{y1c},{x2c},{y2c})"] = {
                    "text": zone_text,
                    "predicted_label": label,
                    "predicted_id": pred_id
                }
                
        
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        return full_text, indexed_text, image
