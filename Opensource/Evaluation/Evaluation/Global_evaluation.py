import easyocr
import re
import random
import os
from difflib import SequenceMatcher
from PIL import Image, ImageDraw
from tqdm import tqdm
import pandas as pd

import torch
from ultralytics import YOLO
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, DonutProcessor

class EasyOCR:
    def __init__(self):
        self.reader = easyocr.Reader(['en'], gpu=False)

    def run(self, image_path):
        result = self.reader.readtext(image_path, detail=0)
        return " ".join(result)
class TrOCRProcessor_custom:
    def __init__(self, model_path, tr_path, use_fast=True):
        self.model = YOLO(model_path)
        self.tr_path = tr_path
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

    def predict(self, image_path, conf=0.25):
        """
        Predict text lines in an image
        
        Args:
            image_path: Path to image
            conf: Confidence threshold
            
        Returns:
            Detection results
        """
        if self.model is None:
            raise ValueError("No model loaded. Train or load a model first.")
        
        results = self.model.predict(
            source=image_path,
            conf=conf,
            save=False, # True
            project='predictions',
            name='text_lines'
        )
        
        return results
    def run(self, image_path):
        """
        Detect text lines in document and perform OCR on each line
        
        Args:
            image_path: Path to document image
            detector_model_path: Path to trained YOLO detector
            trocr_model_path: Path to TrOCR model
        """
        results = self.predict(image_path, conf=0.3)
        
        processor = TrOCRProcessor.from_pretrained(self.tr_path, use_fast=True)
        model = VisionEncoderDecoderModel.from_pretrained(self.tr_path)
        
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        
        full_text = []
        for result in results:
            boxes = result.boxes
            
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
                    continue
                draw.rectangle([x1, y1, x2, y2], outline='green', width=2)
                draw.text((x1, y1 - 10), text, fill='green')
                full_text.append(text)
        return " ".join(full_text)
class DonutProcessor_custom:
    def __init__(self, ):
        pass
    def run(self, image_path, model_name = r"C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\OpenSource\Donut\donut-base"):
        processor = DonutProcessor.from_pretrained(model_name)
        model = VisionEncoderDecoderModel.from_pretrained(model_name)
        image = Image.open(image_path).convert("RGB")
        task_prompt = "<s_ocr><s_answer>"
        pixel_values = processor(image, return_tensors="pt").pixel_values
        inputs = {
            "pixel_values": pixel_values,
            "decoder_input_ids": processor.tokenizer(
                task_prompt,
                add_special_tokens=False,
                return_tensors="pt"
            ).input_ids,
        }
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=512,
                num_beams=5,
                early_stopping=True,
                pad_token_id=processor.tokenizer.pad_token_id,
                eos_token_id=processor.tokenizer.eos_token_id,
            )
        sequence = processor.batch_decode(outputs, skip_special_tokens=False)[0]
        sequence = sequence.replace(processor.tokenizer.eos_token, "").replace(processor.tokenizer.pad_token, "")
        try:
            result = processor.token2json(sequence)
            # Extract text from the structured result
            if isinstance(result, dict):
                # Flatten dictionary values into a single string
                text_parts = []
                for key, value in result.items():
                    if isinstance(value, list):
                        text_parts.extend([str(item) for item in value])
                    else:
                        text_parts.append(str(value))
                return " ".join(text_parts)
        except Exception:
            pass
        # Return raw sequence as string if token2json fails
        return sequence

class Evaluation:
    def __init__(self, img_pth, label_pth):
        self.img_pth = img_pth
        self.label_pth = label_pth
        # parameters
        self.word_match_threshold = 0.8  # similarity threshold to count a word as detected
        self.min_token_len = 1           # ignore tokens shorter than this after normalization

    @staticmethod
    def _normalize_token(token):
        """Normalize tokens for robust matching: lower, strip surrounding punctuation, collapse underscores."""
        if token is None:
            return ""
        t = token.strip().lower()
        # replace underscores and multiple spaces
        t = t.replace('_', ' ')
        # remove leading/trailing punctuation
        t = re.sub(r"^[^0-9a-z]+|[^0-9a-z]+$", "", t)
        # collapse non-alnum inside but keep hyphens to help match things like 454-102
        t = re.sub(r"[^0-9a-z-]+", "", t)
        return t

    @staticmethod
    def _tokenize_text(text):
        """Split OCR output into tokens and normalize."""
        if not text:
            return []
        raw_tokens = re.split(r"\s+", text)
        tokens = [Evaluation._normalize_token(tok) for tok in raw_tokens]
        return [t for t in tokens if t]

    @staticmethod
    def _similarity(a, b):
        """Character-level similarity ratio between two strings (0..1)."""
        if not a and not b:
            return 1.0
        return SequenceMatcher(None, a, b).ratio()

    def _evaluate_single(self, label_words, ocr_text):
        """Evaluate one image: order-agnostic word detection and per-word char similarity."""
        # Normalize label tokens
        label_norm = [self._normalize_token(w) for w in label_words]
        label_norm = [w for w in label_norm if len(w) >= self.min_token_len]

        # Normalize OCR output tokens
        ocr_tokens = self._tokenize_text(ocr_text)
        ocr_tokens = [w for w in ocr_tokens if len(w) >= self.min_token_len]

        # Greedy best-match: each OCR token can be matched at most once
        unmatched_ocr = set(range(len(ocr_tokens)))
        per_word_similarity = []
        detected_count = 0

        for lw in label_norm:
            best_idx = None
            best_score = 0.0
            for idx in unmatched_ocr:
                score = self._similarity(lw, ocr_tokens[idx])
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx is not None:
                unmatched_ocr.remove(best_idx)
            # record similarity for this label word
            per_word_similarity.append(best_score)
            if best_score >= self.word_match_threshold:
                detected_count += 1

        total_label_words = len(label_norm) if label_norm else 1
        word_detection_pct = 100.0 * detected_count / total_label_words
        avg_char_match_pct = 100.0 * (sum(per_word_similarity) / total_label_words) if per_word_similarity else 0.0

        return {
            'total_label_words': total_label_words,
            'detected_words': detected_count,
            'word_detection_pct': word_detection_pct,
            'avg_char_match_pct': avg_char_match_pct,
            'per_word_similarity': per_word_similarity,
        }
    
    def evaluate(self, model_name, num_images=10):
        img_files = [f for f in os.listdir(self.img_pth) if f.endswith('.tif')]
        # Randomly select 500 images for evaluation
        selected_files = random.sample(img_files, min(num_images, len(img_files)))
        if model_name == "EASYOCR":
            model = EasyOCR()
        elif model_name == "TROCR":
            trocr_model = r"C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\OpenSource\TR\trocr-base-printed"
            model_pth = r"C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\OpenSource\TR\bounding boxes\text_detection_text_line_filtered\text_line_text_line_filtered_model5\weights\best.pt"   
            model = TrOCRProcessor_custom(model_path=model_pth,tr_path=trocr_model)
        elif model_name == "DONUT":
            model = DonutProcessor_custom()
        results = []
        print(f"Evaluating {len(selected_files)} images using {model_name}...")
        for file in tqdm(selected_files):
            image_path = os.path.join(self.img_pth, file)
            label_path = os.path.join(self.label_pth, file.replace('.tif', '.csv'))
            
            text = model.run(image_path=image_path)
            df = pd.read_csv(label_path)
            label_words = [str(x) for x in df['text'].fillna('').tolist()]

            metrics = self._evaluate_single(label_words=label_words, ocr_text=text)
            results.append({
                'file': file,
                **metrics
            })

        # Aggregate summaries
        if results:
            avg_word_detection = sum(r['word_detection_pct'] for r in results) / len(results)
            avg_char_match = sum(r['avg_char_match_pct'] for r in results) / len(results)
        else:
            avg_word_detection = 0.0
            avg_char_match = 0.0

        summary = {
            'images_evaluated': len(results),
            'avg_word_detection_pct': avg_word_detection,
            'avg_char_match_pct': avg_char_match,
        }

        # Return both per-image results and summary for downstream use
        return results, summary
if __name__ == "__main__":
    img_pth = r"E:\15 - Fomration\OCR\Image_XML_1"
    label_pth = r"E:\15 - Fomration\OCR\words_csv"

    evaluator = Evaluation(img_pth=img_pth, label_pth=label_pth)
    results, summary = evaluator.evaluate(model_name="DONUT", num_images=50)
    print("Summary:", summary)
    results, summary = evaluator.evaluate(model_name="TROCR", num_images=50)
    print("Summary:", summary)
    results, summary = evaluator.evaluate(model_name="EASYOCR", num_images=50)
    print("Summary:", summary)
