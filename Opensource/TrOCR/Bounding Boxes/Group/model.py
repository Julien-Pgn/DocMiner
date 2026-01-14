"""
YOLO Transfer Learning for Text Line Detection
Converts CSV bounding box data to YOLO format and trains a model to detect text lines
"""

import os
import pandas as pd
import ast
import shutil
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
import yaml

class TextLineDetector:
    def __init__(self, data_dir, output_dir='yolo_dataset'):
        """
        Initialize the text line detector
        
        Args:
            data_dir: Directory containing images and corresponding CSV files
            output_dir: Directory where YOLO-formatted dataset will be created
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.model = None
        
    def convert_to_yolo_format(self, coords, img_width, img_height):
        """
        Convert polygon coordinates to YOLO bounding box format
        
        Args:
            coords: List of 4 points [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            img_width: Image width
            img_height: Image height
            
        Returns:
            Tuple (x_center, y_center, width, height) normalized to [0,1]
        """
        # Extract all x and y coordinates
        x_coords = [point[0] for point in coords]
        y_coords = [point[1] for point in coords]
        
        # Calculate bounding box
        x_min = min(x_coords)
        x_max = max(x_coords)
        y_min = min(y_coords)
        y_max = max(y_coords)
        
        # Calculate center, width, height
        width = x_max - x_min
        height = y_max - y_min
        x_center = x_min + width / 2
        y_center = y_min + height / 2
        
        # Normalize to [0, 1]
        x_center_norm = x_center / img_width
        y_center_norm = y_center / img_height
        width_norm = width / img_width
        height_norm = height / img_height
        
        return x_center_norm, y_center_norm, width_norm, height_norm
    
    def is_valid_coords(self, coords_str):
        """
        Check if coordinates are valid (not None and not duplicates)
        
        Args:
            coords_str: String representation of coordinates
            
        Returns:
            Boolean indicating if coords are valid
        """
        # Check for None values
        if coords_str == '[[None, None], [None, None], [None, None], [None, None]]':
            return False
        
        try:
            coords = ast.literal_eval(coords_str)
            
            # Check if all points are the same (duplicate coordinates)
            if len(set(tuple(point) for point in coords)) == 1:
                return False
            # Check for None in coordinates and size of the box
            if any(None in point for point in coords):
                return False
            xs = [point[0] for point in coords]
            ys = [point[1] for point in coords]
            if (max(xs) - min(xs)) < 5 or (max(ys) - min(ys)) < 5:
                return False
            return True
        except:
            return False
    
    def prepare_dataset(self, train_ratio=0.8, val_ratio=0.1):
        """
        Prepare YOLO dataset from CSV files
        
        Args:
            train_ratio: Proportion of data for training
            val_ratio: Proportion of data for validation
        """
        # Create directory structure
        for split in ['train', 'val', 'test']:
            (self.output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
            (self.output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Find all CSV files
        csv_files = list(self.data_dir.glob('*.csv'))
        print(f"Found {len(csv_files)} CSV files")
        
        total_boxes = 0
        processed_images = 0
        skipped_images = 0
        
        for csv_file in csv_files:
            # Find corresponding image
            img_name = csv_file.stem
            img_file = None
            for ext in ['.png', '.jpg', '.jpeg', '.tif', '.tiff']:
                potential_img = self.data_dir / f"{img_name}{ext}"
                if potential_img.exists():
                    img_file = potential_img
                    break
            
            if img_file is None:
                print(f"Warning: No image found for {csv_file.name}")
                continue
            
            # Read CSV
            try:
                df = pd.read_csv(csv_file)
            except Exception as e:
                print(f"Error reading {csv_file.name}: {e}")
                continue
            
            if 'line_coords' not in df.columns:
                print(f"Warning: 'line_coords' column not found in {csv_file.name}")
                continue
            
            # Remove duplicates
            df = df.drop_duplicates(subset=['line_coords'])
            
            # Filter valid coordinates
            valid_boxes = []
            for _, row in df.iterrows():
                if self.is_valid_coords(str(row['line_coords'])):
                    try:
                        coords = ast.literal_eval(row['line_coords'])
                        valid_boxes.append(coords)
                    except:
                        pass
            
            if len(valid_boxes) == 0:
                skipped_images += 1
                continue
            
            # Get image dimensions
            try:
                img = Image.open(img_file)
                img_width, img_height = img.size
                img.close()
            except Exception as e:
                print(f"Error opening image {img_file.name}: {e}")
                continue
            
            # Determine split
            import random
            rand_val = random.random()
            if rand_val < train_ratio:
                split = 'train'
            elif rand_val < train_ratio + val_ratio:
                split = 'val'
            else:
                split = 'test'
            
            # Copy image
            dest_img = self.output_dir / split / 'images' / img_file.name
            shutil.copy(img_file, dest_img)
            
            # Create label file
            label_file = self.output_dir / split / 'labels' / f"{img_name}.txt"
            with open(label_file, 'w') as f:
                for coords in valid_boxes:
                    x_center, y_center, width, height = self.convert_to_yolo_format(
                        coords, img_width, img_height
                    )
                    # Class 0 for text line
                    f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                    total_boxes += 1
            
            processed_images += 1
        
        print(f"\nDataset preparation complete!")
        print(f"Processed: {processed_images} images")
        print(f"Skipped: {skipped_images} images (no valid boxes)")
        print(f"Total bounding boxes: {total_boxes}")
        
        # Create data.yaml
        self.create_data_yaml()
    
    def create_data_yaml(self):
        """Create YOLO data configuration file"""
        data_yaml = {
            'path': str(self.output_dir.absolute()),
            'train': 'train/images',
            'val': 'val/images',
            'test': 'test/images',
            'nc': 1,  # Number of classes
            'names': ['text_line']  # Class names
        }
        
        yaml_path = self.output_dir / 'data.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(data_yaml, f, default_flow_style=False)
        
        print(f"Created {yaml_path}")
        return yaml_path
    
    def train(self, model_path='yolo11m.pt', epochs=100, imgsz=640, batch=16):
        """
        Train YOLO model using transfer learning
        
        Args:
            model_path: Path to pre-trained YOLO model
            epochs: Number of training epochs
            imgsz: Image size
            batch: Batch size
        """
        # Load pre-trained model
        self.model = YOLO(model_path)
        
        # Train
        results = self.model.train(
            data=str(self.output_dir / 'data.yaml'),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=5,
            save=True,
            device='cpu',  # Use 'cpu' if no GPU
            project='text_detection_runs',
            name='text_line_detector'
        )
        
        return results
    
    def validate(self):
        """Validate the trained model"""
        if self.model is None:
            raise ValueError("No model loaded. Train or load a model first.")
        
        results = self.model.val()
        return results
    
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
            save=True,
            project='predictions',
            name='text_lines'
        )
        
        return results
    
    def show_predictions(self, image_path, results, output_path=None):
        """
        Visualize predictions on the image
        
        Args:
            image_path: Path to image
            results: Prediction results from the model
            output_path: If provided, save the visualization to this path
        """
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        
        # Load image
        img = Image.open(image_path).convert("RGB")
        fig, ax = plt.subplots(1)
        ax.imshow(img)
        
        # Draw boxes
        valid_count = 0
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                conf = box.conf[0]
                if conf >= 0.25:
                    valid_count += 1
                    rect = patches.Rectangle(
                        (x1, y1), x2 - x1, y2 - y1,
                        linewidth=2, edgecolor='r', facecolor='none'
                    )
                    ax.add_patch(rect)
        
        plt.title(f"{Path(image_path).name} - {valid_count} text lines detected")
        
        if output_path:
            plt.savefig(output_path, bbox_inches='tight', dpi=150)
            print(f"Saved to: {output_path}")
        
        plt.show()
    
    def load_model(self, model_path):
        """Load a trained model"""
        self.model = YOLO(model_path)
        print(f"Loaded model from {model_path}")


# if __name__ == "__main__":
#     # Example usage
    
#     #Init
#     detector = TextLineDetector(
#         data_dir=r"E:\15 - Fomration\ImageAndXML_Data",
#         output_dir='yolo_text_detection'
#     )
    
#     #Prep dataset
    
#     detector.prepare_dataset(train_ratio=0.8, val_ratio=0.1)
    
#     # Train
#     model_path = r'C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\Transfert_Learning\Models\yolo11m.pt'
#     detector.train(
#         model_path=model_path,
#         epochs=200,
#         imgsz=640,
#         batch=16
#     )
    
#     #Val
#     detector.validate()
    
#     # Load trained model
#     detector.load_model(r"text_detection_runs/text_line_detector/weights/best.pt")
#     # Predict
#     results = detector.predict(r"E:\15 - Fomration\ImageAndXML_Data\10399225.tif", conf=0.3)
    
#     detector.show_predictions(r"E:\15 - Fomration\ImageAndXML_Data\10399225.tif", results, output_path=r"E:\15 - Fomration\ImageAndXML_Data\10399225_predictions.png")
#     # Print detected boxes
#     for result in results:
#         boxes = result.boxes
#         for box in boxes:
#             print(f"Box: {box.xyxy}, Confidence: {box.conf}")
