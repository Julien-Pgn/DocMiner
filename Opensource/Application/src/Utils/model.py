"""
Detect text lines in images using YOLO model and format data for OCR processing.
"""
from ultralytics import YOLO

class TextLineDetector:   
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
            save=False,
            project='predictions',
            name='text_lines'
        )
        
        return results
    
    
    def load_model(self, model_path):
        """Load a trained model"""
        self.model = YOLO(model_path)
        print(f"Loaded model from {model_path}")