from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import warnings
import os

# Suppress TensorFlow messages
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Suppress transformers warnings
warnings.filterwarnings('ignore')
class TROCR:
    def __init__(self, trocr_path, image = None, image_path = None):
        self.trocr_path = trocr_path
        self.image = image
        self.image_path = image_path
    def run(self):
        """
        Run TrOCR model to extract text from image.
        Returns:
        str: Extracted text from the image.
        """
        processor = TrOCRProcessor.from_pretrained(
            self.trocr_path,
            use_fast=True
        )
        model = VisionEncoderDecoderModel.from_pretrained(self.trocr_path)

        # load image from the IAM dataset
        if self.image is not None:
            image = self.image.convert("RGB")
        elif self.image_path is not None:
            image = Image.open(self.image_path).convert("RGB")
        else:
            raise ValueError("Either image or image_path must be provided.")

        pixel_values = processor(image, return_tensors="pt").pixel_values
        generated_ids = model.generate(pixel_values)

        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return generated_text
if __name__ == "__main__":
    trocr = TROCR(
        trocr_path="path_to_your_downloaded_trocr_model_folder",
        image_path="path_to_your_image_file"
    )
    text = trocr.run()
    print("Extracted Text:", text)