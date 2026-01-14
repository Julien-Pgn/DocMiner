"""
Text classification with a simple TextCNN.

This script make predictions using a trained TextCNN model.
Input data : String
Output : Predicted class label
"""

import json
from pathlib import Path
import pandas as pd
import os
import torch
import torch.nn.functional as F

# Import the same model definition used during training
from src.Utils.textCNN import TextCNN

class Utils:

    def simple_tokenize(self, text):
        return text.lower().split()

    def encode_text(self, text, vocab, max_len, pad_id=0, unk_id=1):
        tokens = self.simple_tokenize(str(text))
        ids = [vocab.get(tok, unk_id) for tok in tokens][:max_len]
        if len(ids) < max_len:
            ids += [pad_id] * (max_len - len(ids))
        return ids



class predictor:
    def __init__(
        self,
        model_dir,
        embed_dim,
        num_filters ,
        kernel_sizes = (3, 4, 5),
        dropout = 0.5,
        max_len = 128,
        device = None,
    ):
        """Loader/predictor for a trained TextCNN.

        Args:
            model_dir: directory containing textcnn.pt, vocab.json, labels.json
            embed_dim: embedding dimension used during training
            num_filters: number of filters per kernel size used during training
            kernel_sizes: iterable of kernel sizes used during training
            dropout: dropout used during training
            max_len: max sequence length used during training
            device: force device (cpu or cuda); defaults to cuda if available
        """

        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "textcnn.pt"
        self.vocab_path = self.model_dir / "vocab.json"
        self.labels_path = self.model_dir / "labels.json"
        self.embed_dim = embed_dim
        self.num_filters = num_filters
        self.kernel_sizes = list(kernel_sizes)
        self.dropout = dropout
        self.max_len = max_len
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.utils = Utils()

        self._load_artifacts()
        self._build_model()

    def _load_artifacts(self):
        with open(self.vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        with open(self.labels_path, "r", encoding="utf-8") as f:
            self.label2id = json.load(f)
        # Invert label mapping for readable predictions
        self.id2label = {v: k for k, v in self.label2id.items()}

    def _build_model(self):
        vocab_size = len(self.vocab)
        num_classes = len(self.label2id)
        self.model = TextCNN(
            vocab_size=vocab_size,
            embed_dim=self.embed_dim,
            num_classes=num_classes,
            kernel_sizes=self.kernel_sizes,
            num_filters=self.num_filters,
            dropout=self.dropout,
        ).to(self.device)
        state = torch.load(self.model_path, map_location=self.device)
        # We saved state_dict during training
        if isinstance(state, dict) and "state_dict" in state:
            self.model.load_state_dict(state["state_dict"])
        else:
            self.model.load_state_dict(state)
        self.model.eval()

    def _encode(self, text: str) -> torch.Tensor:
        ids = self.utils.encode_text(text, self.vocab, max_len=self.max_len)
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def predict(self, input_text: str):
        """Return (pred_label, pred_id)."""
        with torch.no_grad():
            input_tensor = self._encode(input_text)
            logits = self.model(input_tensor)
            pred_id = int(torch.argmax(logits, dim=1).item())
            pred_label = self.id2label.get(pred_id, pred_id)
            return pred_label, pred_id

class load_input:
    def __init__(self,
                 model_path = r"C:\Users\jules.robin\Documents\GitHub\Formation\Projet\py\Utils\OpenSource\TR\bounding boxes\Context\custom\GS\best\grid_search_7"):
        """Load input data from a file or folder.

        Args:
            input_file: path to a text file with one input per line
            input_folder: path to a folder containing text files
        """
        self.model_path = model_path

    def load_file(self):
        inputs = []
        df = pd.read_csv(self.input_file)
        for text in df['text']:
            inputs.append(text)
        return inputs
    def load_folder(self):
        inputs = []
        for files in os.listdir(self.input_folder):
            if files.endswith('.txt'):
                file_path = os.path.join(self.input_folder, files)
                df = pd.read_csv(file_path)
                for text in df['text']:
                    inputs.append(text)
        return inputs
    def load_model(self):
        self.predictor_instance = predictor(
            model_dir=self.model_path,
            embed_dim=100,
            num_filters=128,
            kernel_sizes=(3, 4, 5),
            dropout=0.5,
            max_len=128,
        )
    def process(self, input_file=None, input_folder=None):
        self.load_model()
        if input_file:
            inputs = self.load_file()
            for text in inputs:
                predicted_label, predicted_id = self.predictor_instance.predict(text)
                print(f"Input: {text} => Predicted Label: {predicted_label}, Predicted ID: {predicted_id}")
                return predicted_label, predicted_id
        elif input_folder:
            inputs = self.load_folder()
            for text in inputs:
                predicted_label, predicted_id = self.predictor_instance.predict(text)
                print(f"Input: {text} => Predicted Label: {predicted_label}, Predicted ID: {predicted_id}")
        else:
            raise ValueError("Either input_file or input_folder must be provided.")
 