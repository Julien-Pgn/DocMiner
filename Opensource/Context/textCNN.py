"""
Text classification with a simple TextCNN.

Expected data layout:
- data_dir/train.csv with columns: text,label
- data_dir/val.csv with columns: text,label
- data_dir/test.csv with columns: text,label

This script builds a vocab from train, encodes text to fixed-length
sequences, trains a TextCNN, evaluates on val/test, and saves the best model
plus vocab/label mappings under output_dir.
"""

import json
import random
from collections import Counter
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset


def set_seed(seed=42):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed_all(seed)


def simple_tokenize(text):
	return text.lower().split()


def build_vocab(texts, min_freq=1, max_size=50000):
	"""
	Build a vocabulary dictionary mapping tokens to unique IDs.
	
	:param texts: Iterable of text strings to build the vocabulary from
	:param min_freq: Minimum frequency a token must have to be included
	:param max_size: Maximum size of the vocabulary
	"""
	counter = Counter()
	for t in texts:
		counter.update(simple_tokenize(str(t)))

	# Reserve 0 for PAD, 1 for UNK
	vocab = {"<pad>": 0, "<unk>": 1}
	for token, freq in counter.most_common():
		if freq < min_freq:
			continue
		if len(vocab) >= max_size:
			break
		vocab[token] = len(vocab)
	return vocab


def encode_text(text, vocab, max_len, pad_id=0, unk_id=1):
	"""
	Encode text into a list of token IDs with padding/truncation.
	
	:param text: Input text string to encode
	:param vocab: Vocabulary dictionary mapping tokens to IDs
	:param max_len: Maximum length of the output ID list
	:param pad_id: ID used for padding
	:param unk_id: ID used for unknown tokens
	:return: List of token IDs of length max_len
	"""
	tokens = simple_tokenize(str(text))
	ids = [vocab.get(tok, unk_id) for tok in tokens][:max_len]
	if len(ids) < max_len:
		ids += [pad_id] * (max_len - len(ids))
	return ids



class TextCnnDataset(Dataset):
	def __init__(self, df, vocab, label2id, max_len=256):
		self.df = df.reset_index(drop=True)
		self.vocab = vocab
		self.label2id = label2id
		self.max_len = max_len

	def __len__(self):
		return len(self.df)

	def __getitem__(self, idx):
		row = self.df.iloc[idx]
		input_ids = torch.tensor(encode_text(row.text, self.vocab, self.max_len), dtype=torch.long)
		label = torch.tensor(self.label2id[row.label], dtype=torch.long)
		return input_ids, label


class TextCNN(nn.Module):
	def __init__(self, vocab_size, embed_dim, num_classes, kernel_sizes, num_filters, dropout, pretrained_embeddings=None, freeze_embedding=False):
		super().__init__()
		self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
		if pretrained_embeddings is not None:
			self.embedding.weight.data.copy_(pretrained_embeddings)
			if freeze_embedding:
				self.embedding.weight.requires_grad = False
		self.convs = nn.ModuleList([nn.Conv2d(1, num_filters, (k, embed_dim)) for k in kernel_sizes])
		self.dropout = nn.Dropout(dropout)
		self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

	def forward(self, input_ids):
		x = self.embedding(input_ids)  # (batch, seq_len, embed_dim)
		x = x.unsqueeze(1)  # (batch, 1, seq_len, embed_dim)
		conv_outs = [F.relu(conv(x)).squeeze(3) for conv in self.convs]
		pooled = [F.max_pool1d(t, t.size(2)).squeeze(2) for t in conv_outs]
		concat = torch.cat(pooled, dim=1)
		dropped = self.dropout(concat)
		return self.fc(dropped)


def compute_class_weights(labels, num_classes):
	"""
	Compute class weights inversely proportional to class frequencies
	
	:param labels: List or iterable of class labels
	:param num_classes: Total number of classes
	"""
	counts = Counter(labels)
	total = len(labels)
	weights = [total / (counts[i] if counts[i] > 0 else 1) for i in range(num_classes)]
	weights = torch.tensor(weights, dtype=torch.float)
	return weights / weights.sum() * num_classes


def accuracy(preds, labels):
	return (preds == labels).float().mean().item()


def run_epoch(model, loader, criterion, optimizer, device, train=True):
	if train:
		model.train()
	else:
		model.eval()

	total_loss = 0.0
	total_acc = 0.0
	total_count = 0

	for input_ids, labels in loader:
		input_ids = input_ids.to(device)
		labels = labels.to(device)

		if train:
			optimizer.zero_grad()

		logits = model(input_ids)
		loss = criterion(logits, labels)

		if train:
			loss.backward()
			optimizer.step()

		preds = logits.argmax(dim=1)
		batch_size = labels.size(0)
		total_loss += loss.item() * batch_size
		total_acc += accuracy(preds, labels) * batch_size
		total_count += batch_size

	return total_loss / total_count, total_acc / total_count


def save_artifacts(output_dir, model, vocab, label2id):
	output_dir.mkdir(parents=True, exist_ok=True)
	torch.save(model.state_dict(), output_dir / "textcnn.pt")
	with open(output_dir / "vocab.json", "w", encoding="utf-8") as f:
		json.dump(vocab, f, ensure_ascii=False, indent=2)
	with open(output_dir / "labels.json", "w", encoding="utf-8") as f:
		json.dump(label2id, f, ensure_ascii=False, indent=2)


def load_splits(data_dir):
	def read_split(name):
		path = data_dir / f"{name}.csv"
		if not path.exists():
			raise FileNotFoundError(f"Missing {path}. Expected columns: text,label")
		df = pd.read_csv(path)
		if "text" not in df.columns or "label" not in df.columns:
			raise ValueError(f"{path} must have columns: text,label")
		return df

	return read_split("train"), read_split("val"), read_split("test")


DEFAULT_CONFIG = {
	"data_dir": r"C:\Users\jules.robin\Documents\09 - Python\Formation\Projet\Data\TextCNN_dataset",
	"output_dir": "textcnn_5",
	"max_len": 128,
	"embed_dim": 64,
	"weight_decay": 1e-4,
	"num_filters": 64,
	"kernel_sizes": "3,4,5",
	"dropout": 0.7,
	"batch_size": 32,
	"epochs": 50,
	"lr": 1e-3,
	"min_freq": 1,
	"max_vocab": 50000,
	"seed": 42,
	"patience": 10,
	"weight_decay": 1e-4,
	"lr_scheduler_factor": 0.5,
	"lr_scheduler_patience": 3,
	"lr_scheduler_min_lr": 1e-6,
}


def main(config=None):
	cfg = DEFAULT_CONFIG.copy()
	if config:
		cfg.update(config)

	set_seed(cfg["seed"])
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	data_dir = Path(cfg["data_dir"])
	output_dir = Path(cfg["output_dir"])
	# Create Datasets and DataLoaders
	train_df, val_df, test_df = load_splits(data_dir)
	label_list = sorted(train_df.label.unique())
	label2id = {lbl: i for i, lbl in enumerate(label_list)}
	# Build vocab from training data
	vocab = build_vocab(train_df.text.tolist(), min_freq=cfg["min_freq"], max_size=cfg["max_vocab"])
	# Create Dataset and DataLoader
	train_ds = TextCnnDataset(train_df, vocab, label2id, max_len=cfg["max_len"])
	val_ds = TextCnnDataset(val_df, vocab, label2id, max_len=cfg["max_len"])
	test_ds = TextCnnDataset(test_df, vocab, label2id, max_len=cfg["max_len"])
	# Create DataLoaders
	train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
	val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False)
	test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False)
	# Initialize model, criterion, optimizer, scheduler
	num_classes = len(label2id)
	kernel_sizes = [int(k) for k in cfg["kernel_sizes"].split(",")]
	# kernel_sizes = [3,4,5]

	
	model = TextCNN(
		vocab_size=len(vocab),
		embed_dim=cfg["embed_dim"],
		num_classes=num_classes,
		kernel_sizes=kernel_sizes,
		num_filters=cfg["num_filters"],
		dropout=cfg["dropout"],
	).to(device)

	class_weights = compute_class_weights([label2id[l] for l in train_df.label.tolist()], num_classes)
	criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
	optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
	scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=cfg["lr_scheduler_factor"], 
								   patience=cfg["lr_scheduler_patience"], min_lr=cfg["lr_scheduler_min_lr"])

	best_val_acc = 0.0
	for epoch in range(1, cfg["epochs"] + 1):
		train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
		val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
		print(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

		scheduler.step(val_loss)

		if val_acc > best_val_acc:
			best_val_acc = val_acc
			save_artifacts(output_dir, model, vocab, label2id)
			print(f"Saved new best model to {output_dir}")

	# Reload best model for test evaluation
	if (output_dir / "textcnn.pt").exists():
		model.load_state_dict(torch.load(output_dir / "textcnn.pt", map_location=device))

	test_loss, test_acc = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
	print(f"Test: loss={test_loss:.4f} acc={test_acc:.4f}")
	
	return {"best_val_acc": best_val_acc, "test_acc": test_acc, "test_loss": test_loss}


def grid_search(param_grid):
	'''
	Compute class weights inversely proportional to class frequencies

	:param param_grid: Dictionary where keys are parameter names and values are lists of parameter settings to try
	'''
	
	param_names = list(param_grid.keys())
	param_values = list(param_grid.values())
	
	results = []
	
	for values in itertools.product(*param_values):
		config = DEFAULT_CONFIG.copy()
		params = dict(zip(param_names, values))
		config.update(params)
		
		config["output_dir"] = f"grid_search_{len(results)}"
		
		print(f"\n{'='*80}")
		print(f"Running experiment {len(results)+1} with params:")
		for k, v in params.items():
			print(f"  {k}: {v}")
		print(f"{'='*80}\n")
		
		metrics = main(config)
		
		result = {"params": params, "metrics": metrics}
		results.append(result)
		
		print(f"\nResult: val_acc={metrics['best_val_acc']:.4f}, test_acc={metrics['test_acc']:.4f}")
	
	results_sorted = sorted(results, key=lambda x: x["metrics"]["best_val_acc"], reverse=True)
	
	print(f"\n{'='*80}")
	print("GRID SEARCH RESULTS (sorted by best_val_acc):")
	print(f"{'='*80}")
	for i, result in enumerate(results_sorted):
		print(f"\nRank {i+1}:")
		print(f"  Params: {result['params']}")
		print(f"  Val Acc: {result['metrics']['best_val_acc']:.4f}")
		print(f"  Test Acc: {result['metrics']['test_acc']:.4f}")
	
	with open("grid_search_results.json", "w") as f:
		json.dump(results_sorted, f, indent=2)
	print(f"\nResults saved to grid_search_results.json")
	
	return results_sorted


if __name__ == "__main__":
	main()
