"""
Text classification with a simple TextCNN.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F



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
