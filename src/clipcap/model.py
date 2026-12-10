"""ClipCap model: a mapper turns a CLIP embedding into a prefix read by GPT-2."""

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, GPT2LMHeadModel


class MLPMapper(nn.Module):
    def __init__(self, clip_dim, gpt_dim, prefix_length, hidden_ratio=0.5, dropout=0.0):
        super().__init__()
        self.prefix_length, self.gpt_dim = prefix_length, gpt_dim
        output_dim = prefix_length * gpt_dim
        hidden_dim = max(1, int(hidden_ratio * output_dim))
        layers = (nn.Linear(clip_dim, hidden_dim), nn.Tanh(), nn.Dropout(dropout))
        self.network = nn.Sequential(*layers, nn.Linear(hidden_dim, output_dim))

    def forward(self, embeddings):
        return self.network(embeddings).view(-1, self.prefix_length, self.gpt_dim)


class TransformerMapper(nn.Module):
    """Learned queries attend to the projected image; their outputs form the prefix."""

    def __init__(self, clip_dim, gpt_dim, prefix_length, num_layers=8, num_heads=8, dropout=0.0):
        super().__init__()
        self.prefix_length, self.gpt_dim = prefix_length, gpt_dim
        self.project = nn.Linear(clip_dim, prefix_length * gpt_dim)
        self.queries = nn.Parameter(torch.randn(prefix_length, gpt_dim) * 0.02)
        options = {"dropout": dropout, "batch_first": True, "norm_first": True}
        layer = nn.TransformerEncoderLayer(gpt_dim, num_heads, 2 * gpt_dim, **options)
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)

    def forward(self, embeddings):
        image_tokens = self.project(embeddings).view(-1, self.prefix_length, self.gpt_dim)
        queries = self.queries.unsqueeze(0).expand(len(embeddings), -1, -1)
        return self.encoder(torch.cat([image_tokens, queries], dim=1))[:, self.prefix_length :]


class ClipCaptionModel(nn.Module):
    def __init__(self, gpt2, mapper, freeze_gpt2):
        super().__init__()
        self.gpt2, self.mapper, self.freeze_gpt2 = gpt2, mapper, freeze_gpt2
        self.prefix_length = mapper.prefix_length
        self.gpt2.requires_grad_(not freeze_gpt2)

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_gpt2:
            self.gpt2.eval()  # no dropout in a frozen GPT-2
        return self

    def checkpoint_state(self):
        """Weights worth saving: a frozen GPT-2 is the pretrained one, so it is left out."""
        state = self.state_dict()
        return {k: v for k, v in state.items() if not (self.freeze_gpt2 and k.startswith("gpt2."))}

    def embed_tokens(self, tokens):
        return self.gpt2.get_input_embeddings()(tokens)

    def forward(self, embeddings, tokens, mask):
        inputs = torch.cat([self.mapper(embeddings), self.embed_tokens(tokens)], dim=1)
        attention_mask = F.pad(mask, (self.prefix_length, 0), value=True).long()
        all_logits = self.gpt2(inputs_embeds=inputs, attention_mask=attention_mask).logits
        # Position p predicts p + 1: the last prefix position predicts the first caption token.
        logits = all_logits[:, self.prefix_length - 1 : -1]
        labels = tokens.masked_fill(~mask, -100)  # ignored by the loss
        return F.cross_entropy(logits.flatten(0, 1), labels.flatten()), logits


def load_gpt2(name):
    return GPT2LMHeadModel.from_pretrained(name)


def load_tokenizer(name):
    return AutoTokenizer.from_pretrained(name)


def build_model(cfg, clip_dim, gpt2):
    size = (clip_dim, gpt2.config.n_embd, cfg["prefix_length"])
    if cfg["mapper_type"] == "mlp":
        mapper = MLPMapper(*size, cfg["mapper_hidden_ratio"], cfg["mapper_dropout"])
    else:
        depth, heads = cfg["mapper_num_layers"], cfg["mapper_num_heads"]
        mapper = TransformerMapper(*size, depth, heads, cfg["mapper_dropout"])
    return ClipCaptionModel(gpt2, mapper, cfg["freeze_gpt2"])


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)["model"]
    missing, _ = model.load_state_dict(state, strict=False)
    required = ("mapper.",) if model.freeze_gpt2 else ("mapper.", "gpt2.transformer.wte.weight")
    if lost := [key for key in missing if key.startswith(required)]:
        raise ValueError(f"{path} does not match the model, missing: {lost[:3]}")
