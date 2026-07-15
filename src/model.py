from typing import Optional

import torch
from torch import nn


class ESM2TransformerHeadClassifier(nn.Module):
    def __init__(
        self,
        esm_model_name: str,
        num_labels: int,
        dropout: float = 0.1,
        freeze_esm: bool = True,
        cache_dir: Optional[str] = None,
        transformer_dim: int = 256,
        transformer_layers: int = 1,
        transformer_heads: int = 8,
        transformer_ff_dim: int = 512,
        pooling: str = "mean",
    ):
        super().__init__()
        try:
            from transformers import AutoModel
        except ImportError as exc:
            raise ImportError(
                "Missing dependency: transformers. Install with "
                "`pip install -r requirements.txt`."
            ) from exc

        if pooling not in {"mean", "max", "attention"}:
            raise ValueError(f"unsupported pooling method: {pooling}")
        self.pooling = pooling
        self.esm = AutoModel.from_pretrained(esm_model_name, cache_dir=cache_dir)
        hidden_dim = int(self.esm.config.hidden_size)
        self.freeze_esm = freeze_esm
        if freeze_esm:
            for parameter in self.esm.parameters():
                parameter.requires_grad = False

        self.input_projection = nn.Linear(hidden_dim, transformer_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=transformer_heads,
            dim_feedforward=transformer_ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_head = nn.TransformerEncoder(
            encoder_layer, num_layers=transformer_layers
        )
        self.output_norm = nn.LayerNorm(transformer_dim)
        self.pool_attention = (
            nn.Linear(transformer_dim, 1) if pooling == "attention" else None
        )
        self.classifier = nn.Linear(transformer_dim, num_labels)

    @staticmethod
    def residue_mask(
        attention_mask: torch.Tensor,
        special_tokens_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mask = attention_mask.bool()
        if special_tokens_mask is not None:
            mask = mask & ~special_tokens_mask.bool()
        return mask

    def head_state_dict(self):
        state_dict = {
            "input_projection": self.input_projection.state_dict(),
            "transformer_head": self.transformer_head.state_dict(),
            "output_norm": self.output_norm.state_dict(),
            "classifier": self.classifier.state_dict(),
        }
        if self.pool_attention is not None:
            state_dict["pool_attention"] = self.pool_attention.state_dict()
        return state_dict

    def load_head_state_dict(self, state_dict) -> None:
        self.input_projection.load_state_dict(state_dict["input_projection"])
        self.transformer_head.load_state_dict(state_dict["transformer_head"])
        self.output_norm.load_state_dict(state_dict["output_norm"])
        if self.pool_attention is not None:
            self.pool_attention.load_state_dict(state_dict["pool_attention"])
        self.classifier.load_state_dict(state_dict["classifier"])

    def pool_tokens(self, token_embeddings: torch.Tensor, mask: torch.Tensor):
        if self.pooling == "mean":
            numerator = (token_embeddings * mask.unsqueeze(-1).float()).sum(dim=1)
            denominator = mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
            return numerator / denominator
        if self.pooling == "max":
            minimum = torch.finfo(token_embeddings.dtype).min
            return token_embeddings.masked_fill(~mask.unsqueeze(-1), minimum).max(dim=1).values

        logits = self.pool_attention(token_embeddings).squeeze(-1)
        logits = logits.masked_fill(~mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=1)
        return (token_embeddings * weights.unsqueeze(-1)).sum(dim=1)

    def encode(self, input_ids, attention_mask, special_tokens_mask=None):
        if self.freeze_esm:
            self.esm.eval()
            with torch.no_grad():
                outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask)
            token_embeddings = outputs.last_hidden_state.detach()
        else:
            outputs = self.esm(input_ids=input_ids, attention_mask=attention_mask)
            token_embeddings = outputs.last_hidden_state

        mask = self.residue_mask(attention_mask, special_tokens_mask)
        x = self.input_projection(token_embeddings)
        x = self.transformer_head(x, src_key_padding_mask=~mask)
        x = self.output_norm(x)
        return self.pool_tokens(x, mask)

    def forward(self, input_ids, attention_mask, special_tokens_mask=None):
        return self.classifier(
            self.encode(input_ids, attention_mask, special_tokens_mask)
        )
