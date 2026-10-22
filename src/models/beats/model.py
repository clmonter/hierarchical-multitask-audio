# --------------------------------------------------------
# Adapted from BEATs: Audio Pre-Training with Acoustic Tokenizers
# (https://arxiv.org/abs/2212.09058)
# Original source: https://github.com/microsoft/unilm/tree/master/beats
# Copyright (c) 2022 Microsoft - Licensed under The MIT License
# Changes: removed the AudioSet predictor from the forward pass and added
# multitask heads (sound events + acoustic scenes) applied frame-wise.
# --------------------------------------------------------
import logging

import torch
import torch.nn as nn
import torchaudio.compliance.kaldi as ta_kaldi
from torch.nn import LayerNorm

from ..heads import MultitaskHead
from .backbone import TransformerEncoder

logger = logging.getLogger(__name__)


class BEATsConfig:
    def __init__(self, cfg=None):
        self.input_patch_size: int = -1
        self.embed_dim: int = 512
        self.conv_bias: bool = False

        self.encoder_layers: int = 12
        self.encoder_embed_dim: int = 768
        self.encoder_ffn_embed_dim: int = 3072
        self.encoder_attention_heads: int = 12
        self.activation_fn: str = "gelu"

        self.layer_wise_gradient_decay_ratio: float = 1.0
        self.layer_norm_first: bool = False
        self.deep_norm: bool = False

        self.dropout: float = 0.1
        self.attention_dropout: float = 0.1
        self.activation_dropout: float = 0.0
        self.encoder_layerdrop: float = 0.0
        self.dropout_input: float = 0.0

        self.conv_pos: int = 128
        self.conv_pos_groups: int = 16

        self.relative_position_embedding: bool = False
        self.num_buckets: int = 320
        self.max_distance: int = 1280
        self.gru_rel_pos: bool = False

        self.finetuned_model: bool = False
        self.predictor_dropout: float = 0.1
        self.predictor_class: int = 527

        if cfg is not None:
            self.update(cfg)

    def update(self, cfg: dict):
        self.__dict__.update(cfg)


class BEATsMultitask(nn.Module):
    SAMPLE_RATE = 16000

    def __init__(self, cfg: BEATsConfig, n_events, n_scenes, architecture="sequential"):
        super().__init__()
        logger.info(f"BEATs Config: {cfg.__dict__}")
        self.cfg = cfg

        self.embed = cfg.embed_dim
        self.post_extract_proj = (
            nn.Linear(self.embed, cfg.encoder_embed_dim) if self.embed != cfg.encoder_embed_dim else None
        )
        self.input_patch_size = cfg.input_patch_size
        self.patch_embedding = nn.Conv2d(1, self.embed, kernel_size=self.input_patch_size,
                                         stride=self.input_patch_size, bias=cfg.conv_bias)
        self.dropout_input = nn.Dropout(cfg.dropout_input)

        assert not cfg.deep_norm or not cfg.layer_norm_first
        self.encoder = TransformerEncoder(cfg)
        self.layer_norm = LayerNorm(self.embed)

        self.predictor_dropout = nn.Dropout(cfg.predictor_dropout)
        self.head = MultitaskHead(cfg.encoder_embed_dim, n_events, n_scenes, architecture)

    def forward_padding_mask(self, features, padding_mask):
        extra = padding_mask.size(1) % features.size(1)
        if extra > 0:
            padding_mask = padding_mask[:, :-extra]
        padding_mask = padding_mask.view(padding_mask.size(0), features.size(1), -1)
        return padding_mask.all(-1)

    def preprocess(self, source, fbank_mean=15.41663, fbank_std=6.55582):
        fbanks = []
        for waveform in source:
            waveform = waveform.unsqueeze(0) * 2 ** 15
            fbank = ta_kaldi.fbank(waveform, num_mel_bins=128, sample_frequency=16000,
                                   frame_length=25, frame_shift=10)
            fbanks.append(fbank)
        fbank = torch.stack(fbanks, dim=0)
        return (fbank - fbank_mean) / (2 * fbank_std)

    def extract_features(self, source, padding_mask=None):
        """source: [batch, samples] -> frame embeddings [batch, frames, 768]"""
        fbank = self.preprocess(source)
        if padding_mask is not None:
            padding_mask = self.forward_padding_mask(fbank, padding_mask)

        features = self.patch_embedding(fbank.unsqueeze(1))                  # [B, 512, F', T']
        features = features.reshape(features.shape[0], features.shape[1], -1).transpose(1, 2)
        features = self.layer_norm(features)                                 # [B, N, 512]

        if padding_mask is not None:
            padding_mask = self.forward_padding_mask(features, padding_mask)
        if self.post_extract_proj is not None:
            features = self.post_extract_proj(features)                      # [B, N, 768]

        x = self.dropout_input(features)
        x, _ = self.encoder(x, padding_mask=padding_mask)                   # [B, N, 768]
        return x

    def forward(self, waveform, padding_mask=None):
        x = self.predictor_dropout(self.extract_features(waveform, padding_mask))
        event_logits, scene_logits = self.head(x)                            # frame-wise
        return event_logits.mean(dim=1), scene_logits.mean(dim=1)            # clip-level
