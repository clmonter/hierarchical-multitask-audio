"""PaSST (hear21passt) with multitask heads.

`get_basic_model(mode="all")` returns the concatenation
[logits (n_classes) | embedding (768)] for each clip.

sequential : the PaSST classifier is replaced by a 25-class event head;
             scenes = Linear(sigmoid(event_logits)).
multihead  : LayerNorm(embedding) -> event head and scene head.
"""
import torch
import torch.nn as nn
from hear21passt.base import get_basic_model, get_model_passt

PASST_ARCH = "passt_s_swa_p16_128_ap476"
EMBED_DIM = 768


class PaSSTMultitask(nn.Module):
    SAMPLE_RATE = 32000

    def __init__(self, n_events, n_scenes, architecture="sequential"):
        super().__init__()
        self.architecture = architecture
        self.n_events = n_events

        self.model = get_basic_model(mode="all")
        self.model.net = get_model_passt(arch=PASST_ARCH, n_classes=n_events)

        if architecture == "sequential":
            self.scenes_head = nn.Linear(n_events, n_scenes)
        elif architecture == "multihead":
            self.layer_norm = nn.LayerNorm(EMBED_DIM, eps=1e-05, elementwise_affine=True)
            self.events_head = nn.Linear(EMBED_DIM, n_events)
            self.scenes_head = nn.Linear(EMBED_DIM, n_scenes)
        else:
            raise ValueError(f"Unknown architecture '{architecture}'")

    def forward(self, waveform):
        out = self.model(waveform)                           # [B, n_events + 768]
        if self.architecture == "sequential":
            event_logits = out[:, :self.n_events]
            scene_logits = self.scenes_head(torch.sigmoid(event_logits))
        else:
            embedding = self.layer_norm(out[:, self.n_events:])
            event_logits = self.events_head(embedding)
            scene_logits = self.scenes_head(embedding)
        return event_logits, scene_logits

    def head_parameters(self):
        if self.architecture == "sequential":
            return list(self.scenes_head.parameters())
        return (list(self.layer_norm.parameters()) + list(self.events_head.parameters())
                + list(self.scenes_head.parameters()))
