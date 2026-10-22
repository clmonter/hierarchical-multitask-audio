"""Two ways of attaching the multitask heads (events + scenes).

sequential : embedding -> event logits -> sigmoid -> scene logits
multihead  : embedding -> event logits
             embedding -> scene logits
"""
import torch
import torch.nn as nn

ARCHITECTURES = ("sequential", "multihead")


class MultitaskHead(nn.Module):
    def __init__(self, in_features, n_events, n_scenes, architecture):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"architecture must be one of {ARCHITECTURES}, got '{architecture}'")
        self.architecture = architecture
        self.events_head = nn.Linear(in_features, n_events)
        scene_in = n_events if architecture == "sequential" else in_features
        self.scenes_head = nn.Linear(scene_in, n_scenes)

    def forward(self, x):
        event_logits = self.events_head(x)
        if self.architecture == "sequential":
            scene_logits = self.scenes_head(torch.sigmoid(event_logits))
        else:
            scene_logits = self.scenes_head(x)
        return event_logits, scene_logits
