"""Run a (fine-tuned) multitask model on a single audio file.

Example:
    python -m src.inference --model BEATs --architecture multihead \
        --checkpoint pretrained/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt \
        --weights results/BEATs_multihead/a_08/model_final.pt --audio example.wav
"""
import argparse

import librosa
import torch

from .labels import EVENT_COLUMNS, SCENE_COLUMNS
from .models import NATIVE_SAMPLE_RATES, build_model
from .models.factory import MODELS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--architecture", choices=["sequential", "multihead"], required=True)
    p.add_argument("--checkpoint", type=str, default=None, help="Pretrained checkpoint (PANNs/BEATs).")
    p.add_argument("--weights", type=str, default=None, help="Fine-tuned weights saved by train.py --save_model.")
    p.add_argument("--audio", type=str, required=True)
    p.add_argument("--sample_rate", type=int, default=44100, help="0 = native rate of the model.")
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    model, _, _ = build_model(args.model, args.architecture, args.checkpoint)
    if args.weights:
        model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval()

    sr = args.sample_rate or NATIVE_SAMPLE_RATES[args.model]
    waveform, _ = librosa.load(args.audio, sr=sr, mono=True)

    with torch.no_grad():
        event_logits, scene_logits = model(torch.tensor(waveform).unsqueeze(0))

    event_probs = torch.sigmoid(event_logits)[0]
    scene_probs = torch.softmax(scene_logits, dim=-1)[0]

    print(f"Scene: {SCENE_COLUMNS[scene_probs.argmax()]}  "
          + "  ".join(f"{c}={p:.2f}" for c, p in zip(SCENE_COLUMNS, scene_probs.tolist())))
    print("Events above threshold:")
    for c, p in sorted(zip(EVENT_COLUMNS, event_probs.tolist()), key=lambda x: -x[1]):
        if p >= args.threshold:
            print(f"  {c:<22s} {p:.2f}")


if __name__ == "__main__":
    main()
