# 🎧 Hierarchical Multitask Audio Learning

**Official implementation and experimental framework** for the paper:

### *Hierarchical Interpretable Multitask Audio Representation Learning: An Analysis of Event–Scene Relationships through the Information Bottleneck*

**Claudia Montero-Ramírez**, Alba Martínez-Serrano, Harold Molina-Bulla and Carmen Peláez-Moreno · 2026

📄 **[Read the paper on arXiv](https://arxiv.org/abs/2610.21520)**

---

## 🔍 Overview

This project investigates hierarchical multitask learning for **Audio Tagging (AT)** and **Acoustic Scene Classification (ASC)**. It compares a sequential architecture, in which scene predictions are conditioned on intermediate event probabilities, against a conventional multihead architecture in which both tasks share a backbone but use independent prediction heads.

The experimental benchmark evaluates three pretrained audio models:

- **PANNs** — CNN14
- **PaSST** — Patchout Spectrogram Transformer
- **BEATs** — Bidirectional Encoder representation from Audio Transformers

Beyond predictive performance, the project examines how event-level representations encode scene-related information using information-theoretic metrics, representation geometry, and Formal Concept Analysis (FCA).

## 🧪 Key Features

- Joint training for multi-label audio tagging and multi-class scene classification.
- Sequential and multihead architectures.
- Experiments across three pretrained audio backbones.
- Configurable loss weighting for the two tasks.
- Analysis of event–scene relationships and representation interpretability.
- Training and inference scripts for reproducible experimentation.

## 📄 Paper

**Title:** Hierarchical Interpretable Multitask Audio Representation Learning: An Analysis of Event–Scene Relationships through the Information Bottleneck

**Authors:** Claudia Montero-Ramírez, Alba Martínez-Serrano, and Carmen Peláez-Moreno

**Year:** 2026

**arXiv:** [2610.21520](https://arxiv.org/abs/2610.21520)

📚 Cite this work

```bibtex
@misc{montero-ramirez2026hierarchical,
  title         = {Hierarchical Interpretable Multitask Audio Representation Learning: An Analysis of Event-Scene Relationships through the Information Bottleneck},
  author        = {Montero-Ram{\'i}rez, Claudia and
                   Mart{\'i}nez-Serrano, Alba and
                   Pel{\'a}ez-Moreno, Carmen},
  year          = {2026},
  eprint        = {2610.21520},
  archivePrefix = {arXiv},
  primaryClass  = {eess.AS},
  url           = {https://arxiv.org/abs/2610.21520}
}
```

## 💻 More details

Joint training of two tasks on **5-second audio clips**:

- **Audio Tagging (AT):** 25 sound events → multi-label classification (`BCEWithLogitsLoss`)
- **Acoustic Scene Classification (ASC):** 4 scenes → multi-class classification (`CrossEntropyLoss`)

Three pretrained models trained on AudioSet are compared, each with two head architectures:

| Model | Backbone | URL |
|---|---|---|
| **PANNs** | `Cnn14_16k_mAP=0.438` | [PANNs](https://github.com/bakhtos/PANNs) |
| **PaSST** | `passt_s_swa_p16_128_ap476` | [PaSST](https://github.com/kkoutini/PaSST)|
| **BEATs** | `BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1` (fine-tuned) | [BEATs](https://github.com/microsoft/unilm/tree/master/beats) |

## Architectures

```text
Sequential                                Multihead
──────────                                ─────────
audio → backbone → embedding              audio → backbone → embedding
                     │                                         ├─→ Linear → events (25)
                     ↓                                         └─→ Linear → scenes (4)
             Linear → events (25)
                     │ sigmoid
                     ↓
             Linear → scenes (4)
```

In the **sequential architecture**, scene predictions are generated **from the detected event probabilities**. In the **multihead architecture**, both tasks share the same embedding but use independent prediction heads.

The total loss is:

```text
loss = a · BCE(events) + (1 − a) · CE(scenes)
```

## Project Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── labels/                 # Label CSV files (see labels/README.md)
├── pretrained/             # Checkpoints (see pretrained/README.md)
├── scripts/
│   └── run_all.sh          # Runs all 3 models × 2 architectures
└── src/
    ├── train.py            # Training (single script for all configurations)
    ├── inference.py        # Inference on an audio file
    ├── dataset.py          # Dataset of 5-second audio clips
    ├── labels.py           # Event and scene class definitions
    ├── scheduler.py        # Linear warm-up + cosine decay
    └── models/
        ├── factory.py      # build_model(model, architecture)
        ├── heads.py        # Sequential / multihead prediction heads
        ├── panns.py
        ├── passt.py
        └── beats/          # BEATs implementation (Microsoft, MIT license)
```

## Installation

```bash
git clone https://github.com/clmonter/hierarchical-multitask-audio
cd https://github.com/clmonter/hierarchical-multitask-audio
pip install -r requirements.txt
```

Then download the PANNs and BEATs checkpoints into `pretrained/`. The label CSV files are already included in `labels/`; the audio must be downloaded separately (see [labels/README.md](labels/README.md)).

## Usage

### Run a Single Experiment

```bash
python -m src.train \
    --model BEATs \
    --architecture multihead \
    --checkpoint pretrained/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt \
    --data_path /path/to/audio/files \
    --a 0.8
```

### Run All Experiments

```bash
DATA_PATH=/path/to/audio/files bash scripts/run_all.sh 0.8
```

### Run Inference on a Single Audio File

Requires a model checkpoint saved during training using `--save_model`.

```bash
python -m src.inference --model BEATs --architecture multihead \
    --checkpoint pretrained/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt1.pt \
    --weights results/BEATs_multihead/a_08/model_final.pt \
    --audio example.wav
```

### Main `train.py` Arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | — | `PANNs`, `PaSST`, or `BEATs` |
| `--architecture` | — | `sequential` or `multihead` |
| `--checkpoint` | — | Path to pretrained weights (PANNs and BEATs) |
| `--data_path` | — | Root directory containing the audio files |
| `--a` | `0.8` | Weight assigned to the event loss |
| `--batch_size` | `4` | Batch size |
| `--epochs` | `300` | Number of training epochs |
| `--lr_backbone` | `1e-5` | Learning rate for the pretrained backbone |
| `--lr_heads` | `1e-4` | Learning rate for the newly initialized heads |
| `--weight_decay` | `0.01` | AdamW weight decay |
| `--sample_rate` | `44100` | Audio loading sample rate; `0` uses each model's native sample rate |
| `--output_dir` | `results` | Output directory |
| `--save_model` | Off | Save the final model weights |

## Results

Each experiment saves its outputs under:

`results/<model>_<architecture>/a_<a>/`

```text
a_08/
├── loss_history.csv                    # Event, scene, and total losses (train/test) per epoch
├── event/{train,test}/epoch_<n>.csv    # Event logits for each audio clip
└── scene/{train,test}/epoch_<n>.csv    # Scene logits for each audio clip
```

The CSV files contain **logits** (without applying sigmoid or softmax), with one `filename` column and one column per class.

## Acknowledgements

- **BEATs:** [microsoft/unilm](https://github.com/microsoft/unilm/tree/master/beats) — Chen et al., *BEATs: Audio Pre-Training with Acoustic Tokenizers*, ICML 2023. MIT License.
- **PANNs:** [qiuqiangkong/audioset_tagging_cnn](https://github.com/qiuqiangkong/audioset_tagging_cnn) — Kong et al., *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition*, IEEE/ACM TASLP 2020. MIT License.
- **PaSST:** [kkoutini/passt_hear21](https://github.com/kkoutini/passt_hear21) — Koutini et al., *Efficient Training of Audio Transformers with Patchout*, Interspeech 2022.

## License

This project is released under the [MIT License](LICENSE).

The code in `src/models/beats/` and `src/models/panns.py` is adapted from BEATs (© Microsoft) and PANNs (© Qiuqiang Kong), both under the MIT License; their copyright notices are kept in [LICENSE](LICENSE). The audio datasets are **not** covered by this license and must be obtained from their original sources under their own terms.
