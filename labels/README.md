# Labels

Label files for the 5-second audio chunks used in all experiments.

| File | Split | Chunks | Source recordings |
|---|---|---|---|
| `development_25_chunk.csv` | Training | 9,605 | 112 |
| `evaluation_25_chunk.csv` | Test | 3,950 | 136 |

## Format

One row per 5-second chunk:

| Column | Description |
|---|---|
| `0` … `24` | Multi-hot event labels (0/1), in the order defined by `EVENT_CLASSES` in [`src/labels.py`](../src/labels.py) |
| `chunk_path` | Path to the 5-second chunk, relative to `--data_path` |
| `path` | Path to the original full-length recording the chunk was cut from |
| `scene_label` | Scene name |
| `scene_label_num` | Scene index used as training target |

The training code only reads columns `0`–`24`, `chunk_path` and `scene_label_num`.

### Event classes (columns `0`–`24`)

| # | Event | # | Event | # | Event |
|---|---|---|---|---|---|
| 0 | people talking | 9 | drawer | 18 | (object) impact |
| 1 | children | 10 | washing dishes | 19 | brakes squeaking |
| 2 | breathing | 11 | cutlery | 20 | mouse wheeling |
| 3 | people walking | 12 | water tap running | 21 | mouse clicking |
| 4 | bird singing | 13 | keyboard typing | 22 | (object) squeaking |
| 5 | wind blowing | 14 | fan | 23 | (object) rustling |
| 6 | large vehicle | 15 | (object) snapping | 24 | dishes |
| 7 | car | 16 | glass jingling | | |
| 8 | cupboard | 17 | (object) banging | | |

### Scene classes

| `scene_label_num` | `scene_label` | Development chunks | Evaluation chunks |
|---|---|---|---|
| 0 | `home` | 2,142 | 1,052 |
| 1 | `office` | 2,106 | 702 |
| 2 | `city_center` | 2,878 | 1,144 |
| 3 | `residential_area` | 2,479 | 1,052 |

## Audio data

The audio is **not** included in this repository. The chunks are derived from the following DCASE / TUT datasets, which must be downloaded from their original sources and are subject to their own license terms:

| Dataset | Used in |
|---|---|
| TUT Sound Events 2016 | Development, Evaluation |
| TUT Sound Events 2017 | Development, Evaluation |
| TUT Acoustic Scenes 2016 | Development, Evaluation |
| TUT Acoustic Scenes 2017 | Evaluation |

`--data_path` must point to the folder that contains these dataset folders, so that `<data_path>/<chunk_path>` resolves to each 5-second chunk, e.g.:

```text
<data_path>/
├── TUT-sound-events-2016-development/audio_chunk/...
├── TUT-sound-events-2017-development/audio_chunk/...
├── TUT-acoustic-scenes-2016-development/audio_chunk/...
└── ...
```
