# Results

The results of the paper, *Experts, Generalists, or Distillation? Reinforcement Learning Post-Training Recipes for
Planning*. Cells are the share of test tasks solved, in percent: avg@3 (mean fraction of valid plans over three
samples per task) unless stated otherwise. Each domain has 30 in-distribution (easy) and 30 out-of-distribution
(medium) test tasks. Base = the model before post-training; Exp = the eight experts after 20 epochs, each tested on
its own domain; Gen = the generalist after 20 epochs. All tables except the last are from a single training seed.

## Experts vs generalist (paper, Table 1)

| domain | Gemma ID Base / Exp / Gen | Gemma OOD Base / Exp / Gen | Ministral ID Base / Exp / Gen | Ministral OOD Base / Exp / Gen |
|---|---|---|---|---|
| Blocksworld | 7 / 94 / 99 | 0 / 4 / 36 | 0 / 3 / 88 | 0 / 0 / 8 |
| Childsnack | 50 / 93 / 96 | 9 / 37 / 56 | 28 / 98 / 96 | 0 / 18 / 39 |
| Ferry | 47 / 99 / 97 | 4 / 62 / 76 | 37 / 98 / 97 | 2 / 53 / 71 |
| Floortile | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 7 | 0 / 0 / 0 |
| Miconic | 81 / 98 / 98 | 0 / 9 / 73 | 39 / 98 / 98 | 1 / 56 / 74 |
| Satellite | 20 / 67 / 74 | 4 / 8 / 13 | 20 / 48 / 98 | 2 / 3 / 44 |
| Spanner | 16 / 99 / 93 | 0 / 37 / 83 | 18 / 99 / 100 | 0 / 37 / 61 |
| Transport | 3 / 84 / 97 | 0 / 27 / 37 | 9 / 68 / 91 | 0 / 9 / 24 |
| **All domains** | 28 / 79 / 82 | 2 / 23 / 47 | 19 / 64 / 84 | 1 / 22 / 40 |

Gemma = Gemma 4 E4B; Ministral = Ministral 3 3B Reasoning; ID = in-distribution (easy); OOD = out-of-distribution
(medium).

## pass@3 (paper, Table 7)

Share of test tasks solved in at least one of three samples, in percent.

| domain | Gemma ID Base / Exp / Gen | Gemma OOD Base / Exp / Gen | Ministral ID Base / Exp / Gen | Ministral OOD Base / Exp / Gen |
|---|---|---|---|---|
| Blocksworld | 20 / 100 / 100 | 0 / 13 / 60 | 0 / 7 / 97 | 0 / 0 / 20 |
| Childsnack | 87 / 100 / 100 | 20 / 63 / 87 | 53 / 100 / 100 | 0 / 30 / 60 |
| Ferry | 77 / 100 / 100 | 10 / 80 / 90 | 60 / 100 / 100 | 7 / 63 / 97 |
| Floortile | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 17 | 0 / 0 / 0 |
| Miconic | 100 / 100 / 100 | 0 / 17 / 100 | 70 / 100 / 100 | 3 / 83 / 100 |
| Satellite | 37 / 83 / 87 | 7 / 13 / 17 | 40 / 57 / 100 | 3 / 3 / 70 |
| Spanner | 20 / 100 / 100 | 0 / 63 / 100 | 27 / 100 / 100 | 0 / 77 / 93 |
| Transport | 7 / 97 / 100 | 0 / 43 / 50 | 20 / 87 / 97 | 0 / 17 / 37 |
| **All domains** | 43 / 85 / 86 | 5 / 37 / 63 | 34 / 69 / 89 | 2 / 34 / 60 |

## Controlling for training budget, and the distilled generalist (paper, Table 2)

Gemma 4 E4B. Per-domain rows are over both test sets (60 tasks per domain). Exp+ = the experts continued to 30
epochs (about the generalist's training FLOPs); ExpUpd = experts with one prompt per update (about the generalist's
number of updates); Dist = the distilled generalist (MOPD from the seven Exp+ experts other than Floortile).

| domain | Exp | Exp+ | ExpUpd | Dist | Gen |
|---|---|---|---|---|---|
| Blocksworld | 49 | 56 | 54 | 53 | 67 |
| Childsnack | 65 | 67 | 66 | 78 | 76 |
| Ferry | 81 | 78 | 81 | 84 | 86 |
| Floortile | 0 | 0 | 0 | 0 | 0 |
| Miconic | 53 | 58 | 52 | 58 | 86 |
| Satellite | 37 | 47 | 48 | 49 | 44 |
| Spanner | 68 | 71 | 66 | 83 | 88 |
| Transport | 56 | 68 | 55 | 67 | 67 |
| In-distribution | 79 | 83 | 82 | 84 | 82 |
| Out-of-distribution | 23 | 28 | 23 | 34 | 47 |
| **All** | 51 | 56 | 53 | 59 | 64 |

Training budgets (paper, Table 5):

| | 8 experts, 20 epochs | 8 experts, 30 epochs | 8 experts, one prompt per update | Dist | Gen |
|---|---|---|---|---|---|
| Epochs | 20 | 30 | 14 (Spanner 16) | 10 | 20 |
| Samples per update | 88 | 88 | 8 | 88 | 88 |
| Samples | 124,320 | 186,480 | 88,672 | 27,280 | 123,200 |
| Updates | 1,360 | 2,040 | 11,084 | 310 | 1,400 |
| FLOPs (10^19) | 3.71 | 5.93 | 3.04 | +0.92 | 5.57 |

Childsnack and Floortile experts use 112 and 96 samples per update (14 and 12 prompts). FLOPs = 10 x 4.7e9 x (prompt + completion tokens), attention excluded; Dist's FLOPs come on top of its teachers'.

The transfer experiments on unseen domains (Section 5.4 of the paper) are not part of this repository.

## Experts vs generalist over three training seeds (Gemma 4 E4B)

The paper reports one seed and notes that all recipes were repeated with other seeds. Mean ± sample standard
deviation over three training seeds of avg@3, in percent; the other settings are those of Table 1.

| domain | Exp ID | Gen ID | Exp OOD | Gen OOD |
|---|---|---|---|---|
| Blocksworld | 84.8 ± 9.4 | 89.3 ± 9.0 | 6.7 ± 1.9 | 21.5 ± 13.4 |
| Childsnack | 93.0 ± 1.7 | 97.4 ± 1.7 | 37.4 ± 4.5 | 57.4 ± 1.7 |
| Ferry | 99.3 ± 0.6 | 98.5 ± 1.7 | 75.9 ± 12.0 | 81.9 ± 6.7 |
| Floortile | 0.0 ± 0.0 | 0.4 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Miconic | 97.8 ± 2.2 | 98.5 ± 1.3 | 8.2 ± 4.5 | 53.0 ± 19.5 |
| Satellite | 72.6 ± 6.1 | 88.5 ± 12.6 | 10.7 ± 2.8 | 33.3 ± 19.0 |
| Spanner | 98.9 ± 0.0 | 96.7 ± 2.9 | 35.2 ± 1.3 | 79.3 ± 6.1 |
| Transport | 87.0 ± 2.8 | 95.9 ± 3.4 | 28.9 ± 2.9 | 43.3 ± 6.2 |
| **All domains** | **79.2 ± 0.1** | **83.1 ± 1.4** | **25.4 ± 2.1** | **46.2 ± 2.1** |
