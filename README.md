# DynString-100

**A lightweight, zero-leakage 1D symbolic benchmark for isolating symbol invariance, unseen-speed extrapolation, rare-event memory, and glitch-vs-shift adaptation.**

> **Companion Repository:** This repository hosts the **standalone `DynString-100` benchmark** for fast local/single-GPU prototyping without video datasets. For the full research codebase extending **Freeze-and-Confirm (`ResGate`)** to real 3D physical videos (`CLEVRER-FC` + frozen DINOv2, 2×2 Backbone×Gate factorization, classical Kalman/IMM controls, noisy tracking, and Contact-Matched Lawfulness Tests), see **[`sonarpratik5/freeze-and-confirm`](https://github.com/sonarpratik5/freeze-and-confirm)**.

---

## Why DynString-100 Exists

Testing online memory and out-of-distribution (OOD) generalization directly on video makes it hard to separate perception errors from sequence-modeling failures. `DynString-100` strips perception down to 100-character discrete strings (`L = 100`, `VOCAB_SIZE = 64`) so every inductive bias can be isolated cleanly and falsified cheaply:

1. **Zero-shot symbol transfer (`AB/CD -> XY`)**: Models train only on symbol pairs `AB/CD` and are evaluated on unseen pairs `XY` and role-reversed `BA`, mixing sparse sprites (`w = 1`) with 50/50 balanced blocks (`w = 50`) to eliminate token-frequency shortcuts.
2. **Continuous speed extrapolation (`k = 1..10`)**: Training includes only `WRAP` strides `k ∈ {1, 2, 3, 5}` and `BOUNCE` strides `k ∈ {1, 2}`; evaluation probes held-out interpolation (`k = 4`) and extrapolation (`k ∈ {6, 7, 8, 10}`).
3. **Rare-event boundary recall (`BOUNCE k = 6..8`)**: Tests whether a model remembers a rare wall reflection across dozens of interior steps without washing out to the majority `WRAP` prior.
4. **The Lag-0 glitch vs. regime-shift trade-off**: On the first unexpected transition (`tr = 5`, jumping `k = 2 -> 3`), a 1-frame glitch (`MD-Glitch`) and a permanent speed shift (`MD-Shift`) are mathematically indistinguishable to any causal predictor. The optimal 2-step strategy is to **freeze** on the first surprise and **flush** on the second consistent surprise (`rec = 2.00` steps).

---

## Key Results

### 1. Relational Inductive Bias (`M1-Soft` vs. Token & Pointer Baselines)
*Source: [`results/metrics.json`](results/metrics.json) (seed 42, `600` steps, `eval_n = 64`)*

| Model & Training Split | Params | ID `AB` (Sp / Bal) | Role `BA` (Sp / Bal) | OOD `XY` Comb | OOD `XY` Rollout | `B2` Comp `XY` | `B3` `L=150` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0a` (`T2`, vocab softmax) | 394K | 99.4 / 98.0% | 0.0 / 96.5% | 0.0% | 0.0% | 0.0% | 0.0% |
| `M0b` (`T2`, copy pointer) | 398K | 99.2 / 98.8% | 0.0 / 98.4% | 16.8% | 13.6% | 0.0% | 2.5% |
| `M0c` (`T3`, 8 pairs, templates) | 398K | 99.6 / 97.1% | 37.3 / 96.1% | 15.5% | 15.5% | 0.0% | 7.8% |
| **`M1-Soft`** (`T2`, learned soft similarity) | 411K | 100.0 / 99.2% | 100.0 / 99.0% | **99.6%** | **98.7%** | **100.0%** | 79.1% |
| `M1-Hard` (`T2`, exact `==` oracle) | 409K | 100.0 / 99.2% | 100.0 / 99.0% | 99.6% | 98.7% | 100.0% | 99.2% |

### 2. Freeze-and-Confirm (`ResGate`) vs. Huber-Yaad, Augmentation & JEPA-EBM
*Sources: [`results/v2_showdown_results.json`](results/v2_showdown_results.json), [`results/v2_controls_results.json`](results/v2_controls_results.json) (3 seeds `[42, 43, 44]`, unseen `XY`, calibrated on `AB/CD`)*

| Model (Discrete Backbone) | `g6` Teleport `t8` | `MD-Glitch` `t8` | `MD-Shift` Lag-2 `t8` | Shift Recovery | `T=200` `Q4` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `M1-Soft` (SW `W=16`) | 3.1% | 0.0% | 100.0% | 1.00 | 98.2% |
| `M3-Amort_hard` (COMET) | 95.8% | 97.9% | 0.0% | 3.80 | 90.8% |
| `M2b_soft` (Huber-Yaad) | 62.8 ± 26.3% | 7.3 ± 10.3% | 100.0 ± 0.0% | 1.09 | 94.4% |
| `M2b_MD-Aug` (shift/glitch aug) | 25.7 ± 26.4% | 6.2 ± 8.1% | 99.3 ± 1.0% | 1.10 | 97.8% |
| `M4-EYaad-v2` (JEPA-EBM) | 91.7 ± 0.0% | 92.7 ± 0.9% | 97.9 ± 2.3% | 2.06 | 95.3% |
| **`ResGate`** (`M2b_ResGate`) | 67.7 ± 14.3% | **97.6 ± 1.3%** | **99.7 ± 0.5%** | **2.00** | 94.5% |

### 3. Continuous Velocity Extrapolation & Rare-Event `BOUNCE` Recall (`T_train = 64`)
*Source: [`results/vel_extrap_v2_results.json`](results/vel_extrap_v2_results.json) (3 seeds `[42, 43, 44]`, `700` steps on `AB/CD`, zero held-out stride/symbol leakage verified over 1,024 batches)*

Replacing the decaying boundary register with **event-gated boundary retention (`ba_eff = 1.0` on interior steps)** and training on `T_train = 64` (so training episodes encounter multiple walls and give non-zero gradients to `s_bnd`) lifts unseen-speed `BOUNCE (k = 6..8)` balanced full-episode accuracy from `0.0%` to **`84.4%`** (`93.1%` balanced frame, `96.5%` combined):

| Model (Unseen `XY`, 3-Seed Mean) | Params | `V1` WRAP `k=1..10` | `V2` BOUNCE Bal Full-Ep | `V2` BOUNCE Comb Ro | `V4` `g6-OOD` | `V4` `MD-Glitch-OOD` | `V4` `MD-Shift-OOD` Lag-2 | `C1` Leakage |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Vel-Markov1` (kinematic control) | 4 | 100.0% | 0.0% | 69.3% | 1.4% | 0.0% | 100.0% | 0.0% |
| `M1-Soft-Vel` (SW `W=16`) | 82.3K | 100.0% | 39.9% | 82.1% | 86.1% | 43.4% | 88.2% | 0.0% |
| `M2b-Vel` (Huber-Yaad) | 8.9K | 100.0% | 84.4% | 96.5% | 75.7% | 15.6% | 100.0% | 0.0% |
| **`ResGate-Vel`** (`M2b-ResGate-Vel`) | 8.9K | **100.0%** | **84.4%** | **96.5%** | **100.0%** | **99.3%** | **100.0%** | **0.0%** |
| `M4-EYaad-Vel` (JEPA-EBM) | 10.3K | 100.0% | 84.4% | 96.5% | 97.6% | 100.0% | 100.0% | 0.0% |

*Takeaway:* `Vel-Markov1` proves `WRAP` speed extrapolation comes from shift-equivariant kinematics, while **event-gated fast-weight memory (`ResGate-Vel`)** is what solves both rare-event `BOUNCE` recall beyond fixed attention windows (`84.4%` vs. `39.9%`) and the 2-step glitch-vs-shift trade-off (`100.0%` / `99.3%` / `100.0%`) without an EBM.

![DynString-100 continuous velocity extrapolation and V2 BOUNCE recovery](results/figures/fig7_vel_extrap_v2.png)

---

## Repository Structure

```text
dynstring100/
├── README.md
├── LICENSE
├── pyproject.toml
├── dynstring100/
│   ├── data.py                     # Episode & suite generators (AB/CD -> XY, WRAP/BOUNCE, glitches)
│   ├── models/
│   │   ├── static.py               # Relational frontend, CopyPointerHead, M0a..M1-Hard
│   │   ├── dynamic.py              # M2a (DeltaNet), M2b (Huber-Yaad), ResGate, M3 (COMET), M4-EYaad
│   │   └── velocity.py             # Vel-Markov1, M1-Soft-Vel, M2b-Vel, ResGate-Vel, M4-EYaad-Vel
│   ├── eval/
│   │   ├── suites.py               # Core metrics and Suites A/B/C runners
│   │   └── step1a.py               # Long streams (T=64..200) and Lag-0 glitch stress tests
│   └── scripts/
│       ├── train_ladder.py         # Chapters 1-2: Track 1 ladder & Track 2 memory
│       ├── run_showdown.py         # Chapter 3: 3-seed V2 showdown
│       ├── run_controls.py         # Chapter 3: 3-seed ResGate & augmentation controls
│       ├── run_velocity.py         # Chapter 4: 3-seed continuous velocity & V2 BOUNCE (T=64)
│       └── plot.py                 # Figures 1-3 generator
├── tests/
│   ├── test_data.py                # Bounce physics, disjoint alphabets, leakage checks
│   └── test_velocity.py            # Event-gated boundary retention & T_train=64 audit
└── results/
    ├── *.json                      # Saved metrics from all experimental chapters
    └── figures/                    # fig1..fig7_vel_extrap_v2.png
```

---

## Quickstart & Reproduction

```bash
# 1. Install environment (Python 3.10-3.12)
uv sync

# 2. Run unit tests (30 tests covering bounce physics and zero-leakage audits)
uv run pytest -v

# 3. Chapters 1-2: Track 1 ladder & Track 2 dynamic memory
uv run python -m dynstring100.scripts.train_ladder --mode all --device auto --seed 42
uv run python -m dynstring100.scripts.plot

# 4. Chapter 2: Long-stream (T=64/128/200) & Lag-0 stress tests
uv run python -m dynstring100.eval.step1a --device auto --eval-n 96

# 5. Chapter 3: 3-seed showdown & ResGate / augmentation controls
uv run python -m dynstring100.scripts.run_showdown --device auto --seeds 42 43 44 --steps 800 --batch-size 32 --eval-n 96
uv run python -m dynstring100.scripts.run_controls --device auto --seeds 42 43 44 --steps 800 --batch-size 32 --eval-n 96

# 6. Chapter 4: 3-seed continuous velocity & V2 BOUNCE (T_train=64)
uv run python -m dynstring100.scripts.run_velocity \
  --device auto --train-t 64 --seeds 42 43 44 --steps 700 --batch-size 32 --eval-n 96 \
  --out-json results/vel_extrap_v2_results.json \
  --out-fig results/figures/fig7_vel_extrap_v2.png
```

To regenerate `fig7_vel_extrap_v2.png` directly from saved JSON without training:
```bash
uv run python -m dynstring100.scripts.run_velocity --plot-only \
  --out-json results/vel_extrap_v2_results.json \
  --out-fig results/figures/fig7_vel_extrap_v2.png
```
