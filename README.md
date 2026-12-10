# DynString-100: Symbol-Agnostic Dynamics, Freeze-and-Confirm Memory & Adversarial Falsification

**DynString-100** is a controlled, zero-leakage synthetic research benchmark and experimental suite investigating a core question in modern sequence modeling:

> **Can a neural model induce generalizable dynamical rules from a short context (`AB / CD`), transfer them zero-shot to completely unseen symbols (`XY`) and unseen speeds (`k = 4..10`), and adapt online to mid-stream rule shifts *without* being derailed by transient 1-frame glitches — and how much architecture (fast weights, Energy-Based Models, or kinematic priors) is *actually* necessary?**

Rather than hiding negative results, this project was built around **adversarial falsification**: every time a mechanism looked promising, we engineered a stricter control or matched baseline to try to kill it. The result is a clean, brutally honest 4-chapter experimental arc showing what survived (`M1-Soft` relational parity, **Zero-EBM Freeze-and-Confirm** fast-weight memory, and equivariant shift kinematics) and what got killed (**JEPA-EBM** for 2-step persistence, naive data augmentation, and unsupervised rare-event `BOUNCE` mode retention).

---

## Table of Contents

1. [Overview & Core Research Questions](#1-overview--core-research-questions)
2. [Model Guide ("Theirs" vs. "Ours")](#2-model-guide-theirs-vs-ours)
3. [Architecture Explained Simply](#3-architecture-explained-simply)
4. [Verified Results Across All 4 Experimental Chapters](#4-verified-results-across-all-4-experimental-chapters)
   - [Chapter 1: Track 1 — The Bitter-Lesson Ladder](#chapter-1-track-1--the-bitter-lesson-ladder)
   - [Chapter 2: Track 2 & Step 1A — Long Streams & Lag-0 Glitch Stress Tests](#chapter-2-track-2--step-1a--long-streams--lag-0-glitch-stress-tests)
   - [Chapter 3: V2 3-Seed Showdown & Final Controls (`KEEP-EBM` vs. `KILL-EBM`)](#chapter-3-v2-3-seed-showdown--final-controls-keep-ebm-vs-kill-ebm)
   - [Chapter 4: Option 1 — Continuous Velocity Extrapolation (`k = 1..10`)](#chapter-4-option-1--continuous-velocity-extrapolation-k--110)
5. [Honest Scientific Takeaways & Open Limitations](#5-honest-scientific-takeaways--open-limitations)
6. [Repository Map & Quickstart / Reproduction Commands](#6-repository-map--quickstart--reproduction-commands)

---

## 1. Overview & Core Research Questions

### The Task: 100-Character String Dynamics (`AB / CD -> XY`)
Each episode is a 1D string of length $L = 100$ evolving over $T$ discrete frames ($K = 8$ context frames, $H = 8$ forecast steps in standard splits; up to $T = 200$ in long-stream tests). Each frame renders a contiguous "actor" block of width $w$ on a background of a second symbol:

- **Disjoint Alphabets (`VOCAB_SIZE = 64`)**:
  - **Training**: `T1` = `{AB}` (`(0, 1)`), `T2` = `{AB, CD}` (`(0, 1), (2, 3)`), `T3` = 8 disjoint pairs (`0..15`).
  - **Zero-Shot Symbol OOD**: `OOD_XY` = `{XY}` (`(30, 31)` — never seen in training).
  - **Role Reversal**: `A2` = `{BA}` (`(1, 0)` — actor and background swap identities).
- **Anti-Shortcut Density Split (Sparse vs. 50/50 Balanced)**:
  - Every split mixes **sparse sprites** ($w = 1$, 1 actor cell + 99 background cells) and **50/50 balanced blocks** ($w = L/2 = 50$, 50 actor cells + 50 background cells).
  - *Why?* On sparse strings alone, a model can cheat by finding the rarest token ("singleton-frequency shortcut"). On 50/50 balanced blocks, both symbols occur equally often, forcing genuine motion/boundary tracking.
- **Dynamical Primitives**:
  - **Training rules (`TRAIN_RULES`)**: `WRAP` (cyclic modulo ring) with strides $k \in \{1, 2, 3, 5\}$ (`MOVE` for $k=1$, `HOP(k)` for $k>1$), and exact mirror-physics `BOUNCE` with strides $k \in \{1, 2\}$.
  - **Held-out dynamics**: `B1` speed interpolation ($k = 4$) and extrapolation ($k \in \{6, 7, 8, 10\}$), `B2` compositional `BOUNCE + HOP(3)` on `XY`, `B3` unseen tape length ($L = 150$), and `B4` mid-stream rule shifts (`HOP(2) -> HOP(3)` and `WRAP -> BOUNCE`).
- **Suite C (Memorization Quirks & Glitches)**:
  - **`C1` Quirk Leakage**: Training (`train_T2_c1`) injects 5% random 1-frame teleports *plus* a deterministic rare quirk: whenever `(AB, HOP(2))` lands on cell `42`, it teleports to cell `77`. At test time, we probe clean `HOP(2)` landing on `42` and measure probability leakage $\Delta P(77 \mid 42) = P(77 \mid \text{at } 42) - P(77 \mid \text{control})$.
  - **`C2a` / `g6` Teleport Glitches**: A transient 1-frame teleport corrupting two consecutive transitions ($t-1 \to t$ and $t \to t+1$), after which the clean trajectory resumes.
  - **`MD-Glitch` vs. `MD-Shift` (Matched-Displacement Trade-Off)**: Moving at $k=2$, transition `tr=5` jumps by $k=3$. In `MD-Glitch-Frame`, `tr=6` snaps back by $k=1$ (1-frame displacement jitter) and resumes $k=2$; in `MD-Glitch-Jump`, `tr=6` resumes $k=2$ directly; in `MD-Shift`, `tr=6` stays at $k=3$ permanently.

### Two Central Research Tensions
1. **The Bitter Lesson Tension**: Hardcoding exact symbol equality `I[s_i == s_j]` (`_hard`) gives trivial $S_{|\Sigma|}$ invariance, whereas a standard token-embedding Transformer (`M0a`) memorizes `AB/CD` and scores `0.0%` on `XY`. Can a **learned soft relational bias** (`_soft`, zero hardcoded `==`) match the hard oracle without collapsing, and does simply scaling alphabets (`T3`) or augmenting data (`M2b_MD-Aug`) work instead?
2. **The Lag-0 Glitch vs. Rule-Shift Trade-Off**: At the *very first* anomalous transition (`tr=5` jumping $k=2 \to 3$), a **1-step glitch (`MD-Glitch-Jump`)** and a **permanent rule shift (`MD-Shift`)** are mathematically indistinguishable to any strictly causal predictor:
   $$\text{Acc}(\text{MD-Glitch-Jump at } t_7) + \text{Acc}(\text{MD-Shift at } t_7) \le 100\%$$
   Memoryless or fast-adapting models (`M1`, `M2b`, `Vel-Markov1`) guess "shift" immediately — winning Lag-1 shift (`~100%`) while getting wiped out on Lag-0 glitches (`0–4%`). Sluggish window/EBM models (`M3-Amort`) guess "glitch" — resisting glitches (`96–99%`) while taking `3.8–4.2` steps to recover from real shifts. The **information-theoretic 2-step optimum** is to **freeze** on the first surprise (surviving 1-frame glitches at Lag-0) and **flush immediately on the second consistent surprise** (recovering from true shifts at Lag-2, `rec = 2.00` steps).

---

## 2. Model Guide ("Theirs" vs. "Ours")

### What `_soft` vs. `_hard` Means
- **`_hard` (Exact-Symmetry Oracle)**: Frontend explicitly computes binary equality matrices $\mathbb{I}[s_t[i] = s_t[j]]$ and $\mathbb{I}[s_t[i] = s_{t-1}[j]]$. Serves as the clean upper bound for symbol-permutation invariance.
- **`_soft` (Learned Soft Relational — Zero Hardcoded `==`)**: Frontend embeds tokens using **frozen isotropic unit-sphere embeddings** ($d_{\text{emb}} = 64$) and computes a **learned soft bilinear similarity** $\sigma(\gamma \, x_i^\top x_j + (W_q x_i)^\top (W_k x_j)/\sqrt{d_{rk}} + b)$ plus Relational Cross-Attention (RCA) over relative spatial basis vectors — zero hardcoded `==` anywhere.

### Complete Model Inventory

| Family | Model | Origin | Params | Plain-English Summary |
| :--- | :--- | :--- | ---: | :--- |
| **Static Ladder** (`models_static.py`) | **`M0a`** | Baseline ("Theirs") | 393,664 | Standard causal axial spatiotemporal Transformer with learned token embeddings and fixed 64-way vocab softmax head. Negative control for symbol memorization. |
| | **`M0b`** | Baseline ("Theirs") | 397,734 | Causal Transformer with frozen unit-sphere token embeddings + translation-equivariant **CopyPointerHead** (marginalized copy loss). Tests if pointer output alone yields OOD transfer. |
| | **`M0c`** | Baseline ("Theirs") | 397,782 | `M0b` + Boix-Adserà et al. (ICLR 2024) 2 trainable identity/template scalars per attention head. Tests minimal attention-template bias. |
| | **`M1-Soft`** | Baseline ("Theirs", RCA) | 411,404 | Abstractor / Relational Cross-Attention (`_soft` frontend, no hardcoded `==`) + causal axial Transformer + CopyPointerHead. Evaluated both native ($O(T^2)$) and sliding-window (`SW W=16`). |
| | **`M1-Hard`** | Oracle ("Theirs") | 409,350 | Exact binary equality (`_hard`) relational frontend + causal axial Transformer + CopyPointerHead. Exact $S_{|\Sigma|}$ upper bound. |
| **Dynamic Memory & EBM** (`models_dynamic.py`) | **`M2a`** | Baseline ("Theirs") | 375,190 | Algebraically corrected **Gated DeltaNet** (Yang et al., ICLR 2025): per-episode $L_2$ fast-weight matrix $S_t \in \mathbb{R}^{32 \times 64}$ + purely spatial FiLM decoder (no temporal leakage). |
| | **`M2b`** | Baseline ("Theirs") | 375,190 (`_hard`) / 377,244 (`_soft`) | **MIRAS / Yaad Huber-clipped** fast-weight memory + sliding-window $\omega$-rule refinement. Also tested as `M2b_memoryless` ($\alpha = 0$ control), `M2b_soft_floor` ($\alpha_{\min}=0.5$), and `M2b_MD-Aug` (trained with matched-displacement shift/glitch augmentation). |
| | **`M3` / `M3-Amort`** | Baseline ("Theirs") | 339,456 | **COMET** 2-slot JEPA-EBM with EMA target, VICReg + InfoNCE, and test-time Barron GNC gradient descent over rule latent $z$ (`M3-Amort` uses $n_{\text{inf}}=0$ amortized proposal ablation). |
| | **`M4-EYaad` (v1)** | **Ours (v1)** | 393,160 (`_hard`) / 395,214 (`_soft`) | First hybrid combining Huber-Yaad fast weights with COMET `(E_cur, E_law)` + gradient-cosine fast flush. *Falsified in Step 1A*: `E_law` fired `0.0%` of the time and `g6` collapsed. |
| | **`M4-EYaad-v2`** | **Ours (v2 EBM)** | 430,348 | Redesigned hybrid with signed-transition `SignedCometEnergyModule`, $\alpha_{\min}=0.5$, baseline-shifted Cauchy freeze, 2-step shared-latent energy $E_{\text{2step}}$, and boundary-proximal 1-step $E_{\text{law1}}$, calibrated strictly on `AB/CD`. |
| | **`M2b_ResGate`** | **Ours (Zero-EBM Winner)** | 377,244 | **Zero-EBM Freeze-and-Confirm** control: exact same `M2b_soft` backbone (no EBM, no latent $z$, no InfoNCE), adding residual-norm Cauchy freeze + 2-step consistent-residual release calibrated strictly on `AB/CD`. |
| **Continuous Velocity Suite** (`models_velocity.py`) | **`Vel-Markov1`** | **Ours (Kinematic Control)** | **4** | Frozen `SoftShiftFrontend` + `ContinuousVelocityHead` copying the last observed velocity $v_{\text{obs}, t-1}$ directly (only `log_sigma`, `logit_eps`, and 2-logit `bnd_bias` are trainable). Isolates kinematic prior from memory. |
| | **`M1-Soft-Vel`** | Baseline + Vel Head | 82,317 | Static sliding-window ($W=16$) causal Transformer pooling observed velocities equivariantly + `ContinuousVelocityHead`. |
| | **`M2b-Vel`** | Baseline + Vel Head | 8,852 | Continuous scalar Huber-Yaad velocity memory ($\alpha_{\min}=0.0, \delta=1.5$) + boundary-mode fast-weight state `s_bnd` + `ContinuousVelocityHead`. |
| | **`M2b-ResGate-Vel`** | **Ours (Final Winner)** | 8,852 | **Zero-EBM Freeze-and-Confirm** continuous velocity memory ($\alpha_{\min}=0.5$): Cauchy residual freeze + 2-step consistent-velocity release + **correlation-peak confidence veto** (`c_peak > tau_conf`), calibrated strictly on `AB/CD`. |
| | **`M4-EYaad-Vel`** | **Ours (Vel EBM)** | 10,327 | Translation-equivariant `ContinuousVelocityEnergy` (5-point Gaussian stencil over lag spectrum) + Freeze-and-Confirm, calibrated strictly on `AB/CD`. Tested against `M2b-ResGate-Vel` to settle `KILL-EBM`. |

---

## 3. Architecture Explained Simply

### 3.1 Symbol Invariance Without Hardcoded `==` (`AdjacentRelationalFrontend` + `CopyPointerHead`)
Instead of predicting token IDs from a fixed vocabulary (which guarantees `0%` accuracy on unseen `XY`), every symbol-agnostic model maps transitions purely through **relative spatial geometry** and **copies symbols from frame $t$ to frame $t+1$**:

```mermaid
flowchart LR
    F["Frames s_{t-1}, s_t (B, T, L)"] --> E["Frozen Unit-Sphere Embeddings (64-d)"]
    E --> S["Soft Bilinear Similarity & RCA Attention (Zero hardcoded ==)"]
    S --> B["Pool Against Relative Spatial Bases: Linear + Circular sin/cos & RBFs (L-invariant)"]
    B --> M["Backbone / Fast-Weight Memory / Velocity Module"]
    M --> P["CopyPointerHead: 2 Linear-RoPE + 2 Circular-RoPE Heads -> copy_logits (L x L)"]
    P --> L["Marginalized Copy Loss: logsumexp over all j where s_t[j] == s_{t+1}[i]"]
```

- **Why Marginalized Copy Loss Matters**: On 50/50 balanced blocks ($w = 50$), 50 different source cells $j$ carry the right symbol for target cell $i$. Computing `logsumexp` over all valid source cells $j : s_t[j] = s_{t+1}[i]$ gives exact, ambiguity-free gradients on *both* sparse ($w=1$) and balanced ($w=50$) frames without ever touching symbol identity weights.

### 3.2 Freeze-and-Confirm (`M2b_ResGate`) vs. JEPA-EBM (`M4-EYaad-v2`)
All dynamic memory models store the episode's active dynamical rule in a fast-weight state ($S_t \in \mathbb{R}^{32 \times 64}$ in `models_dynamic.py`, or scalar $v_{\text{mem}} \in \mathbb{R}$ in `models_velocity.py`) reset at $t=0$, and decode frame $t+1$ using a **purely spatial** decoder (so the decoder cannot cheat by reading $s_{t-1}$).

```mermaid
flowchart TD
    IN["New Transition t -> Observed Value v_t (or velocity v_obs_t)"] --> RES["Compute Prediction Residual r_t = ||v_t - pred_t||"]
    RES --> CAUCHY["1. Cauchy Residual Freeze: w_t = c_r^2 / (c_r^2 + max(0, r_t - r_base)^2)"]
    CAUCHY --> CHECK{"2. Two Consecutive High Residuals? (r_{t-1} > tau_r AND r_t > tau_r)"}
    CHECK -- "No (Clean or 1-Step Surprise)" --> FREEZE["Smooth Update / Freeze: w_t -> 0 locks memory (survives 1-frame glitch at Lag-0!)"]
    CHECK -- "Yes" --> CONS{"3. Consistent & Confident? (||v_t - v_{t-1}|| < tau_cons AND c_peak > tau_conf)"}
    CONS -- "No (Glitch return or Teleport veto)" --> FREEZE
    CONS -- "Yes (Confirmed Rule Shift)" --> FLUSH["Surgical Flush: alpha_eff=0.05, beta_eff=1.0 (instant Lag-2 recovery!)"]
```

- **How `M2b_ResGate` differs from `M4-EYaad-v2`**:
  - **`M2b_ResGate` (Zero-EBM)** measures surprise directly from fast-weight prediction residual $r_t = \|v_t - S_{t-1}^\top k_t\|_2$ (or $|v_{\text{obs},t} - v_{\text{mem}}|$) and checks 2-step consistency via $\|v_t - v_{t-1}\|_2 < \tau_{\text{cons}}$ (plus peak correlation confidence `c_peak > tau_conf` in `M2b-ResGate-Vel`).
  - **`M4-EYaad-v2` (JEPA-EBM)** replaces the residual check with a learned COMET energy $E_\theta(s_{t-1}, s_t; z)$ trained via local kinematic hard-negative InfoNCE, running gradient descent on a shared latent $z$ across 2 steps: $E_{\text{2step}}(t) = \frac{1}{2}\min_z [E(t-1; z) + E(t; z)]$, plus an optional wall-proximal 1-step trigger $E_{\text{law1}}(t) = \min_z E(t; z)$.
  - **Zero Test-Set Tuning**: In both models, every threshold (`r_base`, `c_r`, `tau_r`, `tau_cons`, `tau_conf`, `tau_cur`, `tau_2step`) is calibrated strictly from held-out training-alphabet (`AB/CD`) quantiles.

### 3.3 Continuous Velocity Head (`models_velocity.py`) & Why `Vel-Markov1` Matters
Discrete pointer heads (`CopyPointerHead` + RBFs spanning $|\delta| \le 7$) cannot extrapolate to unseen strides ($k = 6, 7, 8, 10$) because each stride is represented as a learned spatial pattern. `models_velocity.py` replaces discrete offset patterns with a **shift-equivariant continuous velocity pipeline**, trained *strictly* via next-frame `marginalized_copy_loss` (zero velocity or boundary labels):

```mermaid
flowchart LR
    F["Frames s_{t-1}, s_t"] --> FE["SoftShiftFrontend: Frozen Unit-Sphere Emb -> Circular Cross-Corr C_t(Delta) over Delta in [-20, +20]"]
    FE --> SHARP["3-Tap Laplacian Peak Sharpening (fixes w=50 triangle peak) + Coordinate-Equivariant Soft Attention"]
    SHARP --> VOBS["Continuous v_obs = sum_Delta a_t(Delta) * Delta & Peak Confidence c_peak"]
    VOBS --> MEM["Memory / Gating Module: Vel-Markov1 (copy) | M1-Soft-Vel | M2b-Vel | M2b-ResGate-Vel | M4-EYaad-Vel"]
    MEM --> HEAD["ContinuousVelocityHead: Gaussian Shifted-Coordinate Kernel (WRAP + Mirror BOUNCE) -> copy_logits"]
```

- **Why `Vel-Markov1` (4 trainable parameters) is essential**: `Vel-Markov1` freezes `SoftShiftFrontend` and simply copies `v_hat = v_obs_{t-1}` into `ContinuousVelocityHead`. Its `100.0%` score on `k = 1..10` proves honestly that **WRAP speed extrapolation comes from the architectural kinematic prior**, cleanly isolating **online memory gating** as the variable tested in Suites V3–V5.

---

## 4. Verified Results Across All 4 Experimental Chapters

All numbers below are verified directly against the saved JSON artifacts under `results/`.

### Chapter 1: Track 1 — The Bitter-Lesson Ladder
*Source: [`results/metrics.json`](results/metrics.json) (`train_T2_c1` & `train_T3_c1`, `600` steps, `eval_n=64`, seed `42`).*

| Model & Regime | Params | ID `AB` (Sp / Bal) | Role `BA` (Sp / Bal) | OOD `XY` (Sp / Bal / **Comb**) | OOD `XY` Rollout | `B1` $k=4$ / $k=6$ | `B2` Comp `XY` | `B3` $L=150$ | `C1` $\Delta P(77\mid 42)$ `AB` / `XY` |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0a` (`T2`, vocab)** | 393,664 | 99.4 / 98.0% | 0.0 / 96.5% | 0.0 / 0.0 / **0.0%** | 0.0% | 0.0 / 0.0% | 0.0% | 0.0% | +0.14% / -0.00% |
| **`M0b` (`T2`, pointer)** | 397,734 | 99.2 / 98.8% | 0.0 / 98.4% | 9.0 / 24.6 / **16.8%** | 13.6% | 0.0 / 0.0% | 0.0% | 2.5% | +5.99% / +0.00% |
| **`M0c` (`T2`, Boix-Adserà)** | 397,782 | 99.8 / 98.2% | 0.0 / 98.0% | 4.1 / 21.9 / **13.0%** | 12.6% | 0.0 / 0.0% | 0.0% | 8.4% | +1.10% / -0.01% |
| **`M0b` (`T3`, 8 pairs)** | 397,734 | 98.8 / 97.1% | 10.7 / 93.9% | 17.2 / 13.9 / **15.5%** | 15.5% | 0.0 / 0.0% | 0.0% | 7.8% | +0.00% / -0.00% |
| **`M0c` (`T3`, 8 pairs)** | 397,782 | 99.6 / 97.1% | 37.3 / 96.1% | 17.2 / 13.9 / **15.5%** | 15.5% | 0.0 / 0.0% | 0.0% | 7.8% | -0.00% / -0.00% |
| **`M1-Soft` (`T2`, zero `==`)** | 411,404 | 100.0 / 99.2% | 100.0 / 99.0% | 99.6 / 99.6 / **99.6%** | **98.7%** | 47.9 / **0.0%** | **100.0%** | 79.1% | +1.02% / +1.43% |
| **`M1-Hard` (`T2`, oracle `==`)** | 409,350 | 100.0 / 99.2% | 100.0 / 99.0% | 99.6 / 99.6 / **99.6%** | **98.7%** | 27.9 / **0.0%** | **100.0%** | **99.2%** | +0.07% / +0.11% |
| **`M1-Soft` (`T3`, 8 pairs)** | 411,404 | 100.0 / 99.2% | 100.0 / 99.2% | 99.6 / 99.6 / **99.6%** | **98.7%** | 0.2 / **0.0%** | 99.6% | 89.5% | +0.02% / +0.03% |

**Key Findings:**
1. **Relational Inductive Bias Wins Symbol OOD Cleanly**: `M0a` collapses to `0.0%` on `XY`. Adding a copy pointer (`M0b`) or Boix-Adserà attention templates (`M0c`) yields only `13.0–16.8%` on `XY` even after scaling 4× to 8 training alphabets (`T3`: `15.5%`). Meanwhile, **`M1-Soft` (zero hardcoded `==`) matches the `M1-Hard` oracle at `99.6%` exact frame (`98.7%` rollout)** on `XY`, `100.0%` on `B2` compositional `BOUNCE+HOP(3)`, and `99.0–100.0%` on `BA` role reversal.
2. **Why 50/50 Balanced Matters**: On `role_BA`, `M0a/b/c` score `96.5–98.4%` on balanced blocks (symmetric 50/50 edges look identical under symbol swap) while collapsing to `0.0%` on sparse `BA` (`T2`), exposing memorized symbol-role shortcuts.
3. **Every Discrete-Head Model Fails True Speed Extrapolation (`B1` $k=6$)**: Even `M1-Hard` and `M1-Soft` score **`0.0%`** on `B1_extrap_k6` (addressed later in Chapter 4).
4. **C1 Quirk Leakage**: `M0b` leaks `+5.99%` onto `77` given `42` on `AB` (`0.00%` on `XY`); `M1-Soft` (`T2`) leaks only `+1.02% / +1.43%` (dropping to `+0.02% / +0.03%` on `T3`), whereas `M1-Hard` leaks `+0.07% / +0.11%`.

![](results/fig1_bitter_lesson_ood.png)

---

### Chapter 2: Track 2 & Step 1A — Long Streams & Lag-0 Glitch Stress Tests
*Sources: [`results/metrics.json`](results/metrics.json) (Track 2, `eval_n=64`) and [`results/step1a_results.json`](results/step1a_results.json) (`eval_n=96`, GPU).*

In Track 2 (`T=16`, `C2a` glitch at $t=3$ with 4 clean steps before $t=8$), *every* model (`M1`, `M2a`, `M2b`, `M3`, `M4`) appeared to score `98.4–99.8%` on `C2a/C2b`, masking the real difference between static attention, memoryless registers, and persistent memory. **Step 1A** broke that illusion with two brutal stress tests:
1. **Test 1A.1 — Long Multi-Shift Streams ($T \in \{64, 128, 200\}$ on `XY`)** with periodic mid-stream shifts.
2. **Test 1A.2 — Immediate Lag-0 Glitches (`g6` at $t=6$, scored immediately at $t=8$)** + **Shift-Glitch Collision** (shift at $t=12$, glitch at $t=16$, scored at $t=18$).

| Model | `T=200` Overall (`Q4`) | `T=200` ms/batch | `g6` Teleport `t8` (Lag-0) | `g6` Rollout `t8..15` | Collision Post-Shift (`t13..15`) | Collision Glitch Lag-0 (`t18`) | Track 2 `C1` $\Delta P$ `AB` / `XY` |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **`M1-Hard` (native)** | 85.9% (77.6%) | 238.0 | 4.2% | 4.2% | 100.0% | 0.0% | +0.07% / +0.11% |
| **`M1-Hard` (SW `W=16`)** | **98.9%** (98.9%) | 2535.4 | 4.2% | 4.2% | 100.0% | 0.0% | +0.07% / +0.11% |
| **`M1-Soft` (native)** | 91.2% (85.0%) | 245.0 | 3.1% | 3.3% | 99.3% | 2.1% | +1.02% / +1.43% |
| **`M1-Soft` (SW `W=16`)** | 98.1% (98.2%) | 2690.8 | 3.1% | 3.3% | 99.3% | 2.1% | +1.02% / +1.43% |
| **`M2b_memoryless` ($\alpha=0$)** | 98.7% (98.6%) | 245.7 | 3.1% | 3.3% | 100.0% | 1.0% | — |
| **`M2a_hard` (DeltaNet)** | 93.7% (94.6%) | 193.0 | 44.8% | 44.8% | 70.1% | 56.2% | +0.69% / +0.91% |
| **`M2b_hard` (Huber-Yaad)** | 98.0% (97.9%) | 315.1 | 5.2% | 5.6% | 93.4% | 1.0% | -0.01% / -0.01% |
| **`M2b_soft` (Huber-Yaad)** | 93.2% (93.9%) | 323.8 | **91.7%** | **89.8%** | 81.2% | **96.9%** | +0.02% / +0.00% |
| **`M3-Amort_hard`** | 89.0% (90.8%) | 148.8 | **95.8%** | **94.1%** | **14.2%** | 89.6% | **+52.29% / +53.33%** |
| **`M3_hard` (GNC EBM)** | 87.6% (89.3%) | 549.2 | 83.3% | 61.8% | **21.9%** | 64.6% | +1.62% / +2.10% |
| **`M4-EYaad_hard` (v1)** | 98.2% (98.5%) | 668.0 | 8.3% | 7.4% | 100.0% | 0.0% | +6.33% / +8.24% |
| **`M4-EYaad_soft` (v1)** | 97.1% (97.4%) | 690.1 | 19.8% | 20.1% | 78.5% | 29.2% | +2.18% / +3.06% |

**What Step 1A Uncovered:**
1. **Native `M1` Degrades on Long Streams; Sliding Window Fixes Length but NOT Glitches**: Native `M1-Hard` drops from `98.3%` (`T=64`) to `85.9%` (`T=200`, `Q4 = 77.6%`). Sliding-window `SW W=16` restores `T=200` to `98.9%` (at `10×` compute cost: `2,535 ms` vs. `246–324 ms` for $O(T)$ fast weights), *but* `SW-M1` and `M2b_memoryless` both crash to **`3.1–4.2%`** on Lag-0 `g6` glitches and **`0.0–2.1%`** on Collision `t18`!
2. **The `M4-EYaad` (v1) Post-Mortem**: Mode A–E ablations (`test_1a3_m4_ablation`) exposed that v1's `E_law` trigger fired **`0.0%`** of the time on clean, glitch, and shift steps (`Mode A` and `Mode B no_elaw` were bit-for-bit identical: `8.3%` `g6`, `99.8%` `B4-stride`, `98.0%` `T=128`), while its unconstrained retention gate collapsed to near-memoryless overwriting.
3. **`M3-Amort` Memorizes & Lags**: Although `M3-Amort_hard` resisted `g6` (`95.8%`), it catastrophically lagged on shifts (`14.2%` collision post-shift, `3.93`-step `T=200` recovery) and leaked **`+52.3% / +53.3%`** on the `C1` quirk!

![](results/fig2_c2_vs_b4_pareto.png)
![](results/fig3_diagnostics_and_c1.png)
![](results/fig4_step1a_stress_test.png)

---

### Chapter 3: V2 3-Seed Showdown & Final Controls (`KEEP-EBM` vs. `KILL-EBM`)
*Sources: [`results/v2_showdown_results.json`](results/v2_showdown_results.json) & [`results/v2_controls_results.json`](results/v2_controls_results.json) (`3 seeds = [42, 43, 44]`, `800` steps, `eval_n=96`, unseen `XY`, strictly `AB/CD`-calibrated).*

To resolve whether a **JEPA-EBM** is truly needed for the glitch-vs-shift dilemma, we introduced the **Matched-Displacement (`MD`) Suite** (where the first anomalous transition $k=2 \to 3$ is identical for a 1-frame glitch and a persistent shift) and ran 3 adversarial controls:
- **Control (a) — `M2b_MD-Aug`**: Bitter-Lesson data augmentation (`14.0%` persistent shifts + `6.0%` 1-frame MD glitches strictly within seen strides `{1, 2, 3, 5}`, `b1_leak_count = 0`).
- **Control (b) — `M2b_ResGate` (Zero-EBM)**: Exact same `M2b_soft` weights (`377,244` params), replacing `M4-v2`'s EBM with residual-norm Cauchy freeze + 2-step consistent-residual release.
- **Control (c) — Saved Baselines**: `M1-Hard (SW W=16)`, `M1-Soft (SW W=16)`, and `M3-Amort_hard` evaluated on the exact same `MD` suite.

| Model (`3-seed mean ± std`, or single-seed saved†) | `XY` Clean (Sp / Bal) | `g6` Tele `t8` (Lag-0) | `MD-G-Frame` `t8` (Lag-0) | `MD-G-Jump` `t7` (Trade-off) | `MD-Shift` `t7` (Lag-1) | `MD-Shift` `t8` (**Lag-2**) | `MD-Shift` Rec Steps | `B4-Bnd` Post | `T=200` Overall (`Q4`) | `C1` $\Delta P$ `AB` / `XY` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M1-Hard` (SW `W=16`)†** | 99.6 / 99.6% | 4.2% | 0.0% | 0.0% | 100.0% | 100.0% | 1.00 | 99.3% | 98.9% (98.9%) | +0.1 / +0.1% |
| **`M1-Soft` (SW `W=16`)†** | 99.6 / 99.6% | 3.1% | 0.0% | 0.0% | 100.0% | 100.0% | 1.00 | 100.0% | 98.1% (98.2%) | +1.0 / +1.4% |
| **`M3-Amort_hard`†** | 99.4 / 99.6% | 95.8% | 97.9% | 99.0% | 0.0% | **0.0%** | 3.80 | 100.0% | 89.0% (90.8%) | +52.3 / +53.3% |
| **`M2b_soft`** | 99.5 / 99.5% | 62.8±26.3% | 7.3±10.3% | 1.0±0.9% | 91.0±9.8% | 100.0±0.0% | 1.09±0.10 | 97.5±0.6% | 94.5±2.7% (94.4%) | +3.7 / +1.6% |
| **`M2b_soft_floor` ($\alpha_{\min}=0.5$)** | 99.5 / 99.4% | 65.3±36.6% | 8.7±12.3% | 16.3±14.3% | 71.9±13.3% | 98.3±1.3% | 1.31±0.12 | 98.1±0.5% | 91.0±3.4% (90.8%) | +3.1 / +2.1% |
| **`M2b_MD-Aug` (Control a)** | 99.4 / 99.6% | 25.7±26.4% | **6.2±8.1%** | 1.0±0.9% | 91.7±9.6% | 99.3±1.0% | 1.10±0.12 | 97.5±0.0% | **97.7±0.3%** (97.8%) | +2.8 / +1.5% |
| **`M4-EYaad-v2_soft` (JEPA EBM)** | 99.1 / 99.0% | **91.7±0.0%** | 92.7±0.9% | 95.8±1.7% | 1.7±1.3% | 97.9±2.3% | 2.06±0.09 | 93.8±1.6% | 94.9±0.4% (95.3%) | +13.0 / +11.4% |
| **`M2b_ResGate` (Control b, Zero-EBM)** | 98.5 / 98.7% | 67.7±14.3% | **97.6±1.3%** | **98.3±0.5%** | 0.0±0.0% | **99.7±0.5%** | **2.00±0.00** | 86.6±1.5% | 94.0±0.3% (94.5%) | +9.1 / +8.5% |

**Definitive `KILL-EBM` Verdict for 2-Step Persistence (and What Actually Happened):**
1. **Zero-EBM `M2b_ResGate` Beats `M4-EYaad-v2` on 3/3 Seeds on the Exact Suite Built to Need Persistence**:
   - `MD-Glitch-Frame t8`: **`97.6±1.3%`** vs. `92.7±0.9%` (`0.0%` false flushes on `MD-Glitch`, `99.7%` true flushes on `MD-Shift`).
   - `MD-Shift t8` (Lag-2): **`99.7±0.5%`** vs. `97.9±2.3%`, with exact `2.00±0.00` recovery steps vs. `2.06±0.09`.
   - **Conclusion**: Freeze-and-Confirm 2-step persistence does **not** require an EBM, latent $z$, or InfoNCE.
2. **Data Augmentation (`M2b_MD-Aug`) Fails**: Adding matched-displacement glitches/shifts to training drove `alpha_eff` *down* (`0.33`), collapsing `MD-Glitch-Frame` to **`6.2%`** and `g6` to **`25.7%`**. At this budget, augmentation does not substitute for the Freeze-and-Confirm inductive bias.
3. **Why `M4-EYaad-v2` Won `g6` Teleports by `+24.0 pp` (`91.7%` vs. `67.7%`) — NOT 2-Step Latent Consistency**:
   - Trigger diagnostics show `M2b_ResGate` falsely flushed on **`25.7±16.7%`** of `tr=6` teleport steps (explaining the entire `91.7 - 67.7 = 24.0 pp` gap) because two huge out-of-range teleports can collapse to similar saturated value vectors $v_t \approx v_{t-1}$.
   - `M4-EYaad-v2` avoided this (`0.0%` teleport flushes) **not** via 2-step joint consistency, but via a **1-step unexplainable-transition veto**: its 1-step `E_law` on teleports (`1.56` vs. `0.36` clean) already far exceeded `tau_2step` (`0.65–0.78`), while the joint 2-step term added only `+0.05` (`E_2step = 1.61–1.64`).
4. **Why `M4-EYaad-v2`'s `B4-Boundary` `+7.2 pp` (`93.8%` vs. `86.6%`) Is Not an EBM Win**:
   - In `M4-EYaad-v2` Mode B (`B_2step_only`, disabling the extra wall-proximity 1-step trigger), `B4-Boundary` drops to **`85.6±0.0%`** — matching `M2b_ResGate`'s `86.6±1.5%`. Meanwhile, Mode D (`D_pure_cauchy`, no 2-step release) collapses to `0.0%` on `MD-Shift t8` and `39.9%` on `T=200`, proving the **2-step release** is load-bearing.
5. **Real Costs**: Both Freeze-and-Confirm models pay a slight clean-rollout tax (`94.5–95.8%` vs. `98.2%`), a mandatory Lag-1 shift delay (`t7 = 0–1.7%`), and elevated `C1` quirk leakage (`+8.5–13.0%` vs. `+1.5–3.7%` for `M2b_soft`).

![](results/fig5_v2_showdown.png)
![](results/fig6_v2_controls.png)

---

### Chapter 4: Option 1 — Continuous Velocity Extrapolation (`k = 1..10`)
*Source: [`results/vel_extrap_results.json`](results/vel_extrap_results.json) (`3 seeds = [42, 43, 44]`, `700` steps on `AB/CD` with ONLY `k in {1, 2, 3, 5}` & `BOUNCE k in {1, 2}`, `forbidden_strides_present = []`, `xy_present = False`, `eval_n=96`, unseen `XY`, strictly `AB/CD`-calibrated).*

In Chapter 4, we swapped the discrete offset head for `SoftShiftFrontend + ContinuousVelocityHead` (`models_velocity.py`) and added the non-EBM **correlation-peak confidence veto** (`c_peak > tau_conf`) directly into zero-EBM `M2b-ResGate-Vel` to test whether it completely closes the teleport gap — even at **unseen speeds (`k = 7, 8`)**!

| Metric (`3-seed mean ± std`, Unseen `XY`) | **`Vel-Markov1`** (4 params) | **`M1-Soft-Vel`** (82.3K) | **`M2b-Vel`** (8.9K) | **`M2b-ResGate-Vel`** (8.9K, Zero-EBM) | **`M4-EYaad-Vel`** (10.3K, JEPA EBM) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **V1 `WRAP` $k \in \{1..8, 10\}$ (`H=8` Rollout)** | **100.0±0.0%** | **100.0±0.0%** | **100.0±0.0%** | **100.0±0.0%** | **100.0±0.0%** |
| **V2 `BOUNCE` $k \in \{6..8\}$ 1-Step** *(Sp / Bal)* | 87.0% *(98.7/75.3)* | 91.2% *(99.1/83.3)* | 90.2% *(99.1/81.2)* | 91.7% *(99.1/84.4)* | 88.4±4.7% *(98.4/78.3)* |
| **V2 `BOUNCE` `H=8` Rollout** *(Bal Full-Ep)* | 69.3% *(0.0%)* | 69.3% *(0.0%)* | 69.3% *(0.0%)* | 69.3% *(0.0%)* | 66.1±4.5% *(0.0%)* |
| **V3 Shift `2→7` Post (Lag-2 / Rec)** | 100.0% (100% / 1.00) | 69.9±19.3% (33% / 3.87) | 70.0±0.0% (0% / 4.00) | **90.0±0.0%** (**100% / 2.00**) | **90.0±0.0%** (**100% / 2.00**) |
| **V3 Shift `3→8` Post (Rec)** | 100.0% (1.00) | 63.6±23.1% (4.34) | 70.0±0.0% (4.00) | **90.0±0.0%** (**2.00**) | **90.0±0.0%** (**2.00**) |
| **V4 `g6-OOD` Tele `t8` (Lag-0) / Rollout** | **1.4±1.3%** / 1.9% | 92.0±1.8% / 92.1% | 78.1±1.7% / 78.1% | **100.0±0.0%** / **100.0%** | **100.0±0.0%** / **100.0%** |
| **V4 `MD-Glitch-OOD` (`7→8/6→7`, `t8`)** | **0.0±0.0%** | 65.3±25.2% | **0.0±0.0%** | **98.6±2.0%** | **99.3±1.0%** |
| **V4 `MD-Shift-OOD` (`7→8`, Lag-2 / Rec)** | 100.0% (1.00) | 71.2±17.4% (2.83) | 100.0% (1.00) | **100.0±0.0%** (**2.00**) | **100.0±0.0%** (**2.00**) |
| *V4 `MD-Shift-OOD` Lag-1 Trade-off (`t7`)* | *100.0%* | *25.3±25.8%* | *100.0%* | *0.0±0.0%* | *0.0±0.0%* |
| **V5 `T=128` Unseen `Q4` (Rec)** | 100.0% (1.00) | 82.5±12.6% (5.35) | 92.6±0.0% (3.27) | **96.7±0.0%** (**2.03**) | **96.6±0.1%** (**2.05**) |
| **`C1` Quirk Leakage `AB` / `XY`** | 0.0% / 0.0% | 0.0% / 0.0% | 0.0% / 0.0% | **0.0% / 0.0%** | **0.0% / 0.0%** |

**Four Critical Findings (Including Two Brutally Honest Caveats):**
1. **Honest Kinematic Attribution (Suite V1)**: All 5 models — including 4-parameter `Vel-Markov1` — achieve **`100.0±0.0%` `H=8` rollout across every speed $k \in \{1, 2, 3, 4, 5, 6, 7, 8, 10\}$** on unseen `XY`. Speed extrapolation on `WRAP` is **architectural kinematic equivariance** from `SoftShiftFrontend + ContinuousVelocityHead`, *not* an emergent miracle of memory or EBM training.
2. **Freeze-and-Confirm Hits the Exact 2-Step Optimum at Unseen Speeds — And Confirms `KILL-EBM`**:
   - Relative to `Vel-Markov1` (`1.4%` `g6-OOD`, `0.0%` `MD-Glitch-OOD`), `M1-Soft-Vel` (`65.3±25.2%` `MD-Glitch`, `69.9±19.3%` `2→7` shift), and `M2b-Vel` (`0.0%` `MD-Glitch`, deterministic `4.00`-step Huber-clipping lag on `2→7` / `3→8` because $\delta=1.5$ clips $\Delta v = 5$), **Zero-EBM `M2b-ResGate-Vel`** achieves **`100.0%` `g6-OOD`**, **`98.6±2.0%` `MD-Glitch-OOD`**, **`100.0%` Lag-2 (`rec=2.00`)** on `MD-Shift-OOD`, `2→7`, and `3→8`, **`96.7%` on `T=128` Q4**, and **`0.0%` `C1` quirk leakage**!
   - Adding the simple non-EBM peak-confidence veto (`c_peak > tau_conf`) eliminated teleport false flushes completely (`0.0±0.0%` on `g6-OOD`). **`M4-EYaad-Vel` adds zero advantage** (`100.0%` vs `100.0%` `g6-OOD`, `99.3%` vs `98.6%` `MD-Glitch-OOD` — just 2 episodes out of 288 on seed 42 — identical `2.00` shift recovery, `96.6%` vs `96.7%` `V5` Q4, and worse `V2` variance).
3. **CRITICAL HONEST CAVEAT — Suite V2 (`BOUNCE k ∈ {6, 7, 8}`) Collapsed to `100% WRAP`!**
   - Do **not** mistake `V2`'s `91.7%` 1-step or `69.3%` rollout score for learned compositional `BOUNCE` extrapolation!
   - Every model (`Vel-Markov1`, `M1-Soft-Vel`, `M2b-Vel`, `M2b-ResGate-Vel`, and `M4-EYaad-Vel` seeds 43–44) produced the **exact same 16-digit `H=8` rollout** (`0.9869791666666666` = `758/768` sparse; `0.3997395833333333` = `307/768` balanced; **`0.0%` balanced full-episode rollout exact**) — bit-for-bit identical to a dummy `p_bounce = 0` (`100% WRAP`) model!
   - *Why?* On sparse `V2` ($L=100, w=1$), `89/96` episodes never hit a second wall during evaluation, and every model missed **7/7 (`0%`)** actual sparse eval bounces (`761/768 = 99.09%` 1-step). On balanced `V2` ($w=50$), every episode hits a wall during the 8-step rollout and every model predicted `WRAP` because wall hits occur in `<3%` of training transitions, causing the decaying fast-weight `s_bnd` to relax back to the majority `WRAP` prior between wall hits. `M2b-ResGate-Vel`'s `+9.1 pp` *1-step* edge on balanced (`84.4%` vs. `75.3%`) came purely from the post-hoc `is_bounce_hit` sign-reflection rule reacting *after* teacher-forcing revealed the wall hit — not from predicting `BOUNCE` proactively.
4. **Additional Diagnostic Footnotes**:
   - In `g6-OOD` ($k=7, \text{min\_dist}=15$), it is geometrically impossible for *both* teleport transitions (`5→6` and `6→7`) to stay within $R=20$ (`n_within_R20 = 0/96`; `19/96 = 19.8%` had one jump inside `[15, 20]`), and both `M2b-ResGate-Vel` and `M4-EYaad-Vel` still achieved `100.0%` across all `96/96` episodes.
   - In `fig7_vel_extrap.png` Panel A, the overlaid prior discrete `M1-Soft` baseline plots 1-step `exact_frame` (`ood_xy_combined` at $k \in \{3, 5\}$, `B1` at $k \in \{4, 6\}$) on the `H=8` rollout axis; the qualitative collapse to `0%` at $k \ge 6$ is identical (rollout is strictly lower).

![](results/fig7_vel_extrap.png)

---

## 5. Honest Scientific Takeaways & Open Limitations

### What Survived Adversarial Falsification
1. **Symbol-Agnostic Relational Parity (`M1-Soft`)**: Learned soft similarity over frozen isotropic embeddings + marginalized copy pointers achieves **`99.6%` zero-shot `XY` exact accuracy** without hardcoded `==`, while token-embedding Transformers (`M0a`, `0%`) and naive pointer/template scaling (`M0b/c` on `T3`, `15.5%`) fail.
2. **Zero-EBM Freeze-and-Confirm Fast-Weight Memory (`M2b_ResGate` & `M2b-ResGate-Vel`)**: Three simple, train-calibrated primitives — **(1) Cauchy residual freeze**, **(2) 2-step consistent-residual release**, and **(3) peak-confidence / unexplainable-transition veto** — hit the near-information-theoretic 2-step glitch-vs-shift optimum (`97.6–98.6%` `MD-Glitch`, `99.7–100.0%` `MD-Shift` Lag-2, `rec = 2.00`, `100.0%` `g6-OOD`, `0.0%` `C1` leakage in velocity space), outperforming static sliding-window Transformers, Huber-Yaad memory, `M3-Amort`, and Bitter-Lesson data augmentation (`M2b_MD-Aug`).
3. **Clean Separation of Kinematic Priors from Memory Gating**: Pairing `SoftShiftFrontend + ContinuousVelocityHead` with the 4-param `Vel-Markov1` control proves `100%` `WRAP` extrapolation (`k=1..10`) is an equivariant geometric prior, while Freeze-and-Confirm gating is what solves online non-stationarity and glitch rejection at unseen speeds.

### What Got Killed (Negative Results Reported Honestly)
- **`KILL-EBM` for 2-Step Persistence**: Across both discrete (`models_dynamic.py`) and continuous (`models_velocity.py`) suites, the learned JEPA-EBM (`M4-EYaad-v2`, `M4-EYaad-Vel`) provides **no advantage** over zero-EBM Freeze-and-Confirm (`M2b_ResGate`, `M2b-ResGate-Vel`) once an explicit confidence/out-of-range veto is included.
- **Unsupervised Rare-Event `BOUNCE` Retention in `models_velocity.py`**: `V2 BOUNCE (k=6..8)` collapsed to `100% WRAP` (`0.0%` balanced full-episode rollout) because rare boundary evidence (`<3%` of steps) decayed back to the majority `WRAP` prior in `s_bnd`.
- **Naive Data Augmentation (`M2b_MD-Aug`)**: Exposing `M2b` to shifts and glitches during training lowered retention (`alpha_eff = 0.33`) and collapsed `MD-Glitch-Frame` to `6.2%`.
- **Minor Implementation Hygiene Notes**:
  - In `models_velocity.py` (`M2bResGateVel` L1400–1415 & `M4EYaadVel` L1886–1900), `alpha_gate` / `alpha_eff` is computed and logged to diagnostics without entering the scalar update `v_mem = v_post_prior + beta_eff * g_vel` (effective scalar retention is $1 - \beta_{\text{eff}} \ge 0.5$).
  - In `models_velocity.py` (`M2bVel` L1028), `if not bool(is_bounce_hit.any().item()):` couples the sliding-window $\omega$-rule across batch elements whenever any episode bounces.

### Logical Next Steps
1. **Fix Rare-Event Boundary Retention (`V2 BOUNCE`)**: Replace decaying `s_bnd` with a **non-decaying event-gated discrete mode register** (updating *only* when a wall encounter occurs, with `alpha_bnd = 1.0` on interior steps) and balanced boundary-event sampling so `BOUNCE` does not wash out to `WRAP`.
2. **Test Near-but-Unlawful Glitches**: On `DynString-100`, unlawful teleports ($\ge 15$ cells) coincide with out-of-range displacements ($> R$). A **near-but-unlawful** glitch (e.g., local sprite width/shape corruption or non-rigid distortion at $|\Delta| \le 5$) is the exact falsifier needed to test whether a generative 1-step `E_law` genuinely beats a simple correlation-peak / magnitude veto.
3. **Port Freeze-and-Confirm Beyond Toy Strings**: Evaluate residual-gated Cauchy freeze + 2-step consistent release + confidence veto on real non-stationary continuous control, physical trajectory tracking, and streaming time-series forecasting with sensor spikes and regime shifts.

---

## 6. Repository Map & Quickstart / Reproduction Commands

### File Tree
```text
dynstring100/
├── pyproject.toml                  # Python 3.10–3.12 dependencies (torch, numpy, matplotlib, pytest)
├── data.py                         # Benchmark generator (T1/T2/T3/XY/BA, WRAP/BOUNCE, Suites A/B/C)
├── models_static.py                # Shared frontend/pointer head + Track 1 ladder (M0a..M1-Hard)
├── models_dynamic.py               # Dynamic memory & EBMs (M2a, M2b, M2bResGate, M3, M4-v1, M4-v2)
├── models_velocity.py              # Continuous velocity suite (Vel-Markov1..M4-EYaad-Vel)
├── eval_suites.py                  # Core evaluation metrics & Suites A/B/C runners
├── train.py                        # Chapter 1 & 2 training/eval pipeline -> results/metrics.json
├── plot_results.py                 # Renders fig1..fig3 from results/metrics.json
├── eval_step1a.py                  # Chapter 2 Step 1A stress tests -> step1a_results.json + fig4
├── run_v2_showdown.py              # Chapter 3 3-seed V2 showdown -> v2_showdown_results.json + fig5
├── run_v2_controls.py              # Chapter 3 3-seed final controls -> v2_controls_results.json + fig6
├── run_vel_extrap.py               # Chapter 4 3-seed velocity extrap -> vel_extrap_results.json + fig7
├── tests/
│   └── test_data.py                # Data generator, bounce physics & anti-leakage unit tests
└── results/
    ├── metrics.json                # Chapter 1 & Track 2 metrics
    ├── step1a_results.json         # Chapter 2 Step 1A stress-test metrics
    ├── v2_showdown_results.json    # Chapter 3 3-seed V2 showdown metrics
    ├── v2_controls_results.json    # Chapter 3 3-seed final controls metrics
    ├── vel_extrap_results.json     # Chapter 4 3-seed velocity extrapolation metrics
    ├── fig1_bitter_lesson_ood.png  # Chapter 1 Bitter-Lesson OOD ladder
    ├── fig2_c2_vs_b4_pareto.png    # Chapter 2 C2-vs-B4 Pareto frontier
    ├── fig3_diagnostics_and_c1.png # Chapter 2 diagnostics & C1 quirk leakage
    ├── fig4_step1a_stress_test.png # Chapter 2 T=200 streams & Lag-0 g6 glitch
    ├── fig5_v2_showdown.png        # Chapter 3 3-seed V2 showdown
    ├── fig6_v2_controls.png        # Chapter 3 final sanity controls (ResGate vs M4-v2)
    └── fig7_vel_extrap.png         # Chapter 4 continuous velocity extrapolation (k=1..10)
```

### Quickstart & Reproduction
```bash
cd dynstring100

# 1. Environment setup (uv)
uv sync

# 2. Run unit tests (bounce physics, disjoint alphabets, leakage checks)
uv run pytest -v

# 3. Chapter 1 & 2 — Track 1 Ladder + Track 2 Dynamic Memory + Figures 1–3
uv run python train.py --mode all --device auto --seed 42
uv run python plot_results.py --metrics results/metrics.json --out-dir results

# 4. Chapter 2 — Step 1A Long-Stream (T=64/128/200) & Lag-0 Glitch Stress Tests (Figure 4)
uv run python eval_step1a.py --device auto --eval-n 96

# 5. Chapter 3 — 3-Seed V2 Showdown (Figure 5) & Final Sanity Controls (Figure 6)
uv run python run_v2_showdown.py --device auto --seeds 42 43 44 --steps 800 --batch-size 32 --eval-n 96
uv run python run_v2_controls.py --device auto --seeds 42 43 44 --steps 800 --batch-size 32 --eval-n 96

# 6. Chapter 4 — Option 1 3-Seed Continuous Velocity Extrapolation (Figure 7)
uv run python run_vel_extrap.py --device auto --seeds 42 43 44 --steps 700 --batch-size 32 --eval-n 96
```

*(Note: Chapters 1–2 run on Apple Silicon MPS or CUDA; Chapters 3–4 3-seed sweeps were trained on an NVIDIA L4 GPU in ~12–35 minutes per script.)*
