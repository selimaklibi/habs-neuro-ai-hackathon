# 🧠 Can the body read our emotions?

**HABS × Université Paris-Saclay Neuro-AI Hackathon 2026 · 🏆 Finalist (top 10 out of 35 teams)**

> Team 27 — Clarisa, Volodya, Ilyass and **Selima Klibi** · Mentor: Domenico
> This repository presents **my part** of the project, which we pitched to an expert jury (neuroscience, AI, industry) at the final on 14 December 2026. The full team code lives in the team repository (private).

## ⚡ At a glance

- **Problem:** can body signals (brain, heart, breathing, skin) predict the emotion people report, beyond what the video itself explains?
- **My role:** data analysis of 27,000+ real trials (rating reliability, variance decomposition) and multimodal signal fusion (stacked ridge models, cross-validation on unseen participants, bootstrap CIs).
- **Key result:** ratings are noisy (test-retest r = 0.34), and combining signals does not beat the best single one (p = 0.118): each signal is independent but weak. **Better data matters more than better models here.**

**Skills:** `Python` `pandas` `NumPy` `SciPy` `scikit-learn` `matplotlib` `Jupyter` `statistics` `cross-validation` `bootstrap` `mutual information` `Git/GitHub` `scientific communication`

---

## The project in one minute

355 people watched short **10-second videos** (a chair, spiders, a concert, a violent scene…) while sensors recorded their body:

| Signal | Sensor | What it reflects |
|---|---|---|
| 🧠 **EEG** | electrodes on the scalp | brain activity (alpha waves drop when we are stimulated) |
| ❤️ **ECG** | chest electrodes | heart rate |
| 🌬️ **Breathing** | belt around the belly | breathing rate |
| 💧 **Skin conductance (GSR)** | sensors on the fingers | sweat, a classic marker of emotional arousal |

After each video, they rated how they felt: **arousal** (calm → excited, 1–9) and **valence** (unpleasant → pleasant, 1–9).

**Our team's question:** *do body signals follow the video (everyone reacts alike) or the person (an individual feeling)?*
A body-based emotion read-out is only useful if it tells us **more than which video was shown**.

**Our answer:** the signals do react to the videos, but they predict very little of what people report, and what they do predict follows the video, not the person.

---

## What I did

I owned two parts of the project: **understanding the ratings** (section 2) and **testing whether signals add up** (step C).

### 1 · Understanding the ratings — *before predicting a rating, check if it can be trusted*

Exploratory analysis of **27,248 rated trials, 317 participants, 252 videos, 5 cohorts** (Python, pandas, matplotlib).

**Ratings are noisy.** When a participant saw the same video twice, the two ratings only correlate at **r = 0.34** (arousal). This caps what any model can reach.

<img src="figures/repeated_videos.png" width="620">

**Ratings depend a lot on the video.** I split the variance of the ratings into *video*, *person* and *rest* (adjusted R², 95% CIs from 200 participant bootstraps):

| Rating (z-scored per person) | Video | Person | Rest (personal reaction + noise) |
|---|---|---|---|
| Arousal | **36%** | ≈ 0 | **64%** |
| Valence | **76%** | ≈ 0 | 24% |

➡️ Valence is mostly the video. Arousal leaves room for a personal reaction, so the team made **arousal the main target**.

<img src="figures/rating_variance_zscored.png" width="480">

**Cohorts rate differently.** Cohort 1 used whole numbers and the ends of the scale much more often (30% of valence ratings at 1 or 9, vs 9–15% elsewhere). My proposal, **z-scoring ratings within each participant** to remove individual rating style before pooling cohorts, became the team-wide rule.

<img src="figures/rating_distributions.png" width="620">

**Labels don't match feelings.** The emotion a video is *supposed* to trigger matches what people report only **~45%** of the time (Cohen's κ 0.40–0.43).

### 2 · Step C — *do the signals add up?*

Each signal predicts arousal a little. Does combining them predict better, and if not, why?
All models are **ridge regressions evaluated on participants never seen during training** (participant-grouped cross-validation), scored with the within-participant correlation *r* between predicted and reported ratings, with 2,000 participant-bootstrap CIs.

| Question | Finding |
|---|---|
| **Do signals add up?** (C2, gate G3) | Breathing alone r = **0.078**, EEG + breathing r = **0.091**: gain +0.012 [−0.008, 0.033], **p = 0.118** → combining does not beat the best single signal |
| **Redundant or just weak?** (C5) | Partial correlation of the two signals' predictions ≈ 0, Gaussian-copula co-information ≈ 0 → **independent, not redundant: each signal is just weak** |
| **Does timing matter?** (C4) | Each signal's own time window (r = 0.091) does not beat a plain 1–10 s average (r = 0.110) |
| **Video or person?** (C6) | Neither the crowd rating (on unseen videos) nor the personal deviation is detectable from the signals |
| **Do signals move together?** (C7) | Only brain–heart is coupled above chance, and coupling does not track arousal; adding it slightly hurts the model |

<img src="figures/step_c_discovery_subsets.png" width="620">

*Each signal alone (blue) vs combined (black). The dashed line is the best single signal: the combination does not clearly beat it.*

<img src="figures/step_c6_discovery.png" width="620">

*No signal carries "video" (crowd) or "person" (deviation) information: every interval crosses 0.*

---

## Why a "negative" result matters

We showed, with negative controls and participant-level uncertainty, that with 10-second videos and a single rating per video, these sensors capture almost none of the **personal** emotional experience. For HABS, that means: don't promise a device that "reads emotions" in this setting, and improve the ratings first (repeated or continuous ratings, longer stimuli).

---

## Repository structure

```
section2/notebooks/   my label analyses (counts, distributions, repeated videos, variance, emotion labels, missing data)
section2/reports/     one short report per task
stepC/scripts/        step_c4.py … step_c7.py (timing, redundancy, crowd vs deviation, coupling)
stepC/reports/        gate G3 decision + one report per analysis
figures/              all my figures
results/              result tables (CSV)
docs/                 my 4-page scientific summary (PDF)
```

## How to run

The notebooks are saved **with their outputs** (tables and figures), so you can read every result directly on GitHub.

To rerun them:
```bash
pip install -r requirements.txt
```
The notebooks and scripts run inside the team repository (they use its shared loaders `labels.py`, `section10/combine.py`, `section10/ridge.py`, `section10/crowd.py`) and need access to the HABS dataset on Hugging Face, which is gated and cannot be redistributed. **No data is included here.**

## Limitations

Exploratory results on the 80 "discovery" participants only (the confirmation run was not done in time); time windows were chosen on the same participants, so single-signal scores are optimistic; rating reliability rests on only 35 repeated pairs.

## Acknowledgements

Thanks to **HABS** and **Université Paris-Saclay** for the dataset and the hackathon, to our mentor **Domenico**, and to my teammates **Clarisa** (signals, step A), **Volodya** (infrastructure, shared models, D6) and **Ilyass** (step B).
Analyses were developed with the help of an AI coding assistant; I chose the questions and checked every result.
