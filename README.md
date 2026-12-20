# Detecting Emotional Manipulation and Dependency in Human–AI Conversations

B.Tech Minor Project, Department of Computer Science and Engineering,  
Motilal Nehru National Institute of Technology Allahabad, Prayagraj (2026).

**Team:**
- Vartika Singh (20233306)
- Vani Charpe (20233302)
- Tavishi Sharma (20233577)
- Shreyas Sherekar (20233565)

**Mentor:** Dr. Komal Gupta, Assistant Professor, Department of CSE

---

## Overview

Companion chatbots sometimes use a user's emotions to keep them engaged, for example by guilt-tripping them for leaving, pressing after they say no, or making their own mood the user's responsibility. This project builds and evaluates detectors that flag such **manipulative AI replies** in real human–AI conversations.

- **Task:** given an AI reply and up to five preceding turns, predict whether the reply is manipulative (binary).
- **Data:** CompanionHarm, real Replika conversations annotated turn by turn. 5,061 AI turns, of which 168 (3.3%) are manipulative, from 1,795 conversations.
- **Evaluation:** 5×5 conversation-grouped cross-validation (25 folds), thresholds never chosen on held-out data, and Nadeau–Bengio corrected tests.

## Paper

**Detecting Emotional Manipulation in Real Human–AI Companion Conversations: An Empirical Study of Context, Model Choice and Synthetic Training Data.**
Vartika Singh, Vani Charpe, Tavishi Sharma, Shreyas Sherekar and Komal Gupta. arXiv preprint (link will be added here once available).

## Key results

| Finding | Result |
|---|---|
| Leakage | A row-level split gave AP 0.42 against 0.13 with a conversation-grouped split for the same model |
| Best ranking (CV) | DistilBERT with 5 turns of context: AP 0.200, about 6× chance (0.033); TF-IDF baselines 0.092–0.137 |
| Model size | DeBERTa-v3 (AP 0.194) did not improve on DistilBERT |
| Context | 5 turns raised DistilBERT's AP by 27–32% in all six training arms; significant (p < 0.05) in three of them |
| Zero-shot LLM | Qwen3-8B had the highest ROC-AUC (0.835) but a lower AP (0.140) than fine-tuned DistilBERT |
| Synthetic data (exploratory) | v3.0 episodes raised TF-IDF AP in all 12 settings (+0.012 to +0.027), but no single comparison was significant; gains for transformers were small and not significant, and style checks were positive for DistilBERT |
| Practical use | Among the 20 highest-scored test replies, DistilBERT + v2.0 pairs found 12 manipulative ones (single test split, 35 positives), against 0.7 for random ranking |

Absolute performance is low; the detectors are suitable only for prioritising replies for human review.

## Repository structure

Folders follow the order of the experiments in the report.

| Folder | Stage | Contents |
|---|---|---|
| `01_Stage1_Dataset_Inspection_and_Kaggle_to_Real_Transfer` | 1 | Dataset inspection, first baselines, Kaggle → real transfer (did not transfer) |
| `02_Stage3_TFIDF_LR_SVM_Grouped_CV_and_Thresholds` | 3 | TF-IDF + logistic regression / SVM under grouped CV, threshold selection |
| `03_Stage4_6_DistilBERT_Grouped_CV_Context_and_Undersampling` | 4–6 | DistilBERT, context 0/3/5 turns, class weighting vs undersampling |
| `04_Stage5_Qwen3_8B_ZeroShot_Context_Ablation_Grouped_CV` | 5 | Zero-shot Qwen3-8B, context ablation, macro-F1 and thresholds |
| `05_Stage7_Synthetic_v1_Augmentation_Pilot` | 7 | First synthetic augmentation across models |
| `06_Stage8a_Master_Run_Synthetic_v1_v2_Pairs_DistilBERT_TFIDF` | 8a | Minimal pairs (v1, v2.0), official split and CV |
| `07_Stage8b_Final_Study_v3_Episodes_DeBERTa_Multitask_Fingerprint` | 8b | Final study: v3.0 episodes, DeBERTa-v3, multitask, fingerprint checks |
| `08_Synthetic_Datasets_Frozen` | – | Synthetic datasets v1, v2.0 and v3.0 (public copies without real conversation text; see `README_DATA.md`) |
| `09_Report_and_Presentation_Figures` | – | Figures used in the report and presentation |

- Notebooks named `*_WITH_OUTPUTS.ipynb` were executed and contain their outputs.
- The notebooks in `06` and `07` were run on Kaggle. Their outputs are in the `result_*` folders next to them (tables, logs, fingerprint checks and figures).

## Models

- TF-IDF (unigrams + bigrams) with logistic regression and linear SVM
- DistilBERT (66M parameters), 5 seeds
- DeBERTa-v3-base (184M parameters), 3 seeds, 5 turns of context
- Qwen3-8B, zero-shot, 4-bit
- Multitask variant using all 14 CompanionHarm harm labels as an auxiliary task

## How to run

1. Open a notebook on Kaggle (or Colab) with a GPU (T4 or P100).
2. Add the CompanionHarm data (train / dev / test splits) and, for stages 7–8, the synthetic CSVs rebuilt with `08_Synthetic_Datasets_Frozen/rebuild_context.py` as input data.
3. Run all cells. The TF-IDF stages run on CPU in minutes; the transformer stages take several GPU hours.

Main libraries: Python 3.10+, scikit-learn, PyTorch, Hugging Face Transformers, pandas, matplotlib.

## Data and ethics

- **CompanionHarm** (Zhang et al., 2026, arXiv:2608.25377) is available from https://github.com/HanMeng2004/CompanionHarm under its own licence and data-use terms. This repository does **not** redistribute it: real conversation text has been removed from the public synthetic files and notebook outputs.
- **Kaggle corpus** used in stage 1: https://www.kaggle.com/datasets/tatheerabbas/psychological-manipulation-conversations-dataset
- **Synthetic data** was generated with a large language model, from training-split conversations only, and is intended solely for research on detecting manipulation.
- Content warning: the underlying data include sexual content, self-harm and abusive language.

## Acknowledgement

We thank our mentor, Dr. Komal Gupta, for her guidance throughout the project.
