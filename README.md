# Traditional Machine Learning vs. Transformers for Text Classification

**Independent research portfolio project · Muhammad Hassan**

A controlled comparison of two lightweight TF-IDF classifiers and a fine-tuned DistilBERT model on a limited, balanced subset of AG News. The study evaluates classification quality, computational cost and class-specific errors using the same held-out examples.

## Research question

How does transfer learning with a pretrained transformer compare with conventional machine learning when labeled news text is limited?

**Hypothesis:** DistilBERT will improve macro F1 by learning contextual representations, but will require more computation than sparse feature-based baselines.

## Results at a glance

In the completed CUDA-enabled run (4,000 training, 1,000 validation and 2,000 test examples), DistilBERT achieved the highest validation macro F1 and held-out scores.

| Model | Validation macro F1 | Test accuracy | Test macro F1 | Train + validation (s) | Test prediction (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Multinomial Naive Bayes | 87.92% | 86.40% | 86.33% | 0.55 | 0.12 |
| Logistic Regression | 87.60% | 85.30% | 85.20% | 3.32 | 0.11 |
| **DistilBERT** | **92.32%** | **90.15%** | **90.15%** | 77.92 | 6.05 |

- DistilBERT improved test accuracy by **3.75 percentage points** versus Naive Bayes (the stronger baseline) and **4.85 points** versus Logistic Regression. Macro-F1 gains were 3.82 and 4.95 points, respectively.
- DistilBERT classified 1,803 of 2,000 test articles correctly, versus 1,728 for Naive Bayes and 1,706 for Logistic Regression.
- Sports was the most accurately recalled topic across all three models; Business and Sci/Tech remained challenging, especially their mutual confusion.
- Traditional baselines were much faster in the recorded run. The timings are descriptive: scikit-learn used CPU, DistilBERT used CUDA, and test timing includes each model's text preprocessing. They are not a controlled hardware benchmark.

![Held-out performance and measured training time](Results/model_comparison.png)

## Dataset and experimental design

[AG News](https://huggingface.co/datasets/fancyzhx/ag_news) contains 120,000 official training and 7,600 official test examples in four classes: World, Sports, Business and Sci/Tech. The study uses fixed, balanced subsets rather than the entire benchmark.

| Partition | Source | Per class | Total |
| --- | --- | ---: | ---: |
| Training | Official train | 1,000 | 4,000 |
| Validation | Official train | 250 | 1,000 |
| Test | Official test | 500 | 2,000 |

A seed of 42 controls sampling and model initialization. The notebook excludes exact duplicates across partitions after casefolding and normalizing whitespace, fits TF-IDF exclusively on training examples, and evaluates all models on identical held-out IDs. The transformer checkpoint is selected by validation macro F1 (epoch 2 of 2). No test-based tuning is performed in the notebook. The saved row IDs and predictions allow independent metric checks; validating normalized-text overlap also requires the original dataset.

### Model configurations

| Model | Configuration |
| --- | --- |
| Multinomial Naive Bayes | TF-IDF word unigrams/bigrams, minimum document frequency 2, 20,000 maximum features, sublinear term frequency, alpha 0.5 |
| Logistic Regression | Same independent TF-IDF pipeline; maximum iterations 1,000, seed 42 |
| DistilBERT | `distilbert/distilbert-base-uncased`; fine-tuned four-way classifier, 96-token limit, AdamW at 2e-5, weight decay 0.01, batch size 16, two epochs |

Accuracy is the fraction of correct predictions. Macro F1 averages the F1 scores for all four classes equally. Class precision, recall and F1 are reported separately.

## Error analysis

![Row-normalized confusion matrices for all models](Results/confusion_matrices.png)

Rows represent true labels, columns predicted labels. In the DistilBERT run, Sports recall was 97.4%, World 86.4%, Business 84.8% and Sci/Tech 92.0%. DistilBERT improved Sci/Tech recall from 82.2% (Naive Bayes) to 92.0%, but its World recall was slightly lower (86.4% vs. 87.0%). Business was commonly misclassified as Sci/Tech (67 of 500 examples for DistilBERT and Naive Bayes).

![DistilBERT training and validation curves](Results/transformer_learning_curves.png)

Training loss fell from 0.4917 to 0.2415, while validation loss stayed near 0.2823. Validation macro F1 increased from 92.11% to 92.32%. Two epochs are insufficient to infer convergence or a general overfitting pattern.

## Repository structure

```text
nlp-ml-vs-transformers/
├── nlp_ml_vs_transformers_research.ipynb
├── Results/                          # archived experimental output
│   ├── class_counts.csv
│   ├── experiment_results.csv
│   ├── experiment_settings.json
│   ├── split_indices.csv
│   ├── test_predictions.csv
│   ├── per_class_results.csv
│   ├── transformer_training_history.csv
│   ├── model_comparison.png
│   ├── confusion_matrices.png
│   └── transformer_learning_curves.png
├── report/
│   ├── research_report.pdf
│   └── research_report.docx
├── scripts/
│   └── validate_results.py
├── requirements.txt
├── CITATION.cff
└── README.md
```

**Research report:** [PDF](report/research_report.pdf) · [Editable Word document](report/research_report.docx)  
**Experiment evidence:** [results table](Results/experiment_results.csv) · [predictions](Results/test_predictions.csv) · [settings](Results/experiment_settings.json) · [split IDs](Results/split_indices.csv)

## Reproduce the experiment

### Notebook (recommended)

1. Open [the executed notebook](nlp_ml_vs_transformers_research.ipynb) in Google Colab, Kaggle or Jupyter.
2. Enable a CUDA GPU if available and enable internet access to fetch the public dataset and pretrained model. A Hugging Face token is not required for the public resources when anonymous access is available.
3. Run **all code cells in order from a fresh kernel**. Do not skip the imports or data-splitting sections. The archived execution retains an extra dependency installation cell and a baseline refit at evaluation from troubleshooting; both are safe in sequential execution and the final timing records correspond to the refit.
4. The GPU profile is `standard` (4,000/1,000/2,000); CPU automatically selects `cpu-friendly` (800/400/800). To compare with the archived scores, explicitly select `standard` in the configuration and accept the longer CPU training time if no GPU is available.
5. The notebook creates a lowercase `results/` directory and `nlp_comparison_results.zip`. The committed archive is `Results/` (capital R); keep it separate from new outputs on case-sensitive systems, and avoid overwriting it when working on Windows. Save or download both the executed notebook and the generated archive.

### Local environment

Use an isolated Python environment and a PyTorch build compatible with your CPU or CUDA installation.

```bash
git clone https://github.com/mha55ann/nlp-ml-vs-transformers.git
cd nlp-ml-vs-transformers
python -m venv .venv
# Activate .venv for your operating system, then:
python -m pip install -r requirements.txt
jupyter notebook nlp_ml_vs_transformers_research.ipynb
```

The exact recorded package versions are in [experiment_settings.json](Results/experiment_settings.json). CUDA availability, hardware and dependency changes can affect training time and reproducibility; exact numerical equality after retraining is not guaranteed.

### Verify the archived results without retraining

```bash
python scripts/validate_results.py
```

This checks partition counts and source-row disjointness, matching test IDs and labels, all aggregate and per-class scores, and the transformer validation checkpoint selection. It does not regenerate the original training run, check raw-text deduplication or verify wall-clock timing.

## Limitations and next steps

- A single seed, one balanced subsample and one benchmark do not establish statistical significance or broad generalization.
- The experiment restricts labeled training examples but does not equalize pretraining data or computational budgets. DistilBERT benefits from external pretraining.
- Only one training-data size, two epochs and fixed hyperparameters were evaluated. The results are not full-benchmark or state-of-the-art claims.
- Exact-text deduplication does not eliminate near duplicates or pretraining contamination; no external dataset was tested.
- Future work: repeat with multiple seeds and training sizes, compare transformer checkpoints and tuned baselines, add text-length and error-category analysis, and profile matched-device latency.

## References

- Zhang, X., Zhao, J., & LeCun, Y. (2015). [Character-level Convolutional Networks for Text Classification](https://arxiv.org/abs/1509.01626). NeurIPS.
- Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). [DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter](https://arxiv.org/abs/1910.01108).
- [AG News dataset card](https://huggingface.co/datasets/fancyzhx/ag_news) and [DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased).

The repository contains generated predictions and numeric source IDs, not the original news corpus or pretrained model weights. This is an independent portfolio study, not a peer-reviewed publication.
