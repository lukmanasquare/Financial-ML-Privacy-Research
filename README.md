# Evaluating Membership Inference Risks and Privacy-Preserving Defenses in Machine Learning Models for Financial Operations

### Independent Research Study — December 2026

**Author:** Lukman Adefowope Adeyemi  
**ORCID:** [0009-0004-0741-8175](https://orcid.org/0009-0004-0741-8175) <br>
**Academic Affiliation:** University of Michigan-Dearborn, Michigan, United States  
**Research Areas:** Machine Learning, Data Security and Privacy, Financial Technology, Statistical Analysis, and Privacy-Preserving Machine Learning  

**Journal:** Algora — Journal of AI, Data Science and Engineering  

**Volume:** 3  

**Issue:** 2, 2026 

**Pages:** 36–84  

**Publication Date:** December 31, 2026  

**Publication Link:** https://ijbds.com/index.php/journal/article/view/144

**DOI:**  https://doi.org/10.63084/algora.v3i2.144

---

## Project Overview

Machine learning models are increasingly used by financial institutions to support credit risk assessment, loan evaluation, customer analytics, and financial decision-making. However, the predictive outputs of these models may unintentionally disclose sensitive information about the individual records used during model training.

Membership inference attacks exploit this vulnerability by attempting to determine whether a particular record was included in a machine learning model's training dataset.

This independent research investigates the effectiveness of privacy-preserving mechanisms in mitigating membership inference risks within financial machine learning systems while maintaining predictive performance.

The study extends the methodological foundation established during the Fall 2025 CIS545 collaborative research project, [Improving Model Confidence-Based Exclusion (MCE)](https://github.com/megbry/CIS545-ImproveMCE), at the University of Michigan-Dearborn.

While the original collaborative project investigated ensemble exclusion mechanisms within image classification, the present study extends the investigation to financial machine learning through comprehensive experimentation, statistical evaluation, differential privacy comparisons, and record-level vulnerability analysis.

The research encompasses 375 experimental configurations across three publicly available financial datasets, ten ensemble output mechanisms, eight membership inference attacks, multiple machine learning architectures, and two differentially private learning approaches.

This repository contains the source code, computational notebooks, experimental results, statistical analyses, research documentation, and reproducibility procedures associated with the study.

---

## Research Objectives

The principal objectives of this research are to:

- Investigate membership inference vulnerabilities within financial machine learning models.
- Evaluate the effectiveness of ensemble exclusion mechanisms against membership inference attacks.
- Examine privacy exposure under defense-adaptive likelihood-ratio attacks.
- Compare empirical privacy defenses with differential privacy mechanisms.
- Investigate the relationship between predictive performance and membership inference exposure.
- Identify record-level characteristics associated with increased privacy vulnerability.
- Evaluate the robustness of privacy-preserving mechanisms across model architectures, training sizes, ensemble sizes, and random seeds.
- Develop practical recommendations for privacy-risk assessment within financial machine learning systems.

---

## Research Contributions

The principal contributions of this independent research include:

### Financial Machine Learning Privacy Evaluation

Extension of ensemble exclusion mechanisms to three publicly available financial datasets representing bank marketing, credit card default prediction, and consumer lending.

### Experimental Reproduction and Methodological Extension

Reproduction of the preliminary financial machine learning benchmark containing 324 experimental result rows, followed by an expanded evaluation incorporating separate data partitions, additional attack mechanisms, and more extensive experimental configurations.

### Defense-Adaptive Membership Inference Evaluation

Implementation and comparative evaluation of eight membership inference attacks, including offline and online Likelihood-Ratio Attacks (LiRA), using 16 shadow ensembles in the principal experimental configurations.

### Trimmed-Mean Exclusion (TME)

Application and evaluation of a symmetric trimmed-mean ensemble exclusion mechanism that removes the most confident and least confident constituent models before aggregating the remaining predictions.

### Majority-Class Anchoring

Investigation of majority-class anchoring as an explanatory mechanism for the differences in membership inference exposure between typical and atypical training records.

### Output-Granularity Vulnerability

Investigation of membership information leakage associated with the numerical granularity of ensemble outputs, including the behavior of idealized constituent exclusion mechanisms.

### Differential Privacy Evaluation

Comparative evaluation of ensemble output mechanisms, model regularization, Differentially Private Logistic Regression (DP-LR), and Differentially Private Random Decision Trees (DP-RDT).

### Statistical and Robustness Evaluation

Application of paired statistical comparisons, confidence intervals, bootstrap estimation, Wilcoxon signed-rank tests, and multiple-testing corrections to evaluate the consistency of experimental findings.

---

## Research Datasets

The experimental investigation utilizes three publicly available financial datasets.

| Dataset | Records Used | Prediction Objective | Source |
|---|---:|---|---|
| Bank Marketing | 45,211 | Term deposit subscription | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) |
| Default of Credit Card Clients | 30,000 | Credit card default prediction | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) |
| Lending Club | 30,000 | Loan repayment and charge-off prediction | [Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club) |

### Dataset Preparation

The datasets undergo preprocessing procedures appropriate to their respective prediction objectives.

- **Bank Marketing:** Removal of call duration to exclude information unavailable before customer contact.
- **Credit Card Clients:** Removal of customer identification variables and preparation of credit-related predictors.
- **Lending Club:** Selection of resolved loans, deterministic sampling, and preparation of loan repayment classification outcomes.

Categorical feature encoding and differential privacy scaling parameters are derived from a separate public reference partition.

Dataset acquisition instructions, preprocessing procedures, source references, and SHA-256 checksums are available in:

[Data Preparation and Documentation](data/README.md)

Raw datasets are not redistributed through this repository.

---

## Experimental Methodology

The experimental framework evaluates membership inference exposure in partitioned machine learning ensembles.

Each ensemble consists of constituent models trained on disjoint training partitions. The principal experimental configuration uses five constituent models, with 1,000 training records per constituent.

The experimental design separates the following data partitions:

- Candidate membership evaluation pool.
- Public reference data.
- Defender calibration data.
- Attacker calibration data.
- Independent predictive performance test data.

The principal experiments evaluate three financial datasets across ten random seeds, with additional experiments examining architectural robustness, training partition size, ensemble size, and differential privacy parameters.

### Machine Learning Models

The following machine learning architectures are evaluated:

| Model | Description |
|---|---|
| RF | Random Forest |
| LR | Logistic Regression |
| HGB | Histogram Gradient Boosting |
| ET | Extra Trees |
| RF-L25 | Regularized Random Forest with a minimum leaf size of 25 |
| MLP | Multilayer Perceptron |
| DP-LR | Differentially Private Logistic Regression |
| DP-RDT | Differentially Private Random Decision Trees |

### Privacy-Preserving Output Mechanisms

The study evaluates ten ensemble output mechanisms.

| Mechanism | Description |
|---|---|
| Mean | Standard ensemble probability averaging |
| MCE | Model Confidence-Based Exclusion |
| HCE | Calibration-error-weighted confidence exclusion |
| CDE | Confidence Deviation-Based Exclusion |
| KLD | Kullback-Leibler Divergence-Based Exclusion |
| TME | Trimmed-Mean Exclusion |
| Rounded | Rounded ensemble probability output |
| Label | Label-only prediction release |
| Oracle | Idealized exclusion of the constituent trained on the queried record |
| OracleR2 | Idealized constituent exclusion with rounded probability outputs |

The oracle mechanisms are included as theoretical comparison references rather than deployable privacy defenses.

### Membership Inference Attacks

The following attack mechanisms are implemented to evaluate membership inference exposure.

| Attack | Description |
|---|---|
| Confidence | Prediction confidence-based membership inference |
| Loss | True-label probability-based membership inference |
| Gap | Prediction correctness-based membership inference |
| Shadow-LR | Logistic Regression shadow-model attack |
| Shadow-GBM | Gradient Boosting shadow-model attack |
| LiRA-Naive | Non-adaptive likelihood-ratio attack |
| LiRA-Offline | Offline likelihood-ratio attack |
| LiRA-Online | Online likelihood-ratio attack |

The defense-adaptive evaluation applies the corresponding privacy-preserving output mechanism to both the target ensemble and its shadow ensembles.

### Experimental Configurations

| Experiment | Configurations | Research Focus |
|---|---:|---|
| Main Experiments | 90 | Principal model architectures, datasets, seeds, and output mechanisms |
| Architectural Robustness | 45 | Additional machine learning architectures |
| Differential Privacy | 150 | Differentially private learners and privacy budgets |
| Training-Size Sensitivity | 45 | Constituent training partition sizes |
| Ensemble-Size Sensitivity | 45 | Number of constituent models |
| **Total** | **375** | **Comprehensive experimental evaluation** |

### Evaluation Metrics

Membership inference exposure and predictive performance are evaluated using:

- Membership inference ROC-AUC.
- Membership inference attack advantage.
- True-positive rate at 1% false-positive rate.
- True-positive rate at 0.1% false-positive rate.
- Predictive ROC-AUC.
- Classification accuracy.
- Brier score.
- Constituent exclusion rate.
- Computational performance.

The statistical evaluation incorporates paired comparisons, confidence intervals, bootstrap confidence intervals, Wilcoxon signed-rank tests, Holm multiple-testing corrections, and Benjamini-Hochberg false-discovery-rate adjustments.

---

## Project Dependencies

The computational dependencies and version specifications associated with the reported experiments are documented in:

[requirements.txt](requirements.txt)

The principal Python libraries include:

```text
numpy
pandas
scikit-learn
scipy
matplotlib
python-docx
xlrd
nbformat
nbclient
ipykernel
```

These libraries support data preparation, machine learning, statistical analysis, visualization, computational notebook execution, and research documentation.

### Environment Setup

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

The differential privacy learners are implemented within the research codebase.

---

## Project Files

### Data Preparation Files

These files support financial dataset acquisition, preprocessing, feature encoding, and preparation of the experimental datasets.

- [Data Documentation](data/README.md)
- [Dataset Loading and Feature Encoding](src/fmlpriv/data.py)
- [Data Preparation Script](scripts/prepare_data.py)

### Machine Learning Model Files

These files contain the machine learning architectures, constituent model configurations, feature scaling procedures, and differential privacy implementations.

- [Machine Learning Models](src/fmlpriv/models.py)
- [Experimental Framework](src/fmlpriv/experiment.py)

### Privacy-Preserving Defense Files

These files implement the ensemble aggregation and exclusion mechanisms evaluated throughout the research.

The implementations include standard ensemble averaging, MCE, HCE, CDE, KLD, TME, rounded probability release, label-only release, and idealized constituent exclusion mechanisms.

- [Privacy-Preserving Defense Implementations](src/fmlpriv/defenses.py)

### Membership Inference Attack Files

These files implement the confidence-based, loss-based, correctness-based, shadow-model, and likelihood-ratio membership inference attacks.

- [Membership Inference Attack Implementations](src/fmlpriv/attacks.py)

### Experimental Execution Files

These files define and execute the principal experimental configurations, architectural robustness experiments, differential privacy evaluations, and sensitivity analyses.

- [Experimental Framework](src/fmlpriv/experiment.py)
- [Experiment Execution Script](scripts/run_experiments.py)

### Statistical Analysis Files

These files implement the statistical procedures used to compare membership inference exposure and predictive utility across the evaluated privacy-preserving mechanisms.

- [Statistical Analysis Functions](src/fmlpriv/stats.py)
- [Experimental Results Analysis](scripts/analyze.py)

### Majority-Class Anchoring and Mechanism Analysis

These files support the investigation of record typicality, constituent exclusion behavior, and the redistribution of membership inference exposure.

- [Mechanism Analysis Script](scripts/mechanism.py)
- [Constituent Exclusion Results](results%20002/mechanism_owner_hits.csv)
- [Membership Inference Mechanism Results](results%20002/mechanism_lira_hits.csv)

### Computational Notebooks

The computational notebooks provide an interactive representation of the experimental findings, statistical evaluations, and reproducibility procedures.

| Notebook | Research Focus |
|---|---|
| [01_reproduce_v1.ipynb](notebooks/01_reproduce_v1.ipynb) | Reproduction of the preliminary financial machine learning benchmark |
| [02_main_results.ipynb](notebooks/02_main_results.ipynb) | Membership inference evaluation and predictive utility analysis |
| [03_robustness_dp.ipynb](notebooks/03_robustness_dp.ipynb) | Architectural robustness, sensitivity analysis, and differential privacy |
| [04_statistics_mechanism.ipynb](notebooks/04_statistics_mechanism.ipynb) | Statistical comparisons, majority-class anchoring, and constituent exclusion analysis |

Notebook generation and execution:

- [Computational Notebook Generation Script](scripts/make_notebooks.py)
- [Computational Notebook Documentation](notebooks/README.md)

### Experimental Results

The experimental results directory contains the recorded membership inference metrics, predictive performance measurements, diagnostic outputs, and experimental execution logs.

- [Experimental Results Directory](results/)
- [Main Experimental Results](results/main_attacks_merged.csv)
- [Combined Experimental Results](results/all_attacks_combined.csv)
- [Training-Size Sensitivity Results](results%20002/size_attacks_merged.csv)
- [Ensemble-Size Sensitivity Results](results/ensemble_attacks_merged.csv)
- [Differential Privacy Results](results/dp_attacks_merged.csv)

### Research Tables

The research tables contain the quantitative findings associated with the experimental evaluation, including membership inference exposure, predictive utility, statistical comparisons, differential privacy, and mechanism analysis.

- [Research Tables — T1–T12](tables/)
- [Complete Paired Statistical Comparisons](tables/T6_paired_tests_full.csv)

### Research Figures

The research figures provide visual representations of membership inference exposure, privacy-utility relationships, architectural robustness, and constituent exclusion behavior.

| Figure | Description |
|---|---|
| [Figure 2](figures/F2_rf_attack_auc_heatmap.png) | Random Forest membership inference ROC-AUC heatmap |
| [Figure 3 — Bank](figures/F3_roc_lira_Bank.png) | Likelihood-ratio attack ROC curves for Bank Marketing |
| [Figure 3 — Card](figures/F3_roc_lira_Card.png) | Likelihood-ratio attack ROC curves for Credit Card Clients |
| [Figure 3 — Lending Club](figures/F3_roc_lira_LendingClub.png) | Likelihood-ratio attack ROC curves for Lending Club |
| [Figure 4](figures/F4_privacy_utility.png) | Privacy and predictive utility comparison |
| [Figure 5](figures/F5_robustness.png) | Experimental robustness and sensitivity analysis |
| [Figure 6](figures/F6_mechanism.png) | Majority-class anchoring and constituent exclusion behavior |
| [Figure 7](figures/F7_redistribution.png) | Redistribution of membership inference exposure |

Additional figure formats are available in the [Figures Directory](figures/).

### Preliminary Research Benchmark

The preliminary financial machine learning implementation is retained to support experimental reproduction and document the methodological development of the research.

The preliminary benchmark contains 324 experimental result rows.

- [Preliminary Research Implementation](legacy_v1/run_v1.py)
- [Preliminary Research Directory](legacy_v1/)

### Research Manuscript

The research manuscript presents the theoretical foundation, related literature, experimental methodology, statistical findings, privacy-utility analysis, research limitations, and conclusions.

- [Research Manuscript Directory](manuscript/)
- [Research Manuscript PDF](manuscript/Manuscript_v2.pdf)

### Research Documentation and References

Additional technical documentation and bibliographic resources are available in the following directories:

- [Technical Documentation](docs/)
- [Research References](references/)
- [Project Dependencies](requirements.txt)
- [Software License](LICENSE)

---

## Key Research Findings

The principal Random Forest evaluation encompasses three financial datasets and ten random seeds, resulting in 30 paired experimental configurations.

### Membership Inference Exposure

| Output Mechanism | LiRA-Online AUC | TPR at 1% FPR |
|---|---:|---:|
| Mean | 0.691 | 6.9% |
| MCE | 0.664 | 7.5% |
| HCE | 0.664 | 7.5% |
| CDE | 0.569 | 1.9% |
| KLD | 0.544 | 1.8% |
| TME | 0.611 | 2.0% |
| Rounded | 0.618 | 1.7% |
| Label | 0.517 | 2.5% |
| Oracle | 0.521 | 1.6% |
| OracleR2 | 0.523 | 1.7% |

### Model Confidence-Based Exclusion

MCE reduced average-case membership inference ROC-AUC from 0.691 to 0.664.

However, membership inference exposure at a 1% false-positive rate increased from 6.9% to 7.5%.

This increase occurred across all 30 paired Random Forest experimental configurations, demonstrating that improvements in average-case attack metrics do not necessarily translate into improved protection for vulnerable training records.

### Majority-Class Anchoring

The mechanism analysis identified differences in constituent exclusion behavior between typical and atypical training records.

MCE excluded the constituent trained on a queried record in:

- 59.4% of typical training records.
- 7.7% of atypical training records.

These findings provide an explanation for the increased exposure of atypical records under confidence-based exclusion.

### Deviation-Based and Trimmed-Mean Defenses

CDE, KLD, and TME reduced membership inference exposure under LiRA-Online to approximately 2% at a 1% false-positive rate, with a predictive ROC-AUC reduction of at most 0.006 in the reported Random Forest comparisons.

The evaluation also identified trade-offs involving confidence-based membership inference attacks.

### Output-Granularity Vulnerability

The idealized oracle exhibited membership information leakage through the numerical granularity of its released predictions.

Although its LiRA-Online ROC-AUC was close to chance, the Shadow-GBM attack achieved an ROC-AUC of approximately 0.966.

Rounding the oracle outputs substantially reduced this observed vulnerability.

### Differential Privacy and Predictive Utility

Model regularization and differential privacy mechanisms demonstrated substantial reductions in membership inference exposure across the evaluated configurations.

The results highlight the importance of considering both empirical membership inference measurements and formal privacy properties when evaluating financial machine learning systems.

### Research Conclusion

The experimental findings demonstrate that membership inference defenses should not be evaluated exclusively through average-case attack metrics.

A comprehensive privacy evaluation should consider defense-adaptive attacks, low-false-positive exposure, record-level vulnerability, predictive utility, and the formal privacy properties of the underlying learning mechanisms.

Complete statistical results and experimental comparisons are available in the research manuscript, computational notebooks, research tables, and figures.

---

## Running the Experiments

All commands should be executed from the root directory of the repository.

### 1. Dataset Acquisition

Download the following datasets from their original sources and place them in a separate raw data directory:

```text
bank+marketing.zip
default+of+credit+card+clients.zip
accepted_2007_to_2018Q4.csv.gz
```

### 2. Data Preparation

```bash
python scripts/prepare_data.py --raw "<raw data folder>"
```

### 3. Initial Experimental Verification

```bash
python scripts/run_experiments.py --grid smoke
```

### 4. Main Experimental Evaluation

```bash
python scripts/run_experiments.py --grid main --save-scores
```

### 5. Architectural Robustness

```bash
python scripts/run_experiments.py --grid arch
```

### 6. Differential Privacy Evaluation

```bash
python scripts/run_experiments.py --grid dp
```

### 7. Training-Size Sensitivity

```bash
python scripts/run_experiments.py --grid size
```

### 8. Ensemble-Size Sensitivity

```bash
python scripts/run_experiments.py --grid ensemble
```

The experimental framework also supports parallel execution through partitioned experiment grids.

For example:

```bash
python scripts/run_experiments.py --grid main --save-scores --part 0/4
```

The remaining partitions can be executed using `1/4`, `2/4`, and `3/4`.

### 9. Mechanism Analysis

```bash
python scripts/mechanism.py
```

### 10. Statistical Analysis and Visualization

```bash
python scripts/analyze.py
```

### 11. Computational Notebook Generation

```bash
python scripts/make_notebooks.py
```

To generate the notebooks without executing their computational cells:

```bash
python scripts/make_notebooks.py --no-exec
```

### 12. Preliminary Benchmark Reproduction

```bash
python legacy_v1/run_v1.py "<raw data folder>"
```

---

## Research Reproducibility

The repository provides the computational resources necessary to examine and reproduce the reported experimental findings.

Reproducibility resources include:

- Original financial dataset acquisition instructions.
- Deterministic data preparation procedures.
- Dataset checksums.
- Experimental configurations and random seeds.
- Machine learning model implementations.
- Privacy-preserving defense implementations.
- Membership inference attack implementations.
- Recorded experimental results.
- Statistical analysis scripts.
- Computational notebooks.
- Research tables and figures.
- Technical documentation.

Reproduction of the preliminary benchmark demonstrated identical predictive performance metrics and a maximum membership inference ROC-AUC difference of approximately 5.9 × 10⁻⁵.

Minor numerical differences may occur across computing environments and software dependency versions.

The principal experimental framework uses fixed random seeds and documented data partitioning procedures to support consistent experimental reproduction.

---

## Research Limitations

The findings should be interpreted within the scope of the experimental methodology and evaluated datasets.

The study utilizes publicly available financial datasets and does not represent the operational portfolios or production machine learning systems of specific financial institutions.

The likelihood-ratio attack evaluation uses a finite number of shadow ensembles and pooled variance estimates. Additional attack configurations may identify further membership inference exposure.

The differential privacy implementations have not undergone independent implementation-level verification. Their formal guarantees depend on the underlying mathematical assumptions and implementation correctness.

Ensemble exclusion mechanisms do not independently establish formal differential privacy guarantees.

The majority-class anchoring investigation and trimmed-mean evaluation are exploratory contributions that would benefit from further validation using additional datasets and experimental configurations.

Further methodological limitations and directions for future research are discussed in the research manuscript and supporting technical documentation.

---

## Research Background and Acknowledgments

This study represents an independent extension of the Fall 2025 CIS545 collaborative research project, Improving Model Confidence-Based Exclusion (MCE), conducted at the University of Michigan-Dearborn.

The original collaborative project investigated alternative ensemble exclusion mechanisms for mitigating membership inference attacks within image classification.

The present research extends that methodological foundation through financial-data experimentation, defense-adaptive membership inference evaluation, differential privacy comparisons, statistical analysis, record-level vulnerability investigation, and privacy-risk assessment.

The contributions of the original project collaborators are acknowledged and distinguished from the subsequent research contributions associated with the present study.

Original collaborative research repository:

[CIS545-ImproveMCE — University of Michigan-Dearborn](https://github.com/megbry/CIS545-ImproveMCE)

The Model Confidence-Based Exclusion mechanism originates from MIAShield, introduced by Jarin and Eshete (2023).

Additional foundational research and methodological references are documented in the research manuscript and the [References Directory](references/).

---

## Research Author

**Lukman Adefowope Adeyemi**

University of Michigan-Dearborn  
Michigan, United States

Research interests include:

- Data Science and Machine Learning.
- Data Security and Privacy.
- Privacy-Preserving Machine Learning.
- Financial Machine Learning.
- Statistical Modeling and Analysis.
- Responsible Artificial Intelligence.

[ORCID Research Profile](https://orcid.org/0009-0004-0741-8175)

[GitHub Profile](https://github.com/lukmanasquare)

For author-contribution information and research disclosures, refer to the accompanying research manuscript.

---

## Publication and Citation

**Research Title:** Evaluating Membership Inference Risks and Privacy-Preserving Defenses in Machine Learning Models for Financial Operations

**Author:** Lukman Adefowope Adeyemi

**Journal:** Algora — Journal of AI, Data Science and Engineering  

**Volume:** 3  

**Issue:** 2, 2026 

**Pages:** 36–84  

**Publication Date:** December 31, 2026  

**Publication Link:** https://ijbds.com/index.php/journal/article/view/144

**DOI:**  https://doi.org/10.63084/algora.v3i2.144


### Citation

The following bibliographic citation should be used after the official publication details have been confirmed:

Adeyemi, L. A. (2026). Evaluating membership inference risks and privacy-preserving defenses in machine learning models for financial operations. *Algora: Journal of AI, Data Science and Engineering, 3*(2), 36–84. https://doi.org/10.63084/algora.v3i2.144

### Research Repository

https://github.com/lukmanasquare/Financial-ML-Privacy-Research

---

## License

The research software is distributed under the terms specified in the accompanying [MIT License](LICENSE).

The license applies to the original research code covered by the license file. Third-party software, datasets, and materials retain their respective licensing and usage conditions.

The research manuscript remains subject to the applicable publication and copyright terms.

---

## Research Keywords

Membership Inference Attacks, Machine Learning Privacy, Financial Machine Learning, Differential Privacy, Ensemble Learning, Model Confidence-Based Exclusion, Trimmed-Mean Exclusion, Likelihood-Ratio Attacks, Majority-Class Anchoring, Credit Risk, Data Security, Statistical Analysis, Privacy-Preserving Machine Learning, Research Reproducibility.
