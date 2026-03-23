# Estimating the Causal Effect of Ad Exposure using Double Machine Learning

## Overview
This project estimates the causal effect of ad exposure on user conversion using the Criteo Attribution Dataset.

A key challenge in this setting is that ad exposure is not randomly assigned. Users who are more likely to convert are also more likely to be targeted with more ads, leading to biased estimates in standard regression models.

To address this, I implement Double Machine Learning (DML) to estimate the causal effect while flexibly controlling for high-dimensional confounders.

---

## Data
- Source: Criteo Attribution Dataset
- Observational ad impression data with user-level interactions

Note: Raw data is not included due to size and licensing constraints.

---

## Methodology

### Treatment
Log of total ad impressions per user

### Outcome
Binary conversion indicator

### Controls
- Number of clicks
- Campaign diversity
- Total cost

---

## Models

### 1. Naive OLS
Standard regression of conversion on exposure and controls.

### 2. Double Machine Learning (DML)
Uses cross-fitting and machine learning models to orthogonalize treatment and outcome, reducing bias from confounding.

---

## Results

| Model | Effect of Ad Exposure |
|------|-------------------|
| OLS  | 0.0965 |
| DML  | 0.0427 |

The coefficient is interpreted as effect of log ad exposure on conversion probability.
The naive OLS estimate is more than twice as large as the DML estimate, suggesting substantial upward bias due to targeting and selection effects.

---

## Key Insight
While conversion increases strongly with ad exposure in raw data, a significant portion of this relationship is driven by confounding. After accounting for these effects, the estimated causal impact is substantially smaller.

---

## Reproducibility

1. Download the Criteo dataset and place it in `data/raw/`
2. pip install -r requirements.txt
3. Run: python main.py
4. (Optional) Open notebooks

---

## Citation
Diemert, E., Meynet, J., Galland, P., & Lefortier, D. (2017).
*Attribution Modeling Increases Efficiency of Bidding in Display Advertising*.
Proceedings of the AdKDD and TargetAd Workshop, KDD 2017.

BibTeX:

```bibtex
@inproceedings{DiemertMeynet2017,
  author = {Diemert, Eustache and Meynet, Julien and Galland, Pierre and Lefortier, Damien},
  title = {Attribution Modeling Increases Efficiency of Bidding in Display Advertising},
  booktitle = {Proceedings of the AdKDD and TargetAd Workshop, KDD 2017},
  year = {2017},
  publisher = {ACM}
}

```

## Technologies
- Python
- pandas
- scikit-learn
- DoubleML