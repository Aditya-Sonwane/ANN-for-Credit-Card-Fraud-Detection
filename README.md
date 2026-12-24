# 💳 ANN for Credit Card Fraud Detection

An **Artificial Neural Network (ANN)** with a **sigmoid** output that detects fraudulent credit card transactions, with a simple Streamlit app.

## Overview

| | |
|---|---|
| **Problem** | Binary classification: fraud (1) or legitimate (0) |
| **Model** | ANN built with TensorFlow / Keras, sigmoid output |
| **Dataset** | [Credit Card Fraud Detection (Kaggle)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), 284,807 transactions |
| **Challenge** | Extreme imbalance: only 0.17% of transactions are fraud |
| **Loss / Optimizer** | Binary cross-entropy / Adam (backpropagation) |
| **Metrics** | PR-AUC, precision, recall, F1 (not accuracy) |
| **App** | Streamlit |

## Why not accuracy?

A model that labels every transaction "legitimate" is 99.8% accurate and catches zero fraud. So this project uses **precision** (of the transactions flagged, how many are really fraud), **recall** (of all fraud, how much is caught) and **PR-AUC**, which describe performance on the rare class.

## ANN architecture

| Layer | Size | Activation |
|---|---|---|
| Input + normalization | 31 features | – |
| Hidden layer 1 | 64 neurons | ReLU |
| Dropout | 30% | – |
| Hidden layer 2 | 32 neurons | ReLU |
| Dropout | 30% | – |
| Output | 1 neuron | **Sigmoid** |

**Input features:** the 28 anonymized features `V1` to `V28`, log of the amount (amounts are very skewed), and the hour of day (sine/cosine).

**Handling the imbalance:**
- The output bias starts at the real fraud rate, so training starts from the right baseline.
- The decision threshold is tuned on validation data instead of using a fixed 0.5.
- I also tested class weighting on validation data. It did not help (validation PR-AUC: no weights 0.827, moderate weights 0.813, full balancing 0.675), so the final model uses none, and its output stays a true probability.
- Duplicate rows (1,081) are removed, and the train/validation/test split is stratified so each keeps the same share of fraud.


## Results

Trained on 283,726 unique transactions (473 fraud). The test set has 72 frauds and 42,489 legitimate transactions, and was used only once.

| Split | PR-AUC |
|---|---|
| Train | 0.8975 |
| Validation | 0.8294 |
| Test | **0.7809** |

Test ROC-AUC: **0.9773**

**Threshold analysis (test set).** The sigmoid outputs a probability, and the threshold decides what counts as fraud:

| Threshold | Precision | Recall | F1 | False alarms | Missed fraud |
|---|---|---|---|---|---|
| 0.3 | 0.88 | 0.72 | 0.79 | 7 | 20 |
| 0.5 | 0.89 | 0.71 | 0.79 | 6 | 21 |
| 0.7 | 0.92 | 0.65 | 0.76 | 4 | 25 |
| 0.77 (tuned on validation) | 0.94 | 0.65 | 0.77 | 3 | 25 |

At the tuned threshold the model catches **47 of 72 frauds** and raises only **3 false alarms among 42,489 legitimate transactions**.

![Learning curves](reports/figures/loss_curve.png)

**Reading these results honestly:** the test set contains only 72 frauds, so every fraud metric moves noticeably with a handful of cases. For example, thresholds 0.3 and 0.5 catch more frauds on the test set than the threshold tuned on validation (52 and 51 versus 47), at the cost of 3 to 4 more false alarms. The threshold was still chosen on validation data only, to keep the test set an honest, untouched final check.

## Repository structure

```
ann-credit-card-fraud-detection/
├── app/app.py                      # Streamlit interface
├── data/
│   ├── raw/                        
│   ├── sample_transactions.csv     
│   └── README.md                   
├── models/                         # trained ANN + tuned threshold 
├── notebooks/01_ann_fraud_detection.ipynb
├── reports/                        # metrics.json and plots
├── src/
│   ├── config.py                   # paths and settings
│   ├── data.py                     # load, clean, stratified split
│   ├── features.py                 # input features
│   ├── model.py                    # the ANN
│   ├── evaluate.py                 # precision, recall, PR-AUC, threshold search, fit check
│   ├── train.py                    # training script
│   └── predict.py                  # scoring for the app
├── tests/
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Aditya-Sonwane/ANN-for-Credit-Card-Fraud-Detection.git
cd ann-credit-card-fraud-detection
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app/app.py             


python -m src.train
pytest
```
