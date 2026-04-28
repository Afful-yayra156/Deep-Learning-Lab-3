# Deep-Learning-Lab-3
A multilayer perceptron (MLP) classification project built to predict used car price categories using two approaches: a from-scratch implementation and a concise PyTorch implementation, both following the D2L (Dive into Deep Learning) textbook style.






# CS464: Deep Learning — Lab 3: Multilayer Perceptron

A multilayer perceptron (MLP) classification project built to predict used car price categories using two approaches: a **from-scratch** implementation and a **concise PyTorch** implementation, both following the D2L (Dive into Deep Learning) textbook style.

---

## Dataset

**Used Car Price Prediction** — sourced from [Kaggle](https://www.kaggle.com/datasets/ayaz11/used-car-price-prediction/data).

The dataset contains car listing details including mileage, year, condition (accident history), and price. For this lab, the continuous price column was converted into four categories — *cheap*, *average*, *expensive*, and *very expensive* — to frame the task as multi-class classification.

---

## Project Structure

```
Lab3/
├── Elizabeth_Avevor_Lab3.ipynb   # Full notebook with code and outputs
└── CS464_Deep_Learning_Lab_3.pdf # Original assignment brief
```

---

## Categorisation Strategy (Question 1)

A **quartile-based approach** was used to assign price categories, splitting the price distribution into four roughly equal groups:

| Quartile        | Category       |
|-----------------|----------------|
| ≤ 25th percentile | cheap        |
| 25th – 50th     | average        |
| 50th – 75th     | expensive      |
| > 75th percentile | very expensive |

This ensures a balanced class distribution, which is important for classification tasks.

---

## What Was Built

### Question 2 — MLP from Scratch
A custom MLP with one hidden layer (256 units), hand-implemented using `nn.Parameter` tensors, a manual ReLU activation, and cross-entropy loss. Trained with SGD over 100 epochs.

**Part A — Features: Miles & Year**
- 2-input → 256 hidden → 4-output architecture
- Plotted training and validation loss curves over 100 epochs
- Printed predictions vs. actuals for 5 held-out test examples
- Evaluated using accuracy on the test set

**Part B — Features: Miles, Year & Number of Accidents**
- Accident counts extracted from the `condition` column via regex
- Extended to a 3-input model; same train/test split and same 5 test examples used for comparison

### Question 3 — Concise MLP (`nn.Sequential`)
Re-implemented using PyTorch's `nn.Sequential`, `nn.LazyLinear`, and `nn.ReLU` — cleaner and more idiomatic. Same dataset splits as Question 2.

**Part A — Features: Miles & Year**

**Part B — Features: Miles, Year & Number of Accidents**

---

## Tech Stack

- Python, PyTorch
- D2L (`d2l`) library
- pandas, NumPy, scikit-learn, matplotlib, seaborn

---

## How to Run

1. Download the dataset from Kaggle and place `car_web_scraped_dataset.csv` in the same directory as the notebook.
2. Install dependencies:
   ```bash
   pip install torch d2l pandas scikit-learn scipy matplotlib seaborn
   ```
3. Open and run `Elizabeth_Avevor_Lab3.ipynb` cell by cell.

---

*Submitted for CS464: Deep Learning — Ashesi University*
