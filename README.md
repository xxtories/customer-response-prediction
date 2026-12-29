# Customer Response Prediction

An end-to-end machine learning classification project that predicts whether a customer will subscribe to a bank term deposit using the UCI Bank Marketing dataset.

## Business Problem

Banks conduct marketing campaigns by contacting potential customers. This project aims to identify customers with a higher likelihood of subscribing, helping banks prioritize outreach and reduce unnecessary calls.

## Dataset

- 41,188 customer records
- 21 original columns, including the target
- Binary classification: Yes or No
- Imbalanced target distribution

Dataset source: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- FastAPI (planned)

## Project Workflow

1. Exploratory data analysis
2. Data cleaning and feature engineering
3. Stratified train, validation and test splitting
4. Data preprocessing
5. Baseline model development
6. Training and comparing classification algorithms
7. Classification threshold tuning
8. Feature importance analysis
9. Final model evaluation
10. Model serialization and API deployment (planned)

## Models Compared

- Dummy Classifier
- Logistic Regression
- Decision Tree
- Random Forest

Random Forest was selected as the leading model using validation performance and threshold-adjusted F1 score.

## Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 87.26% |
| Precision | 45.12% |
| Recall | 60.49% |
| F1 Score | 51.69% |
| ROC-AUC | 81.14% |
| Average Precision | 48.47% |

Selected classification threshold: **0.20**

## Key Findings

- Economic indicators were among the most influential predictive features.
- Previous campaign interactions contributed to predictive performance.
- Lowering the classification threshold improved subscriber identification at the cost of more false positives.
- Final test performance was consistent with validation performance.

## How to Run

Clone the repository and install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from UCI and place it in the `data/raw` directory.

Train the Random Forest model:

```bash
python src/train_random_forest.py
```

## Future Improvements

- Chronological evaluation to assess performance on future campaigns.
- Further hyperparameter optimization.
- FastAPI prediction endpoint.
- Interactive prediction interface.

## Limitations

The model was evaluated using a random stratified split. Performance may differ on future marketing campaigns because economic conditions and subscription rates change over time.