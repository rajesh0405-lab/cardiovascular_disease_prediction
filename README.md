# AI-Based Cardiovascular Disease Prediction
Educational project comparing Decision Tree, Gaussian Naive Bayes, KNN, and an Artificial Neural Network (MLP).

**Safety:** This is an academic demonstration, not a medical device. It is not validated for clinical use and must not be used to diagnose, rule out disease, or make treatment decisions. Consult a qualified healthcare professional about health concerns.

## Features
- CSV upload and dataset exploration
- Missing-value imputation, categorical encoding, numerical scaling
- Stratified train/test split and 5-fold cross-validation
- Accuracy, precision, recall, F1-score, confusion matrices
- Basic model-based feature importance and CSV exports

## Dataset
The included `data/synthetic_demo_only.csv` is artificially generated solely to test the software workflow. It is not real patient data and its scores have no medical meaning. Upload a permitted dataset with a binary target column such as `cardio` (0/1). Common cardiovascular dataset columns include age, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active, cardio. Do not upload identifiable patient data.

## Run
Python 3.9+ recommended:
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Algorithm notes
Decision Tree uses rule-based splits; Naive Bayes uses a conditional-independence assumption; KNN classifies by nearby examples and requires scaling; MLP learns nonlinear patterns and can be less interpretable. Metrics depend on dataset quality, label definition, class balance, and population. Feature importance is descriptive, not causal.
