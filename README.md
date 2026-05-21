# Phishing Email Detection Model

A scikit-learn project that classifies emails as **Phishing** or **Safe** using both textual content and URL-related heuristic features.

## Key Features

- Trains on a labeled dataset of phishing and legitimate emails
- Extracts URL and keyword-based features from each email
- Classifies emails as `Phishing` or `Safe`
- Displays accuracy and a confusion matrix
- Saves the trained model and confusion matrix image for submission

## Project Structure

- `main.py` - trains, evaluates, and optionally predicts a single email
- `features.py` - custom feature extractor for phishing indicators
- `data_utils.py` - dataset loading and label cleanup
- `data/sample_emails.csv` - starter dataset you can run immediately
- `artifacts/` - saved model output
- `reports/` - evaluation output such as the confusion matrix image

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run Training

```powershell
python main.py
```

This will:

- train the model on `data/sample_emails.csv`
- print accuracy and the classification report
- print the confusion matrix
- save the trained model to `artifacts/phishing_email_detector.joblib`
- save the confusion matrix image to `reports/confusion_matrix.png`

## Predict a Single Email

```powershell
python main.py --email "Your account will be suspended unless you verify your password at https://secure-example.com"
```

## Dataset Format

Use a CSV file with two columns:

- `label` - `phishing` or `safe`
- `text` - the email body/content

Example:

```csv
label,text
phishing,Verify your account immediately at http://malicious.example
safe,Please find the meeting summary attached.
```

## Submit Work

If you are submitting this project, include:

- the source code
- the dataset used for training
- the generated confusion matrix image
- a short note showing the final accuracy from your run
