# Sentiment Eval Harness

## What this project does

This project evaluates a sentiment classification system. It reads labeled text data, asks a language model to classify each text snippet as `positive`, `negative`, or `neutral`, and then compares the model predictions to the true labels.

## Project structure

- `src/main.py` - main entry point that runs the evaluation
- `src/llm_classifier.py` - sends text batches to the model and receives predictions
- `src/batch_processor.py` - splits the dataset into smaller batches
- `src/evaluator.py` - calculates accuracy, classification report, and confusion matrix
- `src/utils.py` - saves results and metrics to files
- `src/config.py` - loads model settings and API key from environment
- `data/sentiment_eval_dataset.csv` - labeled sentiment dataset
- `outputs/` - generated results and evaluation files

## Requirements

Install Python 3.10 or newer.

Required packages:

- `pandas`
- `scikit-learn`
- `groq`
- `python-dotenv`

## Setup

1. Create a virtual environment:

```powershell
python -m venv venv
```

2. Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

4. Create a `.env` file in the project root with the following values:

```text
GROQ_API_KEY=your_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
BATCH_SIZE=25
TEMPERATURE=0
```

## Run the project

From the project root:

```powershell
cd src
python main.py
```

## Output files

- `outputs/results.csv` � all predictions with actual labels
- `outputs/failed_cases.csv` � only predictions that were wrong
- `outputs/metrics.txt` � accuracy, classification report, and confusion matrix

## How it works

1. Load the dataset
2. Split the data into batches
3. Send each batch to the language model for sentiment prediction
4. Compare predictions to true labels
5. Save the results and evaluation metrics
