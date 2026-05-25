# Emotion Classifier with PyTorch and Hugging Face

This project is a step-by-step learning project for building a real NLP deep learning model with PyTorch.

We will train an emotion classifier using the Hugging Face dataset:

- Dataset: `dair-ai/emotion`
- Task: multi-class text classification
- Goal: predict the emotion expressed in a short text
- Classes:
  - sadness
  - joy
  - love
  - anger
  - fear
  - surprise

The project uses a pretrained transformer model, such as DistilBERT, to turn text into contextual embeddings. On top of those embeddings, we build our own custom PyTorch classification head.

---

## Why this project exists

The goal is not only to get good accuracy.

The goal is to understand the full deep learning workflow:

1. Load a real NLP dataset.
2. Tokenize text with a pretrained tokenizer.
3. Convert text and labels into PyTorch tensors.
4. Build a custom neural network.
5. Train the model with a manual PyTorch training loop.
6. Validate the model during training.
7. Evaluate the final model on test data.
8. Visualize test results with a confusion matrix.
9. Save and load the trained model.
10. Run inference on new text.

---

## Project structure

```text
emotion-classifier/
├── README.md
├── requirements.txt
├── config.py
├── data/
│   └── README.md
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
├── checkpoints/
├── notebooks/
│   └── exploration.ipynb
└── reports/
    ├── metrics.json
    ├── classification_report.txt
    └── confusion_matrix.png