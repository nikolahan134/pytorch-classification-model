# Emotion Classifier with PyTorch and Hugging Face

This is a learning project for building a real NLP text classifier with PyTorch.

The model predicts the emotion expressed in a short piece of text. It uses the
Hugging Face `dair-ai/emotion` dataset and a pretrained DistilBERT transformer,
then adds a small custom PyTorch classification head on top.

## What The Model Predicts

The dataset has six emotion labels:

- `sadness`
- `joy`
- `love`
- `anger`
- `fear`
- `surprise`

Example input:

```text
I am excited to keep learning PyTorch
```

Example output after training:

```text
Predicted emotion: joy
```

## Important: Python Version

Use **Python 3.12** for this project. Python 3.11 should also work, but 3.12 is
the recommended version.

Do not use Python 3.14 yet. This project depends on PyTorch, Hugging Face
`datasets`, pandas, scikit-learn, and pyarrow. Some of those packages include
compiled native code, and very new Python versions can crash during imports
before your own training code runs. In this project, Python 3.14 crashed while
importing `pyarrow`, so `train.py` never created `checkpoints/best_model.pt`.

## Project Structure

```text
pytorch-classification-model/
|-- README.md
|-- requirements.txt
|-- config.py
|-- checkpoints/
|   |-- best_model.pt
|   `-- last_model.pt
|-- reports/
|   |-- metrics.json
|   |-- classification_report.txt
|   `-- confusion_matrix.png
|-- notebooks/
|   `-- explorations.ipynb
`-- src/
    |-- dataset.py
    |-- model.py
    |-- train.py
    |-- evaluate.py
    |-- predict.py
    `-- utils.py
```

The `checkpoints/` and `reports/` files are created after successful training
and evaluation. They may be empty when you first clone or open the project.

## Setup

From the project root:

```powershell
cd pytorch-classification-model
```

Create a virtual environment:

```powershell
py -3.12 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\activate
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check the Python version:

```powershell
python --version
```

## NVIDIA GPU Setup

The `requirements.txt` file contains:

```text
torch>=2.2.0
```

That means "install PyTorch version 2.2.0 or newer". It does not say whether the
installed PyTorch build should support CUDA. By default, pip may install a
CPU-only build, which shows up like this:

```text
torch 2.12.0+cpu
```

The `+cpu` part is added by the installed PyTorch package itself. It means that
PyTorch can run on the CPU only, even if your computer has an NVIDIA GPU.

For NVIDIA GPU training, install the CUDA PyTorch build after installing the
normal requirements:

```powershell
python -m pip uninstall -y torch torchvision torchaudio
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124 or use appropriate version for your graphic card
```

Check that PyTorch can see the GPU:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

If `torch.cuda.is_available()` prints `True`, `src/train.py` should print:

```text
Using device: cuda
```

## Train

Run training first:

```powershell
python src/train.py
```

Training saves:

```text
checkpoints/last_model.pt
checkpoints/best_model.pt
```

`best_model.pt` is the checkpoint used by evaluation and prediction.

## Evaluate

After training finishes, run:

```powershell
python src/evaluate.py
```

Evaluation writes:

```text
reports/metrics.json
reports/classification_report.txt
reports/confusion_matrix.png
```

It also prints the test metrics and classification report in the terminal.

## Predict

After training has created `checkpoints/best_model.pt`, run:

```powershell
python src/predict.py --text "text that you want to classify"
```

The script prints the predicted emotion and the probability for each label.

## Configuration

Most settings live in `config.py`, including:

- pretrained model name
- batch sizes
- number of epochs
- learning rate
- max token length
- output paths
- label names

For a quicker test run, reduce `num_epochs` in `config.py`.
