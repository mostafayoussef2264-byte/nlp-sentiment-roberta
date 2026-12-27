# IMDB Sentiment Classification with RoBERTa

A notebook that fine-tunes RoBERTa on the IMDB movie review dataset and then
classifies a review as **positive** or **negative**.

It is one notebook and it runs from the first cell to the last. On one free GPU
it takes about 2 hours 45 minutes; the last cells print the accuracy, the
per-class numbers and a confusion matrix, and one cell lets you type your own
sentences.

## Files

| File | What it is |
| --- | --- |
| `NLP_sentiment_roberta-base-512.ipynb` | The notebook (training + evaluation) |
| `requirements.txt` | The packages the notebook imports |

## What you need

- Python 3.10 or newer, or just Colab / Kaggle (they already have the packages).
- A GPU is strongly recommended. Training took 164.6 minutes on a single T4; on
  CPU the same run takes many hours.
- Internet on the first run, to download the dataset and the pretrained weights.

## Install

```
pip install -r requirements.txt
```

On Colab or Kaggle you can skip this: the first cell already runs
`!pip install -q transformers datasets`.

## Dataset

IMDB is downloaded by the notebook itself, there is nothing to download by hand
and no account is needed:

```python
dataset = load_dataset("stanfordnlp/imdb")
train_data = dataset["train"]   # 25,000 reviews
test_data  = dataset["test"]    # 25,000 reviews, never trained on
```

The first run downloads about 80 MB and caches it, so later runs start faster.

## Model and settings

| Setting | Value |
| --- | --- |
| Model | `roberta-base` (12 layers, about 125M parameters) |
| Output layer | `num_labels=2` (negative, positive) |
| Max review length | 512 tokens, truncated and padded |
| Batch size | 16 |
| Epochs | 3, fixed in advance |
| Learning rate | 2e-5 |
| Warm-up | 10% of the steps |
| Weight decay | 0.01 |
| Optimizer | AdamW |
| Gradient clipping | 1.0 |
| Precision | fp32 |

All 25,000 training reviews are used. There is no validation split and no early
stopping, because the number of epochs is decided before the run. The 25,000 test
reviews are never trained on, so the final accuracy is still an honest number.

## How to run it

1. Open the notebook.
   - Colab: <https://colab.research.google.com> -> **File -> Upload notebook** -> pick
     the `.ipynb` -> **Runtime -> Change runtime type -> T4 GPU**.
   - Kaggle: **Create -> Notebook -> File -> Import notebook**, then in **Settings**
     choose **Accelerator: GPU T4 x2** and turn **Internet: on** (the dataset
     download needs it).
2. **Runtime -> Run all**.
3. The cells run in this order: install and import -> load IMDB -> tokenizer ->
   tokenize the dataset -> load the pretrained model -> DataLoaders -> 3 epochs of
   fine-tuning -> learning curve -> accuracy on the test set -> precision, recall,
   F1 and confusion matrix -> predictions CSV -> try your own sentences -> save
   the model -> optional upload to Hugging Face.

The first cell prints the device. It should say `Device: cuda`. If it says `cpu`,
the GPU is not enabled and training will be very slow.

## Run one example

After the notebook has finished, section 10 ("Try it on new sentences") does
exactly this. In a new cell, or by editing the list in that cell:

```python
predict("This movie was an absolute masterpiece, I loved every minute of it.")
```

The function returns a label and a confidence, and the cell prints a line like
this one:

```
positive  99.9%   <- This movie was an absolute masterpiece, I loved every minute of it.
```

The three sentences that are already in the notebook print this, from the run in
this README:

```
positive  99.9%   <- This movie was an absolute masterpiece, I loved every minute of it.
negative  99.9%   <- Boring, badly acted and far too long. I want my two hours back.
negative  99.9%   <- The acting was fine but the story made no sense at all.
```

The exact percentages depend on the run; the labels should not change.

## Expected results

On the 25,000 held-out test reviews this notebook gets:

- Accuracy: **95.52%** (23,879 of 25,000)
- Macro F1: **0.9552**

| Class | Precision | Recall | F1 |
| --- | --- | --- | --- |
| negative | 95.86 | 95.14 | 95.50 |
| positive | 95.17 | 95.90 | 95.53 |

Confusion matrix, rows are the actual label and columns the predicted one:

|  | predicted negative | predicted positive |
| --- | --- | --- |
| actual negative | 11,892 | 608 |
| actual positive | 513 | 11,987 |

Test accuracy after each epoch: 94.77, 95.14, 95.52.

Training time on a single T4: **164.6 minutes** for the 3 epochs. The notebook
prints it at the end of training, as `Training finished in ... minutes`.

The numbers above are printed by the notebook itself, so if you re-run it you get
your own numbers in the same places.

## Saving the model

Section 11 saves the fine-tuned model and its tokenizer to a folder called
`imdb-roberta-sentiment` next to the notebook:

```python
SAVE_DIR = "imdb-roberta-sentiment"
model.save_pretrained(SAVE_DIR)
tokenizer.save_pretrained(SAVE_DIR)
```

That folder is what a demo app needs: `AutoModelForSequenceClassification` and
`AutoTokenizer` can load it back with `from_pretrained(SAVE_DIR)`.

Section 12 is optional: it uploads the model to the Hugging Face Hub so an online
demo can load it. It reads the token from the notebook's secret store under the
name `HF_TOKEN`, so no token is written in the notebook. Skip it if you do not
need the online demo.

## Limits

The model was trained on movie reviews only, so it is good at movie reviews and
not much else. It reads the words, not the facts, so sarcasm and mixed reviews
are where it makes mistakes. For example it reads "What a masterpiece. I fell
asleep twice." as positive with 99.9% confidence.

About 4.5 of every 100 test reviews are classified wrong, and the confusion
matrix in the notebook shows which way those mistakes go. 12.8% of the test
reviews are longer than 512 tokens, so those are cut short before the model sees
them.
