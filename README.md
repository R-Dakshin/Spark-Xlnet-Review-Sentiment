# Large-Scale Product Review Sentiment Analysis

This project uses Apache Spark to clean and tokenize product reviews, then fine-tunes an XLNet sequence-classification model to predict whether a review is positive or negative.

## How it works

1. Reads `Reviews.csv` with Spark and selects the `Text` and `Score` columns.
2. Cleans review text and labels scores above 3 as positive; scores of 3 or below are negative.
3. Tokenizes reviews with the pretrained `xlnet-base-cased` tokenizer and writes the processed data to Parquet.
4. Splits the data into training and test sets, fine-tunes XLNet, and prints test accuracy and a sample prediction.

## Requirements

- Python 3
- Java installed and configured for Apache Spark
- Sufficient memory for Spark and for loading the processed dataset into Pandas; a CUDA-capable GPU is optional

Install the Python dependencies:

```bash
python -m pip install pyspark transformers torch scikit-learn pandas pyarrow
```

The first run downloads the pretrained XLNet tokenizer and model.

## Dataset

`Reviews.csv` contains 568,454 product-review records and is approximately 301 MB. It has these columns:

| Column | Description |
| --- | --- |
| `Id` | Review record identifier |
| `ProductId` | Product identifier |
| `UserId` | Reviewer identifier |
| `ProfileName` | Reviewer profile name |
| `HelpfulnessNumerator` | Number of readers who found the review helpful |
| `HelpfulnessDenominator` | Number of readers who rated the review's helpfulness |
| `Score` | Product rating from 1 to 5 |
| `Time` | Review timestamp |
| `Summary` | Review headline |
| `Text` | Review body |

The script uses only `Text` and `Score`. It maps scores 1–3 to negative and 4–5 to positive; the dataset is imbalanced, with roughly 78% of reviews in the positive class.

Place the dataset in the project directory as `Reviews.csv`. The script does not download it.

The supplied dataset is intentionally excluded from Git because it is large. Obtain it separately and keep the filename and columns expected by the script. If you need to version large data files, use Git LFS or an external data store.

## Run

```bash
python Main_Code.py
```

The script writes intermediate tokenized data to `tokenized_reviews.parquet/`, trains for three epochs, and prints the test accuracy and the result for a sample review. The training parameters, including sequence length and batch size, are defined near the top of `Main_Code.py`.
