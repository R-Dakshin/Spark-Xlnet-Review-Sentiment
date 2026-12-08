# Required Libraries
from pyspark.sql import SparkSession
from pyspark.sql.functions import udf, col
from pyspark.sql.types import ArrayType, IntegerType, StringType
from transformers import XLNetTokenizer, XLNetForSequenceClassification
from torch.optim import AdamW
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
import re

# --- CONFIGURATION ---
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
PARQUET_OUTPUT = "tokenized_reviews.parquet"
CSV_INPUT = "Reviews.csv"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Done 0")
# --- 1. SPARK SESSION INIT ---
spark = SparkSession.builder.appName("XLNetSentimentBigData").getOrCreate()
print("Done 0.5")
# --- 2. LOAD AND CLEAN DATA ---
data = spark.read.csv(CSV_INPUT, header=True).select("Text", "Score").dropna()
print("Done 1")
def clean_text(text):
    return re.sub(r"[^a-zA-Z\s]", "", text.lower()) if text else ""

clean_udf = udf(clean_text, StringType())
data = data.withColumn("CleanedText", clean_udf(col("Text")))
data = data.withColumn("Sentiment", (col("Score") > 3).cast("int"))

# --- 3. TOKENIZATION ---
tokenizer = XLNetTokenizer.from_pretrained("xlnet-base-cased")
tokenizer_bc = spark.sparkContext.broadcast(tokenizer)
print("Done 2")
def tokenize(text):
    enc = tokenizer_bc.value.encode_plus(
        text,
        add_special_tokens=True,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_attention_mask=True
    )
    return enc["input_ids"]
print("Done 3")
tokenize_udf = udf(tokenize, ArrayType(IntegerType()))
data = data.withColumn("input_ids", tokenize_udf(col("CleanedText")))

# --- 4. SAVE FOR PYTORCH ---
data.select("input_ids", "Sentiment").na.drop().write.mode("overwrite").parquet(PARQUET_OUTPUT)

# --- 5. LOAD INTO PANDAS FOR TRAINING ---
df = pd.read_parquet(PARQUET_OUTPUT)
input_ids = torch.tensor(df["input_ids"].tolist())
labels = torch.tensor(df["Sentiment"].tolist())

train_inputs, test_inputs, train_labels, test_labels = train_test_split(
    input_ids, labels, test_size=0.2, random_state=42
)
print("Done 4")
train_dataset = TensorDataset(train_inputs, train_labels)
test_dataset = TensorDataset(test_inputs, test_labels)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

# --- 6. LOAD & TRAIN MODEL ---
model = XLNetForSequenceClassification.from_pretrained("xlnet-base-cased", num_labels=2).to(device)
optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
print("Done 5")
model.train()
for epoch in range(EPOCHS):
    total_loss = 0
    for batch in train_loader:
        b_input_ids, b_labels = [x.to(device) for x in batch]
        outputs = model(input_ids=b_input_ids, labels=b_labels)
        loss = outputs.loss
        total_loss += loss.item()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    print(f"Epoch {epoch + 1} completed. Avg Loss: {total_loss / len(train_loader):.4f}")
print("Done 6")
# --- 7. EVALUATE MODEL ---
model.eval()
predictions, true_labels = [], []
with torch.no_grad():
    for batch in test_loader:
        b_input_ids, b_labels = [x.to(device) for x in batch]
        outputs = model(input_ids=b_input_ids)
        preds = torch.argmax(outputs.logits, axis=1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(b_labels.cpu().numpy())

acc = accuracy_score(true_labels, predictions)
print(f"\n✅ Test Accuracy: {acc:.4f}")

# --- 8. SAMPLE PREDICTION ---
def predict_sentiment(text):
    model.eval()
    encoded = tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    )
    with torch.no_grad():
        output = model(
            input_ids=encoded["input_ids"].to(device),
            attention_mask=encoded["attention_mask"].to(device)
        )
    pred = torch.argmax(output.logits).item()
    return "Positive" if pred == 1 else "Negative"

sample = "This product is very good and I love it!"
print(f"\n Sample Prediction: \"{sample}\" → {predict_sentiment(sample)}")

# --- 9. SHUTDOWN SPARK ---
spark.stop()
