import pandas as pd
import numpy as np
from faker import Faker
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
)
from datasets import Dataset
import torch
from sklearn.model_selection import train_test_split

# Initialize Faker with Canadian locale
fake = Faker("en_CA")


def generate_address_components():
    return {
        "building_number": fake.building_number(),
        "street_name": fake.street_name(),
        "city": fake.city(),
        "province": fake.province_abbr(),
        "postal_code": fake.postcode(),
        "country": "Canada",
    }


def generate_conversation_with_address():
    address = f"{fake.building_number()} {fake.street_name()}, {fake.city()}, {fake.province_abbr()} {fake.postcode()}, Canada"

    templates = [
        f"My address is {address}. Can you please update your records?",
        f"I recently moved to {address}. Please make a note of it.",
        f"For shipping, please use this address: {address}",
        f"I need to change my address in your system. It's now {address}",
        f"Could you confirm if you have my correct address? It should be {address}",
    ]

    return np.random.choice(templates)


def create_dataset(num_samples):
    conversations = [generate_conversation_with_address() for _ in range(num_samples)]
    return pd.DataFrame({"text": conversations})


# Create dataset
df = create_dataset(1000)

# Tokenize and align labels
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")


def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["text"], truncation=True, padding=True, is_split_into_words=False
    )
    labels = []
    for i, label in enumerate(examples["labels"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            else:
                label_ids.append(-100)
            previous_word_idx = word_idx
        labels.append(label_ids)

    tokenized_inputs["labels"] = labels
    return tokenized_inputs


# Function to create labels
def create_labels(text):
    words = text.split()
    labels = ["O"] * len(words)
    address_start = False
    for i, word in enumerate(words):
        if word in ["address:", "address", "to:"]:
            address_start = True
        elif address_start and word.endswith("Canada"):
            labels[i] = "I-ADDRESS"
            address_start = False
        elif address_start:
            labels[i] = "I-ADDRESS"
    return labels


# Create labels
df["labels"] = df["text"].apply(create_labels)

# Split the data
train_df, val_df = train_test_split(df, test_size=0.2)

# Create datasets
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

# Tokenize datasets
tokenized_train = train_dataset.map(tokenize_and_align_labels, batched=True)
tokenized_val = val_dataset.map(tokenize_and_align_labels, batched=True)

# Load pre-trained model
model = AutoModelForTokenClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=3
)

# Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
)

# Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    tokenizer=tokenizer,
)

# Train the model
trainer.train()

# Save the model
trainer.save_model("./canadian_address_extraction_model")
