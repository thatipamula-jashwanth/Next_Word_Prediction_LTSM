# LSTM Next-Word Prediction Project

## Overview
This project implements a **next-word prediction model** using an **LSTM neural network** in TensorFlow/Keras. The goal is to predict the most probable next word given a sequence of words, and to generate sentences from seed text.  

The dataset contains **2,650 sentences** and it has been preprocessed, tokenized, padded, and split into training and validation sets.

---

## Dataset
- Contains **2,650 sentences**.
- Sentences vary in length.
- Dataset is used purely for sequence prediction.

---

## Preprocessing
1. **Lowercasing** – All text is converted to lowercase.
2. **Removing unwanted characters** – Special characters like `@#$%^&*()` and punctuation are removed.
3. **Removing extra spaces** – Multiple spaces are reduced to a single space.
4. **Tokenization** – Text is converted to integer sequences using Keras `Tokenizer`.
5. **Padding sequences** – All sequences are padded to a fixed `max_len`.
6. **Train/test split** – Data is split for training and validation.

---

## Model Architecture
- **Embedding Layer** – Converts integer tokens into dense vectors (size 64).
- **LSTM Layer** – 128 units (`tanh` activation) with `sigmoid` recurrent activation.
- **Dense Output Layer** – Softmax over vocabulary for next-word prediction.

**Hyperparameters:**
- Epochs: 40
- Batch size: 32
- Optimizer: Adam
- Loss: Categorical Crossentropy

---

## Training Results
- Training Accuracy: **0.61**
- Validation Accuracy: **0.64**

> Accuracy represents exact next-word matches. Some sentences may still sound quirky due to the small dataset size.

