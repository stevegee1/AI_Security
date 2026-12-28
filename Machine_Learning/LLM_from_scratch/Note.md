# Lecture Notes: LLM from Scratch

**Contents**

- [Lecture 1: Understanding the Large Language Models](#lecture-1-understanding-the-large-language-models)
  - [1.1 Background](#11-background)
  - [1.2 What makes an LLM "large"](#12-what-makes-an-llm-large)
  - [1.3 Pretraining and fine-tuning](#13-pretraining-and-fine-tuning)
  - [1.4 The original Transformer architecture](#14-the-original-transformer-architecture-has)
  - [1.5 3 main stages of coding an LLM](#15-3-main-stages-of-coding-an-llm)
- [Lecture 2: Working with Text Data](#lecture-2-working-with-text-data)
  - [2.1 Word embedding](#21-word-embedding)
  - [2.2 Embeddings in GPT models](#22-embeddings-in-gpt-models)
  - [2.3 Embedding dimensions](#23-embedding-dimensions)
  - [2.4 Preprocessing](#24-preprocessing)
  - [2.5 Token ID conversion](#25-token-id-conversion)
  - [2.6 Byte Pair Encoding (BPE)](#26-byte-pair-encoding-bpe)
  - [2.7 Data sampling with a sliding window](#27-data-sampling-with-a-sliding-window)
  - [2.8 Positional embeddings](#28-positional-embeddings)

---

## Lecture 1: Understanding the Large Language Models

### 1.1 Background

- The systems we grew up with and got used to follow rules conditionally (if this, else that... e.g., if an email contains this list of words, then it is spam, else not spam). However, these systems underperformed in contextual analysis and parsing detailed instructions. It would be infeasible to create rules for all conditions in a dynamic environment. Therefore, we need systems that are intelligent.
- We need systems that can understand natural language, which is the basic means of communicating human problems / external world. Language Models
- Previous generations of language models could not generate emails from keywords, which is a basic task for contemporary LLMs.
- Large Language Models (LLMs) have immensely improved Natural Language Processing (NLP).

> AI ---> Machine Learning ---> Deep Learning ---> Neural Network ---> LLMs

### 1.2 What makes an LLM "large"

- The **large** is in terms of model's size (parameters) and immense volume of data

### 1.3 Pretraining and fine-tuning

The broad overview of creating an LLM includes **pretraining** and **fine-tuning**.

- **pretraining** is where the LLM is trained on a broad, diverse large dataset of language to gain understanding of language.
- so this can be refined specifically through **fine-tuning:** the LLM is specifically trained on a narrower dataset.

To finetune a pretrained model depends on the capabilities of the model:
> **Few shot capabilities** - it can learn new tasks based on exposure to a few examples

> **Zero shot capabilities** - it can learn new tasks with no example.

However, like human, I think we learn better and faster with "few shot." So next time you are prompting your ChatGPT give it examples.

**Most popular categories of fine-tuning:**

1. **instruction fine-tuning** (instruction and answer pairs) and
2. **classification fine-tuning** (text and labels - email, spam or not spam)

Most modern LLMs rely on the **Transformer Architecture**

### 1.4 The original Transformer architecture has:

- Encoder
- Decoder
These are based on the original transformer architecture:

**BERT (Bidirectional Encoder Representations from Transformers)** - masked word prediction - text classification tasks, e.g., sentiment analysis on X(formerly Twitter). It uses only the encoder of the original transformer architecture.

**GPT (Generative Pre-trained Transformer)** - generative tasks - uses only the decoder of the original transformer architecture. It is capable of both zero-shot and few-shot learning tasks. It is considered an **autoregressive model** because it predicts text one word at a time.

> **Note:** not all transformers are LLMs, and not all LLMs use the transformer architecture - there are LLMs based on recurrent and convolutional architectures.

In this note, we will focus on GPT-like LLM.

### 1.5 3 main stages of coding an LLM:

- **Stage 1:**
  - Data preparation and sampling
  - Attention mechanism
  - LLM architecture
- **Stage 2:**
  - Training loop
  - Model evaluation
  - Load pretrained weights
- **Stage 3:**
  - Fine-tuning:
    - Dataset with class labels (classification)
    - Instruction dataset

---

## Lecture 2: Working with Text Data

### 2.1 Word embedding

> **Word embedding:** we represent a word as a numerical vector containing several values.

- We need this because neural networks do not comprehend words as we do naturally; we need a comprehensible representation of each word.
- Deep learning models do not understand raw content, e.g., audio and video; we translate this content into vector representations using an **embedding model**.
- We can also generate embeddings for sentences, paragraphs, and entire documents.
- Since our objective is to train a GPT-like LLM, we will focus on **word embeddings**.
- Most word embeddings are high-dimensional, resulting in more nuance in the relationships between words, i.e., the higher the dimensionality, the more specific the relationship we find between two words. However, this comes with more computational expense.

### 2.2 Embeddings in GPT models

Unlike **word2vec** which generates static word embeddings, GPT models use an **embedding layer** that is part of neural network itself.

- An advantage of this approach is that embedding representations can be optimized alongside the rest of the GPT network.
- Rather than relying on separately pretrained embeddings, GPT learns representations that are specifically adapted to its training data and objectives.
- Furthermore, GPT models produce **contextualized output embeddings**.

### 2.3 Embedding dimensions

For example, the embedding dimensions (often referred to as the embedding size or model's hidden state size) vary based on the specific model architecture.

This represents a trade-off between **representational capacity** and **computational efficiency**.

For instance:

- **GPT-2:** The 117-million-parameter model has an embedding dimension of 768.
- **GPT-3:** The 175-billion-parameter model has an embedding dimension of 12,288.

### 2.4 Preprocessing

This is the preprocessing step: splitting text into individual words, converting words into tokens, and transforming tokens into embedding vectors.

### 2.5 Token ID conversion

Each token is uniquely mapped to an ID in a vocabulary

### 2.6 Byte Pair Encoding (BPE)

1. It adds all individual single chars to its vocab
2. In the next stage, it examines character combinations and identifies those that occur most frequently together in words. Such a pair can then be merged into a single token based on its frequency of occurrence.

### 2.7 Data sampling with a sliding window

**Next-token prediction**

We can implement a data loader that generates batches input-target pairs.

### 2.8 Positional embeddings

**Token embeddings + Positional embeddings = Input embeddings**

_for simplicity, we represent token embeddings as 1:_

![Token embeddings + Positional embeddings = Input embeddings](images/positional-embeddings.svg)

We have:
* Relative positional embedding
* Absolute positional embedding
Both have their advantages and disadvantages:
Absolute positional embeddings provide information about the exact position of each token in a sequence, helping the model understand token order. Relative positional embeddings, on the other hand, focus on the relationships between tokens, potentially improving contextual understanding.

