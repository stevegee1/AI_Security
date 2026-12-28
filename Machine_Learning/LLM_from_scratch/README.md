# LLM from Scratch

My personal notes and understanding of *Build a Large Language Model (From Scratch)* by Sebastian Raschka.

## Project workflow

![Project workflow: Stage 1, building an LLM; Stage 2, foundation model; Stage 3, fine-tuning into a classifier or personal assistant](images/project-workflow.svg)

_Adapted from Sebastian Raschka, *Build a Large Language Model (From Scratch)*._

## Lecture notes

Click any section to go straight to it in [Note.md](Note.md).

- [Lecture 1: Understanding the Large Language Models](Note.md#lecture-1-understanding-the-large-language-models)
  - [1.1 Background](Note.md#11-background)
  - [1.2 What makes an LLM "large"](Note.md#12-what-makes-an-llm-large)
  - [1.3 Pretraining and fine-tuning](Note.md#13-pretraining-and-fine-tuning)
  - [1.4 The original Transformer architecture](Note.md#14-the-original-transformer-architecture-has)
  - [1.5 3 main stages of coding an LLM](Note.md#15-3-main-stages-of-coding-an-llm)
- [Lecture 2: Working with Text Data](Note.md#lecture-2-working-with-text-data)
  - [2.1 Word embedding](Note.md#21-word-embedding)
  - [2.2 Embeddings in GPT models](Note.md#22-embeddings-in-gpt-models)
  - [2.3 Embedding dimensions](Note.md#23-embedding-dimensions)
  - [2.4 Preprocessing](Note.md#24-preprocessing)
  - [2.5 Token ID conversion](Note.md#25-token-id-conversion)
  - [2.6 Byte Pair Encoding (BPE)](Note.md#26-byte-pair-encoding-bpe)
  - [2.7 Data sampling with a sliding window](Note.md#27-data-sampling-with-a-sliding-window)
  - [2.8 Positional embeddings](Note.md#28-positional-embeddings)

## Project files

- [Note.md](Note.md): lecture notes
- [scratch02.ipynb](scratch02.ipynb): notebook with the code for working with text data
- [the-verdict.txt](the-verdict.txt): sample text used in the notebook
- [requirements.txt](requirements.txt): Python packages
- [images/](images/): diagrams used in the README and notes
