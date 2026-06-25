# Project 61: Question Generation from Text (T5)

This project implements an **Automatic Question Generation** pipeline that leverages a pre-trained **T5 (Text-to-Text Transfer Transformer)** model (`mrm8488/t5-base-finetuned-question-generation-ap`) loaded on a TensorFlow backend. Given a source context paragraph and a target answer, the model generates a corresponding, grammatically correct question using autoregressive beam search decoding.

---

## 1. Concept & Mathematical Foundation

### A. Text-to-Text Framework
T5 models all NLP tasks as a unified text-to-text format where both the input and output are text strings. For question generation, the model is prompted with a formatted string containing the target answer and source context:
$$\text{Input} = \text{"answer: [Answer] context: [Context] </s>"}$$

### B. Sequence-to-Sequence Modeling
The transformer encoder-decoder maps an input token sequence $X = (x_1, \dots, x_T)$ to an output token sequence $Y = (y_1, \dots, y_{T'})$ by factoring the conditional probability:
$$P(Y \mid X) = \prod_{i=1}^{T'} P(y_i \mid y_{<i}, X)$$
where $y_{<i} = (y_1, \dots, y_{i-1})$ represents the previously generated tokens.

### C. Cross-Attention Mechanism
The decoder query vectors $Q_{dec}$ attend to the encoder output key and value representations $K_{enc}$ and $V_{enc}$ using Multi-Head Cross-Attention:
$$\text{Attention}(Q_{dec}, K_{enc}, V_{enc}) = \text{softmax}\left(\frac{Q_{dec} K_{enc}^T}{\sqrt{d_k}}\right) V_{enc}$$
where $d_k$ is the projection dimension of the keys.

### D. Beam Search Decoding
To decode the most likely sequence, we employ **Beam Search** with a width $B$. Instead of greedily picking the single best token at each step, Beam Search maintains the $B$ top candidate sequences. The cumulative sequence log-probability is maximized:
$$\text{Score}(y_{1:i} \mid X) = \sum_{j=1}^{i} \log P(y_j \mid y_{<j}, X)$$

To prevent bias against longer sequences, a length penalty normalization is applied:
$$\text{Score}_{lp}(y_{1:i} \mid X) = \frac{\sum_{j=1}^{i} \log P(y_j \mid y_{<j}, X)}{lp(i)}$$
where $lp(i) = \frac{(5 + i)^\alpha}{(5 + 1)^\alpha}$ and $\alpha$ is a length penalty parameter (typically $\approx 0.6$).

---

## 2. Pipeline Design

1. **Preprocessing / Formatting**: Combines target answers and contexts into T5-compatible prompts: `answer: <ans> context: <ctx> </s>`.
2. **Tokenizer (`AutoTokenizer`)**: Local tokenizer mapping text words to subword tokens using T5's SentencePiece vocabulary.
3. **Pretrained T5 Model (`TFT5ForConditionalGeneration`)**: Loads the pre-trained weights from Hugging Face, converting PyTorch weights to TensorFlow on-the-fly (`from_pt=True`).
4. **Generation Head**: Generates tokens autoregressively using beam search decoding parameters:
   - `num_beams=4`
   - `max_length=64`
   - `early_stopping=True`
5. **Post-processing**: Decodes token IDs back to text and strips any default prefix (e.g. `question: `).
6. **Latency Benchmarking**: Measures and plots the relationship between input token length and model inference latency.

---

## 3. How to Run

Execute the pipeline to run inference, measure latency, and save the evaluation dashboard:
```bash
python main.py
```

---

## Results

Upon running the model, the script outputs generated questions for each context-answer pair and produces the following analytical dashboard:

![Question Generation Results](question_generation_results.png)
