# Saudi Government Services QA Assistant

A question-answering assistant for Saudi government e-services (Absher, Nafath, Najiz, Sehhaty, Qiwa, Sakani …).
The project compares **three ways** of using the same small language model and evaluates them with an **LLM-as-a-judge**:

1. **Base model (zero-shot)** — Qwen2.5-0.5B-Instruct with no training and no context
2. **Fine-tuned with LoRA** — the same model trained on question–answer pairs with `peft`
3. **RAG** — the base model answers with retrieved context from a sentence-embedding search

![Gradio interface: one question, three answers side by side](images/gradio_interface.png)

## Results

Evaluated on 48 test questions. The judge is **Llama-3.2-1B-Instruct** (a different model family from the one being tested).

| System | Average judge score (1–5) | Cosine similarity to reference (0–1) |
|---|---|---|
| Base (zero-shot) | 1.99 | 0.537 |
| Fine-tuned (LoRA) | 1.97 | 0.609 |
| RAG | 1.82 | **0.652** |

- **RAG and fine-tuning** produce answers much closer to the reference answers than the base model (similarity 0.65 and 0.61 vs 0.54).
- The **judge scores are close** for all three systems: a 1B judge model gives coarse scores, so the similarity metric is a useful second view.

### Fine-tuning

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen2.5-0.5B-Instruct |
| Training rows | 96 |
| Epochs / steps | 5 / 60 |
| Learning rate · batch size | 2e-4 · 8 (cosine scheduler, 5 warm-up steps) |
| LoRA | r = 16, alpha = 32, dropout = 0.05, on all attention and MLP projections |
| Loss | 3.69 → 0.60 |

The loss is computed on the answer tokens only (prompt tokens are masked with `-100`).

![Training loss curve](images/loss_curve.png)

## How it works

1. **Data** — English rows of the SaudiGov_QA dataset, split into train and test, converted to chat format (system / user / assistant).
2. **Baseline** — the base model answers the test questions with the same system prompt and generation settings used for every system.
3. **LoRA fine-tuning** — `transformers` Trainer + `peft`; only the small adapter matrices are trained and saved (`lora_adapter/`).
4. **RAG** — training Q&A pairs are embedded with `all-MiniLM-L6-v2`; for each question the top-3 most similar pairs are added to the prompt.
5. **Evaluation** — Llama-3.2-1B-Instruct scores each answer from 1 to 5 against the reference, plus cosine similarity between answer and reference embeddings.
6. **Interface** — a **Gradio** app shows the three answers to one question side by side.

## Repository

| Path | Content |
|---|---|
| `saudi_gov_qa_qwen.ipynb` | Full pipeline (Google Colab, GPU) with outputs |
| `lora_adapter/` | Trained LoRA adapter and tokenizer files |
| `results/answers_*.csv` | Answers of each system on the test questions |
| `results/final_results.csv` | All answers with judge scores and similarities |
| `results/summary_table.csv` | The results table above |
| `results/disagreement_examples.csv` | Questions where the systems disagreed most |
| `results/loss_curve_data.csv`, `results/training_details.json` | Training log and settings |

## Run it

Open the notebook in Google Colab with a GPU runtime, upload the `SaudiGov_QA.xlsx` dataset (not included), and run all cells.

To use the adapter:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
tok = AutoTokenizer.from_pretrained("lora_adapter")
model = PeftModel.from_pretrained(base, "lora_adapter")
```

## Tools

Python · PyTorch · Hugging Face Transformers · PEFT (LoRA) · Sentence-Transformers · Gradio · Pandas · Matplotlib · Google Colab

---
Made by [Rawabi Al-Atwi](https://github.com/rawabi3)
