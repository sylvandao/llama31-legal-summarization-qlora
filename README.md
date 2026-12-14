# Plain-English summaries of legal text with Llama 3.1 8B and QLoRA

**English** | [Tiếng Việt](README.vi.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sylvandao/llama31-legal-summarization-qlora/blob/main/legal_summarization_qlora.ipynb)

This project fine-tunes an 8-billion-parameter language model to rewrite a contract excerpt as one short, plain sentence, on a single 16 GB GPU. It is my solution to AI Makerspace's [LLM Engineering Challenge](https://github.com/AI-Maker-Space/LLM-Engineering-Foundations-to-SLMs-Open-Source/tree/main/00_LLME_Challenge), and the notebook follows the challenge's five tasks.

![Annotated diagram of the five tasks: load a compact model, collect examples, add a small layer, practise then stop, share then compare](assets/solution_en.png)

## Results so far

**March 2025 run.** I trained for 500 steps on a Colab GPU in about 42 minutes. These numbers come from the [training log](results/march_2025_training_log.csv) saved with the model.

| | Step 50 | Step 500 |
|---|---|---|
| Training loss | 1.106 | 0.007 |
| Validation loss (lower is better) | **1.463** | 2.387 |

The model peaked after about 10% of the run. After that it memorised its 68 training examples and got worse on text it had not seen.

**Corrected version.** The notebook now stops at the best checkpoint, uses a fixed seed, computes the loss on the summary only, and scores the model with ROUGE against two baselines. I have tested this code end to end with a tiny stand-in model. The full 8B GPU run is still to come, so there are no scores for it yet.

The score to beat is the simplest baseline, which copies the first 16 words of each excerpt:

| System | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Copy the first 16 words | 0.162 | 0.035 | 0.129 |

## Run it

1. Open the notebook with the Colab button above.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Choose **Runtime → Run all**. No Hugging Face token is needed.

The data, baseline and March 2025 outputs are already saved in the notebook, so you can read them without running anything.

## The March 2025 model

The weights are on Hugging Face. The latest version of the [adapter repository](https://huggingface.co/0xtungdx/llama381binstruct_summarize_short) holds an empty adapter file, because a second upload made after merging replaced it. The trained adapter is still available at an earlier revision:

```python
from peft import PeftModel

model = PeftModel.from_pretrained(
    base_model,  # NousResearch/Meta-Llama-3.1-8B-Instruct
    "0xtungdx/llama381binstruct_summarize_short",
    revision="d51612f39b2ba8dfc5f7475d736eb15179be8d10",
)
```

## What is in this repository

| Path | Contents |
|---|---|
| [legal_summarization_qlora.ipynb](legal_summarization_qlora.ipynb) | The full project in five tasks, explained in English and Vietnamese |
| [results/](results/) | Loss values from the March 2025 run |
| [assets/](assets/) | The solution diagram in both languages |
| [scripts/](scripts/) | Code that generates the diagram and the notebook |

## Limits

- This is not legal advice. A short summary can leave out conditions that matter.
- The dataset is small: 85 pairs from 9 documents, with only 9 test excerpts. Every test excerpt comes from a document that also appears in training, so the score covers new clauses, not new contracts.
- Some labels are noisy. Two human summaries hold no real content. One of them, "hi.", is in the test set, so even a perfect system cannot reach a perfect score.
- ROUGE counts shared words. It does not check whether a summary is legally accurate.

## Credits

The project is based on AI Makerspace's [LLM Engineering Challenge](https://github.com/AI-Maker-Space/LLM-Engineering-Foundations-to-SLMs-Open-Source/tree/main/00_LLME_Challenge) ([original Colab](https://colab.research.google.com/drive/16oeDV8RTpn_3irlZQmZ4yXZjkW_bvxfT?usp=sharing)), which set the five-task structure, base model, prompt and LoRA settings. I added the fixed test set, baselines, ROUGE scoring, early stopping and the bilingual explanations. The data is [Plain English Summarization of Contracts](https://github.com/lauramanor/legal_summarization) (Manor and Li, 2019, Apache-2.0). The base model is subject to the Llama 3.1 Community License.
