"""Generate legal_summarization_qlora.ipynb (bilingual EN/VI).

Cells tagged "gpu" need a CUDA GPU and are meant to be run on Colab.
Usage: python scripts/build_notebook.py
"""
import pathlib
import nbformat as nbf

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = "sylvandao/llama31-legal-summarization-qlora"
CHALLENGE = "https://github.com/AI-Maker-Space/LLM-Engineering-Foundations-to-SLMs-Open-Source/tree/main/00_LLME_Challenge"
CHALLENGE_COLAB = "https://colab.research.google.com/drive/16oeDV8RTpn_3irlZQmZ4yXZjkW_bvxfT?usp=sharing"
RAW = f"https://raw.githubusercontent.com/{REPO}/main"
cells = []


def md(en, vi=None):
    text = en.strip()
    if vi:
        text += "\n\n---\n\n🇻🇳 " + vi.strip()
    cells.append(nbf.v4.new_markdown_cell(text))


def code(src, gpu=False):
    cells.append(nbf.v4.new_code_cell(src.strip(), metadata={"tags": ["gpu"]} if gpu else {}))


md(f"""
# Large Language Model Engineering Challenge: plain-English summaries of legal text
### Thử thách LLM Engineering: tóm tắt văn bản pháp lý bằng ngôn ngữ dễ hiểu

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/{REPO}/blob/main/legal_summarization_qlora.ipynb)

**Author / Tác giả:** [Tung Dao](https://github.com/sylvandao) · **Challenge / Đề bài:** [AI Makerspace, LLM Engineering Challenge]({CHALLENGE}) ([original Colab]({CHALLENGE_COLAB}))

Contracts are long and hard to read. This notebook is my solution to AI Makerspace's LLM Engineering Challenge: fine-tune Llama 3.1 8B with QLoRA so it rewrites a contract excerpt as one short, plain sentence, on a single 16 GB GPU. It follows the five tasks of the challenge and adds a fixed test set, baselines and early stopping.

**Deliverable:** the model on the Hugging Face Hub, as an [adapter](https://huggingface.co/0xtungdx/llama381binstruct_summarize_short/tree/d51612f39b2ba8dfc5f7475d736eb15179be8d10) and as a [merged model](https://huggingface.co/0xtungdx/llama381binstruct_summarize_short_merged) (March 2025 run).

**To run it:** in Colab, choose **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. If the GPU cells have no output, this copy has not been through a GPU run yet. The data, baseline and March 2025 results are saved with the notebook.
""", """
Hợp đồng thường dài và khó đọc. Notebook này là lời giải của tôi cho LLM Engineering Challenge của AI Makerspace: tinh chỉnh Llama 3.1 8B bằng QLoRA để viết lại một đoạn hợp đồng thành một câu ngắn, dễ hiểu, chỉ với một GPU 16 GB. Notebook đi theo năm nhiệm vụ của đề bài và bổ sung tập test cố định, các baseline và early stopping.

**Sản phẩm:** mô hình trên Hugging Face Hub, gồm adapter và mô hình đã merge (lần chạy tháng 3/2025, xem liên kết ở trên).

**Cách chạy:** trên Colab, chọn **Runtime → Change runtime type → T4 GPU**, rồi **Runtime → Run all**. Nếu các ô cần GPU chưa có kết quả, nghĩa là bản này chưa được chạy trên GPU. Kết quả phần dữ liệu, baseline và lần chạy tháng 3/2025 đã được lưu sẵn trong notebook.
""")

md(f"""
## How it works / Cách hoạt động

![Annotated solution diagram in English]({RAW}/assets/solution_en.png)

![Sơ đồ giải pháp có chú thích bằng tiếng Việt]({RAW}/assets/solution_vi.png)
""")

md("""
### Overview of PEFT and LoRA

Training all 8 billion weights of this model needs far more memory than one consumer GPU has. **Parameter-efficient fine-tuning (PEFT)** freezes the original weights and trains only a small add-on. **LoRA** is the add-on used here: next to each large weight matrix W it places two thin matrices, B and A, and learns only those. The adapted layer behaves like W + BA. **QLoRA** goes one step further and stores the frozen weights in 4-bit form.
""", """
**Tổng quan về PEFT và LoRA.** Huấn luyện toàn bộ 8 tỷ trọng số cần nhiều bộ nhớ hơn hẳn một GPU phổ thông. **PEFT** đóng băng trọng số gốc và chỉ huấn luyện một phần nhỏ gắn thêm. **LoRA** là phần gắn thêm được dùng ở đây: bên cạnh mỗi ma trận lớn W là hai ma trận mỏng B và A, và chỉ B, A được học. Lớp sau tinh chỉnh hoạt động như W + BA. **QLoRA** đi thêm một bước: lưu phần trọng số đóng băng ở dạng 4-bit.
""")

md("""
### Setting up dependencies

Colab already has most packages. The next cell installs the three it lacks, with pinned versions so the notebook keeps working when the libraries change.
""", """
**Cài đặt thư viện.** Colab đã có hầu hết các gói. Ô tiếp theo cài ba gói còn thiếu, với phiên bản cố định để notebook vẫn chạy khi các thư viện thay đổi.
""")

code("""
import sys

if "google.colab" in sys.modules:
    %pip install -q "trl==1.20.0" "bitsandbytes==0.51.0" "rouge-score==0.1.2"
""")

code("""
import json
import urllib.request

import matplotlib.pyplot as plt
import pandas as pd
from datasets import Dataset, DatasetDict, disable_progress_bars
from rouge_score import rouge_scorer

SEED = 42
disable_progress_bars()  # widget progress bars stop GitHub from displaying saved notebooks
pd.set_option("display.max_colwidth", 160)
""")

md("""
Next, check that a GPU is available and pick the 16-bit format it supports.
""", """
Tiếp theo, kiểm tra GPU và chọn định dạng 16-bit mà GPU hỗ trợ.
""")

code("""
import os

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import huggingface_hub
import torch
import transformers
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback
from trl import SFTConfig, SFTTrainer

assert torch.cuda.is_available(), "No GPU found. In Colab: Runtime > Change runtime type > T4 GPU"

transformers.utils.logging.disable_progress_bar()
huggingface_hub.utils.disable_progress_bars()
transformers.set_seed(SEED)

USE_BF16 = torch.cuda.is_bf16_supported(including_emulation=False)  # False on a T4
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
print(torch.cuda.get_device_name(0), "|", COMPUTE_DTYPE)
""", gpu=True)

md("""
## Task #1: Loading the model

### Overview of quantization

Quantization stores numbers with less precision to save memory. At 16 bits per weight, this 8B model needs about 16 GB before any training starts. At 4 bits, the same weights take roughly a quarter of that.
""", """
**Nhiệm vụ 1: Nạp mô hình. Tổng quan về lượng tử hóa.** Lượng tử hóa lưu các con số với độ chính xác thấp hơn để tiết kiệm bộ nhớ. Với 16 bit cho mỗi trọng số, mô hình 8B này cần khoảng 16 GB ngay cả trước khi huấn luyện. Với 4 bit, cùng số trọng số đó chỉ chiếm khoảng một phần tư.
""")

md("""
### Block-wise 4-bit quantization

Weights are handled in small blocks. Each block keeps one scaling constant, and every weight in it is rounded to the nearest of 16 allowed values. The four settings below control this:

| Setting | What it does |
|---|---|
| `load_in_4bit` | Stores the weights in 4 bits |
| `bnb_4bit_quant_type="nf4"` | Spaces the 16 values to suit weights that follow a bell curve, as most model weights roughly do |
| `bnb_4bit_use_double_quant` | Also compresses the scaling constants, saving about 0.4 bits per weight |
| `bnb_4bit_compute_dtype` | Converts weights back to 16 bits for the actual calculations |
""", """
**Lượng tử hóa 4-bit theo khối.** Trọng số được xử lý theo từng khối nhỏ. Mỗi khối giữ một hằng số tỷ lệ, và mỗi trọng số được làm tròn về giá trị gần nhất trong 16 giá trị cho phép. Bốn thiết lập dưới đây điều khiển quá trình này:

| Thiết lập | Tác dụng |
|---|---|
| `load_in_4bit` | Lưu trọng số bằng 4 bit |
| `bnb_4bit_quant_type="nf4"` | Phân bố 16 giá trị cho phù hợp với trọng số có dạng phân phối chuẩn, đúng với phần lớn trọng số mô hình |
| `bnb_4bit_use_double_quant` | Nén cả các hằng số tỷ lệ, tiết kiệm thêm khoảng 0,4 bit cho mỗi trọng số |
| `bnb_4bit_compute_dtype` | Chuyển trọng số về 16 bit khi tính toán |
""")

code("""
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=COMPUTE_DTYPE,
)
""", gpu=True)

code("""
MODEL_ID = "NousResearch/Meta-Llama-3.1-8B-Instruct"

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    dtype=COMPUTE_DTYPE,
    device_map={"": 0},
)
print(f"Memory footprint: {model.get_memory_footprint() / 1e9:.1f} GB")
""", gpu=True)

md("""
The tokenizer turns text into the numbers the model reads. Two settings are corrected here: padding gets its own token, and the chat template adds the "assistant" header only when asking for a new answer. The template in this model repository always adds it, even after a finished answer, which would teach the model to produce it.
""", """
Tokenizer chuyển văn bản thành các con số mà mô hình đọc được. Có hai thiết lập được sửa ở đây: padding dùng token riêng, và chat template chỉ thêm phần tiêu đề "assistant" khi yêu cầu câu trả lời mới. Template gốc của kho mô hình này luôn thêm phần đó, kể cả sau câu trả lời đã hoàn chỉnh, khiến mô hình học cách sinh ra nó.
""")

code("""
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = "<|finetune_right_pad_id|>"

body, marker, header = tokenizer.chat_template.rpartition("{{ '<|start_header_id|>assistant")
assert marker and "{%" not in header, "The upstream chat template changed; check it before training"
tokenizer.chat_template = body + "{% if add_generation_prompt %}" + marker + header + "{% endif %}"
""", gpu=True)

md("""
### Model architecture

The model is a stack of 32 identical blocks. Each has an attention part (`q_proj`, `k_proj`, `v_proj`, `o_proj`), which decides which words matter to each other, and a feed-forward part (`gate_proj`, `up_proj`, `down_proj`). `Linear4bit` marks the compressed layers, which are the ones LoRA will attach to.
""", """
**Kiến trúc mô hình.** Mô hình gồm 32 khối giống nhau. Mỗi khối có phần attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) xác định các từ liên quan đến nhau thế nào, và phần feed-forward (`gate_proj`, `up_proj`, `down_proj`). `Linear4bit` là các lớp đã được nén, cũng là nơi LoRA sẽ gắn vào.
""")

code("""
print(model)
""", gpu=True)

md("""
## Task #2: Data and data preparation

### Summarization dataset

[Plain English Summarization of Contracts](https://github.com/lauramanor/legal_summarization) (Manor and Li, 2019) pairs contract excerpts with summaries written by people. I use the TL;DRLegal subset, pinned to one commit.
""", """
**Nhiệm vụ 2: Dữ liệu và chuẩn bị dữ liệu. Bộ dữ liệu tóm tắt.** Bộ dữ liệu [Plain English Summarization of Contracts](https://github.com/lauramanor/legal_summarization) (Manor và Li, 2019) ghép các đoạn hợp đồng với bản tóm tắt do con người viết. Tôi dùng phần TL;DRLegal, cố định tại một commit.
""")

code("""
DATA_URL = (
    "https://raw.githubusercontent.com/lauramanor/legal_summarization/"
    "9d203292eb188e13523366490863b0cc14c89017/tldrlegal_v1.json"
)
with urllib.request.urlopen(DATA_URL) as response:
    records = list(json.load(response).values())

df = pd.DataFrame(records)[["doc", "original_text", "reference_summary"]]
df["source_words"] = df["original_text"].str.split().str.len()
df["summary_words"] = df["reference_summary"].str.split().str.len()

print(f"{len(df)} pairs from {df['doc'].nunique()} documents")
df[["source_words", "summary_words"]].describe().loc[["min", "50%", "max"]].astype(int)
""")

code("""
df.groupby("doc").size().sort_values(ascending=False).rename("excerpts").to_frame()
""")

md("""
### Training, validation and test split

My 2025 run used an unseeded split, so nobody (including me) could tell afterwards which excerpts the model had trained on. Fixing the seed makes the test set reproducible.
""", """
**Chia tập train, validation và test.** Lần chạy năm 2025 chia dữ liệu không có seed, nên sau đó không ai (kể cả tôi) biết mô hình đã học những đoạn nào. Cố định seed giúp tập test có thể tái lập.
""")

code("""
full = Dataset.from_pandas(df[["doc", "original_text", "reference_summary"]], preserve_index=False)
first = full.train_test_split(test_size=0.2, seed=SEED)
second = first["test"].train_test_split(test_size=0.5, seed=SEED)
dataset = DatasetDict(train=first["train"], validation=second["train"], test=second["test"])

train_docs = set(dataset["train"]["doc"])
shared = sum(doc in train_docs for doc in dataset["test"]["doc"])
print({name: len(split) for name, split in dataset.items()})
print(f"{shared} of {len(dataset['test'])} test excerpts come from a document that also appears in training")
""")

md("""
The excerpts themselves never overlap, but the source documents do. The test score therefore measures performance on new *clauses*, not on entirely new *contracts*.
""", """
Các đoạn trích không trùng nhau, nhưng tài liệu gốc thì có. Vì vậy điểm test đo khả năng xử lý *điều khoản* mới, chưa phải *hợp đồng* hoàn toàn mới.
""")

md("""
### Instruction templating

Each example becomes a conversation: an instruction, the legal text, and the answer we want. Splitting it into `prompt` and `completion` tells the trainer to compute the loss on the summary only, so the model is not graded on reproducing legal text.
""", """
**Định dạng theo mẫu chỉ dẫn.** Mỗi ví dụ gồm chỉ dẫn, văn bản pháp lý và câu trả lời mong muốn. Tách thành `prompt` và `completion` để loss chỉ được tính trên phần tóm tắt, tức là mô hình không bị chấm điểm việc chép lại văn bản pháp lý.
""")

code("""
SYSTEM_PROMPT = "Please convert the following legal content into a short human-readable summary"


def to_chat(row):
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"[LEGAL_DOC]{row['original_text']}[END_LEGAL_DOC]"},
        ],
        "completion": [{"role": "assistant", "content": row["reference_summary"]}],
    }


chat = dataset.map(to_chat, remove_columns=dataset["train"].column_names)
shortest = min(range(len(chat["train"])), key=lambda i: len(dataset["train"][i]["original_text"]))
print(json.dumps(chat["train"][shortest], indent=2, ensure_ascii=False))
""")

md("""
### A baseline to beat

Before training anything, how well does a trivial rule do? This one copies the opening words of the excerpt, as many as the median training summary has. [ROUGE](https://aclanthology.org/W04-1013/) measures word overlap with the human summary, from 0 (none) to 1 (identical).
""", """
**Một baseline cần vượt qua.** Trước khi huấn luyện, một quy tắc rất đơn giản đạt được bao nhiêu điểm? Quy tắc này chép những từ đầu tiên của đoạn văn, với số từ bằng trung vị độ dài tóm tắt trong tập train. [ROUGE](https://aclanthology.org/W04-1013/) đo mức trùng từ với bản tóm tắt của con người, từ 0 (không trùng) đến 1 (giống hệt).
""")

code("""
METRICS = ["rouge1", "rouge2", "rougeL"]
scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)
references = list(dataset["test"]["reference_summary"])


def evaluate(predictions):
    scores = [scorer.score(ref, pred) for ref, pred in zip(references, predictions, strict=True)]
    row = {m: sum(s[m].fmeasure for s in scores) / len(scores) for m in METRICS}
    row["avg_words"] = sum(len(p.split()) for p in predictions) / len(predictions)
    return row


lead_k = int(pd.Series(dataset["train"]["reference_summary"]).str.split().str.len().median())
lead_predictions = [" ".join(t.split()[:lead_k]) for t in dataset["test"]["original_text"]]

results = {f"Lead-{lead_k} baseline": evaluate(lead_predictions)}
pd.DataFrame(results).T.round(3)
""")

md("""
### The untuned model

Before training, look at one answer next to the human summary, then score the whole test set. Greedy decoding (always take the most likely next word) removes randomness, so any difference after training comes from the training.
""", """
**Mô hình chưa tinh chỉnh.** Trước khi huấn luyện, hãy xem một câu trả lời bên cạnh bản tóm tắt của con người, sau đó chấm điểm toàn bộ tập test. Greedy decoding (luôn chọn từ có xác suất cao nhất) loại bỏ yếu tố ngẫu nhiên, nên khác biệt sau huấn luyện là do huấn luyện mang lại.
""")

code("""
@torch.inference_mode()
def summarize(model, messages, max_new_tokens=128):
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    ).to(model.device)
    output = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=False,
        temperature=None, top_p=None, pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


model.eval()
base_predictions = [summarize(model, messages) for messages in chat["test"]["prompt"]]
print("MODEL:", base_predictions[3])
print()
print("HUMAN:", references[3])
""", gpu=True)

code("""
results["Llama 3.1 8B, untuned"] = evaluate(base_predictions)
pd.DataFrame(results).T.round(3)
""", gpu=True)

md("""
### Required post-processing

Before training, `prepare_model_for_kbit_training` freezes the base model, keeps the sensitive normalization layers in 32-bit for stability, and turns on gradient checkpointing, which trades some speed for a large memory saving.
""", """
**Xử lý bắt buộc trước khi huấn luyện.** `prepare_model_for_kbit_training` đóng băng mô hình gốc, giữ các lớp chuẩn hóa nhạy cảm ở 32-bit để ổn định, và bật gradient checkpointing, đánh đổi một phần tốc độ để tiết kiệm nhiều bộ nhớ.
""")

code("""
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)
""", gpu=True)

md("""
## Task #3: Setting up PEFT LoRA

| Setting | Value | Meaning |
|---|---|---|
| `r` | 16 | Width of the thin matrices. Higher learns more but uses more memory |
| `lora_alpha` | 32 | Strength of the adapter's effect, scaled as alpha / r = 2 |
| `lora_dropout` | 0.1 | Randomly ignores 10% of inputs during training to reduce memorising |
| `target_modules` | `all-linear` | Attach to every linear layer except the output layer |
""", """
**Nhiệm vụ 3: Thiết lập PEFT LoRA.**

| Thiết lập | Giá trị | Ý nghĩa |
|---|---|---|
| `r` | 16 | Độ rộng của hai ma trận mỏng. Lớn hơn thì học được nhiều hơn nhưng tốn bộ nhớ hơn |
| `lora_alpha` | 32 | Mức ảnh hưởng của adapter, với hệ số alpha / r = 2 |
| `lora_dropout` | 0.1 | Bỏ qua ngẫu nhiên 10% đầu vào khi huấn luyện để giảm học thuộc lòng |
| `target_modules` | `all-linear` | Gắn vào mọi lớp tuyến tính, trừ lớp đầu ra |
""")

code("""
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.1,
    bias="none",
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()
""", gpu=True)

md("""
## Task #4: Training the model

### What my March 2025 run showed

I first trained this model on a Colab GPU on 29 March 2025: 500 steps in about 42 minutes. The numbers below come from the [TensorBoard log](https://huggingface.co/0xtungdx/llama381binstruct_summarize_short/tree/main/runs) saved with the model on Hugging Face.
""", """
**Nhiệm vụ 4: Huấn luyện mô hình. Lần chạy tháng 3/2025 cho thấy điều gì.** Tôi huấn luyện mô hình này lần đầu trên GPU của Colab ngày 29/3/2025: 500 bước trong khoảng 42 phút. Số liệu dưới đây lấy từ [nhật ký TensorBoard](https://huggingface.co/0xtungdx/llama381binstruct_summarize_short/tree/main/runs) được lưu cùng mô hình trên Hugging Face.
""")

code(f"""
from pathlib import Path

LOG_FILE = "results/march_2025_training_log.csv"
LOG_URL = "{RAW}/" + LOG_FILE
log = pd.read_csv(LOG_FILE if Path(LOG_FILE).exists() else LOG_URL)


def plot_losses(log, title):
    train = log.dropna(subset=["train_loss"])
    valid = log.dropna(subset=["eval_loss"])
    best = valid.loc[valid["eval_loss"].idxmin()]

    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=130)
    ax.plot(train["step"], train["train_loss"], color="#257de0", lw=2, label="Training loss: seen examples / ví dụ đã thấy")
    ax.plot(valid["step"], valid["eval_loss"], color="#f47230", lw=2, label="Validation loss: unseen examples / ví dụ chưa thấy")
    ax.plot(best["step"], best["eval_loss"], "o", ms=9, color="#f47230", mec="white", mew=2, zorder=5)
    ax.axvline(best["step"], color="#c2c2c2", lw=1, zorder=0)
    ax.annotate(f"Best / tốt nhất: step {{int(best['step'])}}, {{best['eval_loss']:.2f}}",
                (best["step"], 1), xycoords=("data", "axes fraction"), xytext=(6, -12),
                textcoords="offset points", color="#191919", fontsize=10)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color="#191919")
    ax.set_xlabel("Training step / Bước huấn luyện", color="#666666")
    ax.set_ylabel("Loss (lower is better / thấp hơn là tốt hơn)", color="#666666")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.tick_params(colors="#666666", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.62))
    plt.show()
    return best


best = plot_losses(log, "March 2025 run: the model began memorising early")
last = log.dropna(subset=["eval_loss"]).iloc[-1]
print(f"Validation loss: {{best['eval_loss']:.3f}} at step {{int(best['step'])}}, {{last['eval_loss']:.3f}} at step {{int(last['step'])}}")
""")

md("""
**In plain words:** the model kept getting better on the examples it had seen (blue) while getting worse on ones it had not (orange). That is memorising, not learning. The useful training was over after about 10% of the run.

What I changed as a result:

| Problem in the March 2025 version | Fix in this notebook |
|---|---|
| Trained for 500 fixed steps and kept the last, most overfitted weights | Early stopping, then reload the best checkpoint |
| No seed, so the test set could not be reproduced | Fixed seed |
| Quality judged by reading a few random samples | ROUGE on the whole test set, against two baselines |
| The loss also covered the legal text in the prompt | Loss on the summary only |
| A second upload, made after merging, replaced the LoRA adapter on Hugging Face with an empty file | Upload once, before any merge, and check the size first |
""", """
**Nói đơn giản:** mô hình ngày càng tốt trên các ví dụ đã thấy (xanh) nhưng lại kém đi trên các ví dụ chưa thấy (cam). Đó là học thuộc lòng, không phải học thật sự. Phần huấn luyện có ích đã kết thúc sau khoảng 10% quá trình.

Những thay đổi tôi thực hiện sau đó:

| Vấn đề ở phiên bản tháng 3/2025 | Cách sửa trong notebook này |
|---|---|
| Huấn luyện cố định 500 bước và giữ bộ trọng số cuối cùng, vốn bị overfit nặng nhất | Early stopping, sau đó nạp lại checkpoint tốt nhất |
| Không có seed nên không thể tái lập tập test | Cố định seed |
| Đánh giá chất lượng bằng cách đọc vài mẫu ngẫu nhiên | Tính ROUGE trên toàn bộ tập test, so với hai baseline |
| Loss tính cả phần văn bản pháp lý trong prompt | Loss chỉ tính trên phần tóm tắt |
| Lần tải lên thứ hai, thực hiện sau khi merge, đã ghi đè LoRA adapter trên Hugging Face bằng một tệp rỗng | Chỉ tải lên một lần, trước khi merge, và kiểm tra dung lượng trước |
""")

md("""
### Setting up training

The base model stays frozen. Only the small LoRA matrices are updated. Every 10 steps the trainer checks the validation loss, and it stops after two checks in a row without improvement.
""", """
**Thiết lập huấn luyện.** Mô hình gốc được đóng băng, chỉ các ma trận LoRA nhỏ được cập nhật. Cứ 10 bước, trainer kiểm tra validation loss một lần và dừng lại nếu hai lần liên tiếp không cải thiện.
""")

code("""
args = SFTConfig(
    output_dir="legal-summary-lora",
    num_train_epochs=5,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    warmup_steps=5,
    max_length=2048,
    bf16=USE_BF16,
    fp16=not USE_BF16,
    logging_steps=5,
    eval_strategy="steps",
    eval_steps=10,
    save_strategy="steps",
    save_steps=10,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    seed=SEED,
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=chat["train"],
    eval_dataset=chat["validation"],
    args=args,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)
""", gpu=True)

code("""
trainer.train()
""", gpu=True)

code("""
history = pd.DataFrame(trainer.state.log_history)
new_log = history.rename(columns={"loss": "train_loss"})[["step", "train_loss", "eval_loss"]]
best = plot_losses(new_log, "New run: stop at the best checkpoint")
""", gpu=True)

md("""
## Task #5: Share your model

The adapter is saved locally, and its size is checked to catch the empty-file problem from 2025. To upload it, add a write token named `HF_TOKEN` under Colab **Secrets** (key icon) and set `HF_REPO`.

The original challenge also merges the adapter into the 4-bit model. I skip that step because merging into 4-bit weights adds rounding errors, and the adapter plus the public base model is enough to reproduce the result.
""", """
**Nhiệm vụ 5: Chia sẻ mô hình.** Adapter được lưu cục bộ và kiểm tra dung lượng để tránh lỗi tệp rỗng như năm 2025. Để tải lên, thêm token có quyền ghi với tên `HF_TOKEN` trong mục **Secrets** của Colab (biểu tượng chìa khóa) và điền `HF_REPO`.

Đề bài gốc còn merge adapter vào mô hình 4-bit. Tôi bỏ qua bước này vì merge vào trọng số 4-bit gây thêm sai số làm tròn, và chỉ cần adapter cùng mô hình gốc công khai là đủ để tái lập kết quả.
""")

code("""
HF_REPO = ""  # for example "your-username/llama31-legal-summary-lora"

trainer.save_model("legal-summary-lora/best")
size_mb = os.path.getsize("legal-summary-lora/best/adapter_model.safetensors") / 1e6
assert size_mb > 1, "The adapter file is empty"
print(f"Adapter saved: {size_mb:.0f} MB")

if HF_REPO:
    from google.colab import userdata

    tuned.push_to_hub(HF_REPO, token=userdata.get("HF_TOKEN"))
    tokenizer.push_to_hub(HF_REPO, token=userdata.get("HF_TOKEN"))
""", gpu=True)

md("""
### Compare outputs

The same test excerpts, the same decoding, three systems. With only 9 test excerpts, small differences are noise, so read the samples below as well as the averages.
""", """
**So sánh kết quả.** Cùng các đoạn test, cùng cách sinh văn bản, ba hệ thống. Tập test chỉ có 9 đoạn nên khác biệt nhỏ có thể chỉ là nhiễu. Hãy đọc cả các ví dụ bên dưới, không chỉ điểm trung bình.
""")

code("""
tuned = trainer.model
tuned.eval()
tuned.config.use_cache = True

tuned_predictions = [summarize(tuned, messages) for messages in chat["test"]["prompt"]]
results["Llama 3.1 8B + LoRA"] = evaluate(tuned_predictions)
pd.DataFrame(results).T.round(3)
""", gpu=True)

code("""
from IPython.display import HTML, display

samples = pd.DataFrame({
    "Human summary": references,
    "Untuned model": base_predictions,
    "Fine-tuned model": tuned_predictions,
})
with pd.option_context("display.max_colwidth", None):
    display(HTML(samples.to_html(index=False)))
""", gpu=True)

md(f"""
## Limits and credits

- **Not legal advice.** A short summary can leave out conditions that matter.
- **Small data.** 85 pairs from 9 documents, all in English and all consumer terms of service or licences. Results may not carry over to other contracts.
- **Some labels are noisy.** Two human summaries hold no real content. One of them, "hi.", is in the test set, so even a perfect system cannot reach a perfect score.
- **ROUGE counts shared words, not correctness.** A serious evaluation would add human review for missing or wrong obligations.
- **Next steps:** hold out whole documents for testing, add the TOS;DR subset of the same dataset, and have people rate faithfulness.

This project is based on AI Makerspace's [LLM Engineering Challenge]({CHALLENGE}) ([original Colab]({CHALLENGE_COLAB})). The five-task structure, base model, prompt and LoRA settings come from that challenge. Data: Manor and Li (2019), Apache-2.0. Method: [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314).
""", f"""
**Giới hạn và ghi nhận nguồn**

- **Không phải tư vấn pháp lý.** Bản tóm tắt ngắn có thể bỏ sót điều kiện quan trọng.
- **Dữ liệu nhỏ.** 85 cặp từ 9 tài liệu, đều bằng tiếng Anh và đều là điều khoản dịch vụ hoặc giấy phép cho người dùng. Kết quả có thể không áp dụng được cho loại hợp đồng khác.
- **Một số nhãn bị nhiễu.** Hai bản tóm tắt của con người không có nội dung thực. Một trong số đó, "hi.", nằm trong tập test, nên ngay cả hệ thống hoàn hảo cũng không thể đạt điểm tối đa.
- **ROUGE đếm từ trùng nhau, không đo tính đúng đắn.** Đánh giá nghiêm túc cần con người kiểm tra các nghĩa vụ bị thiếu hoặc sai.
- **Bước tiếp theo:** tách riêng nguyên tài liệu để kiểm tra, bổ sung phần TOS;DR của cùng bộ dữ liệu, và nhờ người chấm độ trung thực của bản tóm tắt.

Dự án dựa trên [LLM Engineering Challenge]({CHALLENGE}) của AI Makerspace ([Colab gốc]({CHALLENGE_COLAB})). Cấu trúc năm nhiệm vụ, mô hình gốc, prompt và cấu hình LoRA lấy từ đề bài đó. Dữ liệu: Manor và Li (2019), Apache-2.0. Phương pháp: [LoRA](https://arxiv.org/abs/2106.09685), [QLoRA](https://arxiv.org/abs/2305.14314).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"},
})
for i, cell in enumerate(nb.cells):
    cell["id"] = f"cell-{i:02d}"
nbf.validate(nb)
nbf.write(nb, ROOT / "legal_summarization_qlora.ipynb")
print("wrote", len(cells), "cells")
