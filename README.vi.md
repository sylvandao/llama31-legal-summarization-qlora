# Tóm tắt văn bản pháp lý bằng ngôn ngữ dễ hiểu với Llama 3.1 8B và QLoRA

[English](README.md) | **Tiếng Việt**

[![Mở trong Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sylvandao/llama31-legal-summarization-qlora/blob/main/legal_summarization_qlora.ipynb)

Dự án này tinh chỉnh một mô hình ngôn ngữ 8 tỷ tham số để viết lại một đoạn hợp đồng thành một câu ngắn, dễ hiểu, chỉ với một GPU 16 GB.

![Sơ đồ có chú thích gồm năm bước: thu thập ví dụ, nén mô hình, gắn thêm lớp nhỏ, luyện tập rồi dừng, kiểm tra văn bản mới](assets/solution_vi.png)

## Kết quả hiện tại

**Lần chạy tháng 3/2025.** Tôi huấn luyện 500 bước trên GPU của Colab trong khoảng 42 phút. Số liệu lấy từ [nhật ký huấn luyện](results/march_2025_training_log.csv) được lưu cùng mô hình.

| | Bước 50 | Bước 500 |
|---|---|---|
| Training loss | 1,106 | 0,007 |
| Validation loss (thấp hơn là tốt hơn) | **1,463** | 2,387 |

Mô hình đạt mức tốt nhất sau khoảng 10% quá trình. Sau đó nó học thuộc lòng 68 ví dụ huấn luyện và kém dần trên văn bản chưa từng thấy.

**Phiên bản đã sửa.** Notebook hiện dừng ở checkpoint tốt nhất, dùng seed cố định, chỉ tính loss trên phần tóm tắt và chấm điểm ROUGE so với hai baseline. Tôi đã kiểm thử toàn bộ mã nguồn bằng một mô hình thay thế rất nhỏ. Lần chạy đầy đủ với mô hình 8B trên GPU chưa được thực hiện, nên phiên bản này chưa có điểm số.

Điểm cần vượt qua là baseline đơn giản nhất, chép 16 từ đầu tiên của mỗi đoạn:

| Hệ thống | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---|---|---|
| Chép 16 từ đầu tiên | 0,162 | 0,035 | 0,129 |

## Cách chạy

1. Mở notebook bằng nút Colab ở trên.
2. Chọn **Runtime → Change runtime type → T4 GPU**.
3. Chọn **Runtime → Run all**. Không cần token Hugging Face.

Phần 1 của notebook (dữ liệu, prompt, baseline, phân tích lần chạy tháng 3/2025) chạy được mà không cần GPU.

## Mô hình tháng 3/2025

Trọng số được lưu trên Hugging Face. Phiên bản mới nhất của [kho adapter](https://huggingface.co/0xtungdx/llama381binstruct_summarize_short) chứa một tệp adapter rỗng, vì lần tải lên thứ hai sau khi merge đã ghi đè tệp cũ. Adapter đã huấn luyện vẫn còn ở một revision trước đó:

```python
from peft import PeftModel

model = PeftModel.from_pretrained(
    base_model,  # NousResearch/Meta-Llama-3.1-8B-Instruct
    "0xtungdx/llama381binstruct_summarize_short",
    revision="d51612f39b2ba8dfc5f7475d736eb15179be8d10",
)
```

## Nội dung kho mã nguồn

| Đường dẫn | Nội dung |
|---|---|
| [legal_summarization_qlora.ipynb](legal_summarization_qlora.ipynb) | Toàn bộ dự án, giải thích bằng tiếng Anh và tiếng Việt |
| [results/](results/) | Giá trị loss của lần chạy tháng 3/2025 |
| [assets/](assets/) | Sơ đồ giải pháp bằng hai ngôn ngữ |
| [scripts/](scripts/) | Mã tạo sơ đồ và notebook |

## Giới hạn

- Đây không phải tư vấn pháp lý. Bản tóm tắt ngắn có thể bỏ sót điều kiện quan trọng.
- Dữ liệu nhỏ: 85 cặp từ 9 tài liệu, chỉ có 9 đoạn để kiểm tra. Mọi đoạn kiểm tra đều đến từ tài liệu cũng xuất hiện trong tập huấn luyện, nên điểm số phản ánh điều khoản mới, không phải hợp đồng mới.
- ROUGE đếm số từ trùng nhau, không kiểm tra tính chính xác về mặt pháp lý.

## Ghi nhận nguồn

Dự án bắt đầu từ bài thử thách fine-tuning trong khóa [LLM Engineering: Foundations to SLMs](https://github.com/AI-Maker-Space/LLM-Engineering-Foundations-to-SLMs-Open-Source/tree/main/07_Fine-tuning) của AI Makerspace, nơi đưa ra đề bài, mô hình gốc, prompt và cấu hình LoRA. Dữ liệu là [Plain English Summarization of Contracts](https://github.com/lauramanor/legal_summarization) (Manor và Li, 2019, Apache-2.0). Mô hình gốc tuân theo Llama 3.1 Community License.
