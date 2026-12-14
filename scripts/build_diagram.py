"""Render the annotated solution diagram (EN + VI) to assets/*.png with headless Chrome.

Usage: python scripts/build_diagram.py [path-to-chrome]
"""
import html, pathlib, subprocess, sys, tempfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHROME = sys.argv[1] if len(sys.argv) > 1 else "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

T = {
 "en": dict(
  title="Teaching an AI model to turn legal text into one plain sentence",
  sub="The five tasks of the LLM Engineering Challenge. Top row: the idea. Bottom row: the engineering.",
  plain="In plain words", tech="Under the hood",
  steps=[
   ("Load a compact model", "Store a very large model in a compact form so it fits on one modest graphics card.",
    ["Llama 3.1 8B Instruct", "4-bit NF4 with double quantization", "Calculations still run in 16-bit"]),
   ("Collect examples", "85 contract excerpts, each paired with a short summary written by a person.",
    ["TL;DRLegal dataset, 9 contracts", "68 train / 8 validation / 9 test", "Fixed seed, Llama 3.1 chat format"]),
   ("Add a small layer", "Leave the original model untouched. Attach a small set of new, adjustable numbers.",
    ["LoRA, rank 16, alpha 32", "41.9M trainable weights", "About 0.5% of the 8B model"]),
   ("Practise, then stop", "Let it learn from the examples, and stop once it starts memorising them.",
    ["Supervised fine-tuning (TRL)", "Learning rate 2e-4", "Early stopping on validation loss"]),
   ("Share, then compare", "Publish the result, then compare its summaries with human ones on unseen excerpts.",
    ["LoRA adapter on Hugging Face Hub", "ROUGE-1 / 2 / L on the test set", "Versus untuned model and baseline"]),
  ],
  zoom="Task 3 up close: why this is affordable",
  w="Original weights", wn="4096 × 4096", wf="frozen, never changes", a="B", b="A", an="4096 × 16", bn="16 × 4096",
  lf="the only part that learns", out="Adapted layer",
  zoomcap="For this layer, the model learns 131 thousand numbers instead of 16.8 million. That is 128 times fewer. (Not drawn to scale.)",
  ex="What goes in, what should come out", exin="Legal text (input)", exout="Human-written summary (the target)",
  i="“if you are going to make something available on or through our game it must not be offensive to people or illegal it must be honest and it must be your own creation …”",
  o="“things you make available on or through the game must not be offensive to people or illegal.”"),
 "vi": dict(
  title="Dạy mô hình AI tóm tắt văn bản pháp lý thành một câu dễ hiểu",
  sub="Năm nhiệm vụ của LLM Engineering Challenge. Hàng trên: ý tưởng. Hàng dưới: kỹ thuật.",
  plain="Nói đơn giản", tech="Phần kỹ thuật",
  steps=[
   ("Nạp mô hình đã nén", "Lưu một mô hình rất lớn ở dạng gọn hơn để chạy được trên một GPU phổ thông.",
    ["Llama 3.1 8B Instruct", "NF4 4-bit, lượng tử hóa kép", "Phép tính vẫn chạy ở 16-bit"]),
   ("Thu thập ví dụ", "85 đoạn hợp đồng, mỗi đoạn đi kèm một bản tóm tắt ngắn do con người viết.",
    ["Bộ dữ liệu TL;DRLegal, 9 hợp đồng", "68 train / 8 validation / 9 test", "Seed cố định, định dạng chat Llama 3.1"]),
   ("Gắn thêm lớp nhỏ", "Giữ nguyên mô hình gốc. Chỉ gắn thêm một nhóm nhỏ các con số có thể điều chỉnh.",
    ["LoRA, rank 16, alpha 32", "41,9 triệu trọng số được huấn luyện", "Khoảng 0,5% của mô hình 8B"]),
   ("Luyện tập rồi dừng", "Cho mô hình học từ ví dụ và dừng lại khi nó bắt đầu học thuộc lòng.",
    ["Supervised fine-tuning (TRL)", "Learning rate 2e-4", "Early stopping theo validation loss"]),
   ("Chia sẻ rồi so sánh", "Công bố mô hình, rồi so với bản tóm tắt của con người trên các đoạn chưa từng thấy.",
    ["LoRA adapter trên Hugging Face Hub", "ROUGE-1 / 2 / L trên tập test", "So với mô hình gốc và baseline"]),
  ],
  zoom="Phóng to nhiệm vụ 3: vì sao cách này tiết kiệm",
  w="Trọng số gốc", wn="4096 × 4096", wf="đóng băng", a="B", b="A", an="4096 × 16", bn="16 × 4096",
  lf="phần duy nhất được học", out="Lớp đã tinh chỉnh",
  zoomcap="Với lớp này, mô hình chỉ học 131 nghìn con số thay vì 16,8 triệu, tức là ít hơn 128 lần. (Hình minh họa không theo tỷ lệ.)",
  ex="Đầu vào và kết quả mong muốn", exin="Văn bản pháp lý (đầu vào)", exout="Tóm tắt do con người viết (mục tiêu)",
  i="“if you are going to make something available on or through our game it must not be offensive to people or illegal it must be honest and it must be your own creation …”",
  o="“things you make available on or through the game must not be offensive to people or illegal.” Nghĩa là: nội dung bạn đăng trong game không được xúc phạm người khác hoặc trái pháp luật."),
}

CSS = """
*{box-sizing:border-box;margin:0}body{width:1600px;height:1100px;background:#fff;color:#191919;font:20px/1.4 'Helvetica Neue',Arial,sans-serif;padding:44px 48px}
h1{font-size:38px;line-height:1.2;letter-spacing:-.4px}.sub{color:#666;font-size:22px;margin:8px 0 28px}
.grid{display:grid;grid-template-columns:repeat(5,1fr);column-gap:26px}
.n{position:relative;height:40px;margin-bottom:12px}.n b{display:inline-block;width:40px;height:40px;border-radius:50%;background:#257de0;color:#fff;text-align:center;line-height:40px;font-size:21px}
.n:after{content:'';position:absolute;left:52px;right:-14px;top:19px;height:2px;background:#c2c2c2}.n:before{content:'';position:absolute;right:-16px;top:14px;border:6px solid transparent;border-left:10px solid #c2c2c2;border-right:0}
.n.last:after,.n.last:before{display:none}
h3{font-size:23px;line-height:1.25;margin-bottom:12px;min-height:0}
.lab{grid-column:1/-1;font-size:17px;font-weight:700;color:#666;margin:0 0 8px}
.p{background:#eaf3fe;border-radius:10px;padding:16px;min-height:158px;margin-bottom:20px}
.t{border:1.5px solid #c2c2c2;border-radius:10px;padding:14px 16px;font-size:17.5px;min-height:168px;color:#333}.t div+div{margin-top:8px}
.low{display:grid;grid-template-columns:1.15fr 1fr;gap:44px;margin-top:30px;border-top:1px solid #e7e7e7;padding-top:24px}
h2{font-size:24px;margin-bottom:16px}.cap{font-size:18.5px;color:#333;margin-top:14px}
.ex b{font-size:17px;color:#666;display:block;margin-bottom:6px}.ex div{border-radius:10px;padding:14px 16px;font-size:18.5px}.ex .i{border:1.5px solid #c2c2c2;margin-bottom:16px}.ex .o{background:#eaf3fe}
svg text{font-family:'Helvetica Neue',Arial,sans-serif}
"""

def page(lang):
    t = {k: (html.escape(v) if isinstance(v, str) else v) for k, v in T[lang].items()}
    e = html.escape
    S = t["steps"]
    heads = "".join(f"<div><div class='n{' last' if i==4 else ''}'><b>{i+1}</b></div><h3>{e(s[0])}</h3></div>" for i, s in enumerate(S))
    plain = "".join(f"<div class='p'>{e(s[1])}</div>" for s in S)
    tech = "".join("<div class='t'>" + "".join(f"<div>{e(x)}</div>" for x in s[2]) + "</div>" for s in S)
    svg = f"""<svg width="790" height="196" viewBox="0 0 790 196" font-size="17" fill="#191919" text-anchor="middle">
<rect x="20" y="4" width="136" height="136" rx="6" fill="#e7e7e7"/><text x="88" y="67" font-weight="700" font-size="20">W</text><text x="88" y="92">{t['wn']}</text>
<text x="88" y="163" font-weight="700">{t['w']}</text><text x="88" y="186" fill="#666" font-size="16">{t['wf']}</text>
<text x="212" y="82" font-size="34">+</text>
<rect x="282" y="4" width="16" height="136" rx="4" fill="#257de0"/><text x="290" y="163" font-weight="700">{t['a']}</text><text x="290" y="186" font-size="16">{t['an']}</text>
<text x="350" y="82" font-size="28">×</text>
<rect x="392" y="64" width="136" height="16" rx="4" fill="#257de0"/><text x="460" y="106" font-weight="700">{t['b']}</text><text x="460" y="129" font-size="16">{t['bn']}</text>
<text x="436" y="34" fill="#1757ac" font-weight="700">{t['lf']}</text>
<text x="584" y="82" font-size="34">=</text>
<rect x="636" y="4" width="136" height="136" rx="6" fill="#e7e7e7" stroke="#257de0" stroke-width="5"/><text x="704" y="79" font-weight="700" font-size="20">W + BA</text>
<text x="704" y="163" font-weight="700">{t['out']}</text></svg>"""
    return f"""<!DOCTYPE html><html lang="{lang}"><meta charset="utf-8"><style>{CSS}</style><body>
<h1>{t['title']}</h1><p class="sub">{t['sub']}</p>
<div class="grid">{heads}<div class="lab">{t['plain']}</div>{plain}<div class="lab">{t['tech']}</div>{tech}</div>
<div class="low"><div><h2>{t['zoom']}</h2>{svg}<p class="cap">{t['zoomcap']}</p></div>
<div class="ex"><h2>{t['ex']}</h2><b>{t['exin']}</b><div class="i">{t['i']}</div><b>{t['exout']}</b><div class="o">{t['o']}</div></div></div></body></html>"""

for lang in T:
    with tempfile.TemporaryDirectory() as d:
        src = pathlib.Path(d) / "d.html"; src.write_text(page(lang), encoding="utf-8")
        subprocess.run([CHROME, "--headless=new", f"--user-data-dir={d}/p", "--hide-scrollbars", "--force-device-scale-factor=2",
                        "--window-size=1600,1100", f"--screenshot={ROOT}/assets/solution_{lang}.png", src.as_uri()], check=True, capture_output=True, timeout=90)
    print("wrote", f"assets/solution_{lang}.png")
