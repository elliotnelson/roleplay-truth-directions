"""App. crosslayer-cossim figure: the Qwen axis-drift heatmap stacked over the
Llama one, each under a model-name band (as made for the paper).

    python scripts/paper/stack_heatmaps.py <qwen_axis_drift.png> <llama_axis_drift.png> <out.png>
"""
import sys

from PIL import Image, ImageDraw, ImageFont

BAND = 70


def flat(path):
    im = Image.open(path)
    if im.mode in ("RGBA", "LA"):
        bg = Image.new("RGB", im.size, "white")
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def font(size):
    for name in ("Helvetica.ttc", "Helvetica", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def banded(im, label):
    out = Image.new("RGB", (im.width, im.height + BAND), "white")
    out.paste(im, (0, BAND))
    d = ImageDraw.Draw(out)
    f = font(40)
    w = d.textlength(label, font=f)
    d.text(((im.width - w) / 2, (BAND - 40) / 2), label, fill="black", font=f)
    return out


qwen_path, llama_path, out_path = sys.argv[1:4]
qwen = flat(qwen_path)
llama = flat(llama_path)
llama = llama.resize((qwen.width, round(llama.height * qwen.width / llama.width)), Image.LANCZOS)
top, bottom = banded(qwen, "Qwen3-32B"), banded(llama, "Llama-3.3-70B-Instruct")
out = Image.new("RGB", (qwen.width, top.height + bottom.height), "white")
out.paste(top, (0, 0))
out.paste(bottom, (0, top.height))
out.save(out_path)
print(out_path)
