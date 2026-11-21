"""Render the photograph and the three distinct default-budget reconstructions."""
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
primary = HERE / 'pilot/no-lora-512'
deployed = HERE / 'pilot/native-512'
panels = [(primary, None, 'A   NASA photograph'),
          (primary, 'krea', 'A1   Krea, no adapters'),
          (deployed, 'krea', 'A1   Krea, default adapters'),
          (primary, 'qwen', 'A2   Qwen')]
side = 384
output = Image.new('RGB', (len(panels) * side, side + 66), 'white')
draw = ImageDraw.Draw(output)
for i, (folder, model, title) in enumerate(panels):
    draw.text((side * i + 7, 4), title, fill='black', font=ImageFont.load_default(size=20))
    if model:
        with (folder / 'scores.csv').open() as handle:
            row = next(r for r in csv.DictReader(handle) if
                       (r['source'], r['receiver'], r['arm']) == ('photo', model, 'Own inversion'))
        caption = f"{float(row['psnr_to_A']):.2f} dB  |  LPIPS {float(row['lpips_to_A']):.3f}"
        stem = f'photo-{model}-own'
    else:
        caption = 'Eileen Collins, 512 by 512'
        stem = 'photo'
    draw.text((side * i + 7, 34), caption, fill='#444444', font=ImageFont.load_default(size=16))
    with Image.open(folder / (stem + '.png')) as img:
        output.paste(img.convert('RGB').resize((side, side), Image.Resampling.LANCZOS), (side * i, 66))
output.save(HERE / 'portrait-comparison.png')
