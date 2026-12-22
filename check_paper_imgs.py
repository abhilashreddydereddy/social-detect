import os
from PIL import Image

for f in os.listdir('paper'):
    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
        p = os.path.join('paper', f)
        im = Image.open(p)
        print(f, im.size)
for f in os.listdir('paper/figures'):
    p = os.path.join('paper/figures', f)
    im = Image.open(p)
    print("figures/" + f, im.size)
