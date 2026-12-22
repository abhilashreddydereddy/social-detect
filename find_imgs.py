import os
from PIL import Image

for root, dirs, files in os.walk('.'):
    if '.venv' in root or '.git' in root or 'node_modules' in root:
        continue
    for f in files:
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            p = os.path.join(root, f)
            try:
                im = Image.open(p)
                print(f"{p}: format={im.format}, size={im.size}")
            except Exception as e:
                print(f"{p}: error {e}")
