import os
from PIL import Image

media_dir = 'extracted_pptx_media/ppt/media'
for f in sorted(os.listdir(media_dir)):
    p = os.path.join(media_dir, f)
    im = Image.open(p)
    print(f"{f}: size={im.size}, mode={im.mode}")
