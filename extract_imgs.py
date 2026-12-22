import pymupdf, os

doc = pymupdf.open('paper/mjp review 1.pdf')
os.makedirs('extracted_images', exist_ok=True)

img_hashes = set()
for pno in range(len(doc)):
    page = doc[pno]
    for img_idx, img in enumerate(page.get_images()):
        xref = img[0]
        base_img = doc.extract_image(xref)
        image_bytes = base_img['image']
        image_ext = base_img['ext']
        h = len(image_bytes)
        if h not in img_hashes:
            img_hashes.add(h)
            fname = f'extracted_images/p{pno+1}_img{img_idx}_{xref}.{image_ext}'
            with open(fname, 'wb') as f:
                f.write(image_bytes)
            print(f'Saved {fname}, size: {len(image_bytes)}, {base_img.get("width")}x{base_img.get("height")}')
