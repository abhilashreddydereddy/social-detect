import pymupdf, os

doc = pymupdf.open('paper/Research Paper Writing.pptx')
os.makedirs('extracted_pptx_images', exist_ok=True)

for pno in range(len(doc)):
    page = doc[pno]
    for img_idx, img in enumerate(page.get_images()):
        xref = img[0]
        base_img = doc.extract_image(xref)
        image_bytes = base_img['image']
        image_ext = base_img['ext']
        fname = f'extracted_pptx_images/slide{pno+1}_img{img_idx}_{xref}.{image_ext}'
        with open(fname, 'wb') as f:
            f.write(image_bytes)
        print(f'Slide {pno+1}: {fname}, {base_img.get("width")}x{base_img.get("height")}')
