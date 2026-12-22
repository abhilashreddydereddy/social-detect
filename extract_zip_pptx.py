import zipfile, os

with zipfile.ZipFile('paper/Research Paper Writing.pptx', 'r') as z:
    for name in z.namelist():
        if name.startswith('ppt/media/'):
            print(name)
            os.makedirs('extracted_pptx_media', exist_ok=True)
            z.extract(name, 'extracted_pptx_media')
