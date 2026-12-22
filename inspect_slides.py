import zipfile, xml.etree.ElementTree as ET

with zipfile.ZipFile('paper/Research Paper Writing.pptx', 'r') as z:
    for name in z.namelist():
        if name.startswith('ppt/slides/slide') and name.endswith('.xml'):
            tree = ET.fromstring(z.read(name))
            texts = [node.text for node in tree.iter() if node.text]
            full_text = " ".join(texts)
            print(f"=== {name} ===")
            print(full_text[:200])
