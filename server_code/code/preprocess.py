"""Paper C.1: native-resolution five crops; upscale only when short side <448."""
from PIL import Image

def five_crops(image, size=448):
    image = image.convert('RGB')
    w, h = image.size
    if min(w, h) < size:
        # Integer rounding is an explicit independent-reproduction choice.
        scale = size / min(w, h)
        image = image.resize((max(size, round(w*scale)), max(size, round(h*scale))),
                             Image.Resampling.BICUBIC)
        w, h = image.size
    xy = [(round((w-size)/2), round((h-size)/2)), (0, 0), (w-size, 0),
          (0, h-size), (w-size, h-size)]
    return [image.crop((x, y, x+size, y+size)) for x, y in xy]
