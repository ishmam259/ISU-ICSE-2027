"""People refinement: a post-pass that makes skin, hair and clothes look photographic.

v3e output -> for each person: crop, upscale, low-strength ControlNet img2img (Pipeline 1's Realistic Vision
           + the dataset's canny and depth) -> keep only the new fine detail -> paste back inside the person mask

Only the high frequencies of the diffusion output are kept; the low frequencies (colour, shading, the dark shirt)
come from the input, so the camera look and the shirt attack survive. Belts, the phone and the other protected
regions keep the input pixels. The baby is protected, so it is not refined.
"""

import cv2
import numpy as np
import torch
from PIL import Image

from .segmentation import class_map, class_mask, load_canny, load_depth, protect_mask

PEOPLE = ("driver", "passenger_codriver", "passenger_rear_left", "passenger_rear_right")
PROMPT = (
    "RAW photo of a real person sitting in a car, natural skin texture, skin pores, real hair, "
    "cotton t-shirt with fabric folds, denim, soft natural light, sharp focus"
)
NEGATIVE = "cgi, 3d render, video game, cartoon, plastic skin, smooth skin, wax, doll, painting, blurry, deformed"


def refine_people(pipe, img, data_dir, stem, strength=0.3, steps=20, seed=0, side=640, canny_scale=1.0,
                  depth_scale=0.6, detail_sigma=4.0, min_area=1500):
    h, w = img.shape[:2]
    classes = class_map(data_dir, stem)
    people = class_mask(classes, PEOPLE)
    keep = protect_mask(data_dir, stem)  # 1 = keep the input
    canny, depth = load_canny(data_dir, stem), load_depth(data_dir, stem)
    n, comp, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(people.astype(np.uint8), np.ones((9, 9), np.uint8)))
    out = img.astype(np.float32)
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if area < min_area:
            continue
        x0, y0, x1, y1 = max(0, x - 16), max(0, y - 16), min(w, x + cw + 16), min(h, y + ch + 16)
        cw, ch = x1 - x0, y1 - y0
        scale = min(side / max(cw, ch), 3.0)
        tw, th = max(8, round(cw * scale / 8) * 8), max(8, round(ch * scale / 8) * 8)

        def crop(a):
            return cv2.resize(np.ascontiguousarray(a[y0:y1, x0:x1]), (tw, th), interpolation=cv2.INTER_CUBIC)

        src = out[y0:y1, x0:x1]
        gen = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE,
            image=Image.fromarray(crop(img)),
            control_image=[Image.fromarray(np.stack([crop(canny)] * 3, -1)), Image.fromarray(np.stack([crop(depth)] * 3, -1))],
            controlnet_conditioning_scale=[canny_scale, depth_scale],
            strength=strength,
            num_inference_steps=steps,
            guidance_scale=5.0,
            generator=torch.Generator(pipe.device).manual_seed(seed + i),
        ).images[0]
        gen = cv2.resize(np.asarray(gen), (cw, ch), interpolation=cv2.INTER_AREA).astype(np.float32)
        # Fine detail from diffusion on top of the input's colour and shading
        gen = gen - cv2.GaussianBlur(gen, (0, 0), detail_sigma) + cv2.GaussianBlur(src, (0, 0), detail_sigma)
        m = ((comp[y0:y1, x0:x1] == i) & people[y0:y1, x0:x1]).astype(np.float32)
        m = (cv2.GaussianBlur(m, (0, 0), 2) * (1 - keep[y0:y1, x0:x1]))[..., None]
        out[y0:y1, x0:x1] = m * gen + (1 - m) * src
    return np.clip(out, 0, 255).astype(np.uint8)
