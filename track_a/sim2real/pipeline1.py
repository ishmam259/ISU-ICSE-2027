"""Pipeline 1: pretrained, structure-locked diffusion (no training).

synthetic -> [input attacks] -> ControlNet img2img (canny + depth from the dataset)
          -> restore protected regions -> [output attacks] -> camera model (Stage 0)

Base model: Realistic Vision 5.1 (an SD 1.5 photoreal checkpoint) with the sd-vae-ft-mse VAE.
The dataset's canny and depth maps condition two ControlNets and the denoise strength is
low, so the layout cannot drift. Label-critical regions (belts, baby seat, phone, bottle,
can, ...) are copied back from the synthetic input after diffusion.
"""

import cv2
import numpy as np
import torch
from PIL import Image

from .attacks import INPUT_ATTACKS, OUTPUT_ATTACKS, UNPROTECT
from .camera_model import apply_camera
from .data import load_sim
from .segmentation import class_map, class_mask, load_canny, load_depth, protect_mask

BASE_MODEL = "SG161222/Realistic_Vision_V5.1_noVAE"
VAE = "stabilityai/sd-vae-ft-mse"
CONTROLNETS = ("lllyasviel/control_v11p_sd15_canny", "lllyasviel/control_v11f1p_sd15_depth")
PROMPT = (
    "RAW photo from an interior car camera, wide-angle fisheye lens, real person, "
    "natural skin texture, cotton clothing, leather and fabric car seats, "
    "realistic lighting, high detail"
)
NEGATIVE = "cgi, 3d render, video game, cartoon, plastic skin, smooth skin, painting, blurry, deformed"


def load_sd_pipeline(device="cuda"):
    from diffusers import (
        AutoencoderKL,
        ControlNetModel,
        StableDiffusionControlNetImg2ImgPipeline,
        UniPCMultistepScheduler,
    )

    controlnets = [ControlNetModel.from_pretrained(m, torch_dtype=torch.float16) for m in CONTROLNETS]
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        BASE_MODEL,
        controlnet=controlnets,
        vae=AutoencoderKL.from_pretrained(VAE, torch_dtype=torch.float16),
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def pipeline1(sd_pipe, camera, data_dir, stem, strength=0.35, canny_scale=0.8, depth_scale=0.5,
              steps=20, seed=0, protect_max_area=0.025, use_camera=True, attacks=()):
    classes = class_map(data_dir, stem)
    sim = load_sim(data_dir, stem)
    for name in attacks:
        if name in INPUT_ATTACKS:
            sim = INPUT_ATTACKS[name](sim, classes)
    h, w = sim.shape[:2]
    pad = (-h) % 8  # SD needs multiples of 8: 540 -> 544

    def prep(img):
        return Image.fromarray(np.pad(img, ((0, pad), (0, 0)) + ((0, 0),) * (img.ndim - 2), mode="edge"))

    canny = np.stack([load_canny(data_dir, stem)] * 3, -1)
    depth = np.stack([load_depth(data_dir, stem)] * 3, -1)
    out = sd_pipe(
        prompt=PROMPT,
        negative_prompt=NEGATIVE,
        image=prep(sim),
        control_image=[prep(canny), prep(depth)],
        controlnet_conditioning_scale=[canny_scale, depth_scale],
        strength=strength,
        num_inference_steps=steps,
        guidance_scale=5.0,
        generator=torch.Generator(sd_pipe.device).manual_seed(seed),
    ).images[0]
    gen = np.asarray(out)[:h, :w].astype(np.float32)

    # Protected regions come back from the (possibly attacked) synthetic input
    m = protect_mask(data_dir, stem, classes, max_area=protect_max_area)
    free = [c for name in attacks for c in UNPROTECT.get(name, [])]
    if free:
        release = cv2.dilate(class_mask(classes, free).astype(np.uint8), np.ones((7, 7), np.uint8))
        m = m * (1 - cv2.GaussianBlur(release.astype(np.float32), (0, 0), 3))
    m = m[..., None]
    gen = np.clip(m * sim.astype(np.float32) + (1 - m) * gen, 0, 255).astype(np.uint8)
    for name in attacks:
        if name in OUTPUT_ATTACKS:
            gen = OUTPUT_ATTACKS[name](gen, classes)
    return apply_camera(gen, camera, seed) if use_camera else gen
