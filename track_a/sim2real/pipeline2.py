"""Pipeline 2: a one-step student distilled from Pipeline 1.

synthetic -> input attacks -> STUDENT (sim + canny + depth) -> low_light -> camera model
             (pixel ops)      (one forward pass)               (pixel ops)

Teacher: Pipeline 1 with the input attack (dark_shirt; v1/v3c also used suitcase_camo) at strength 0.35.
Its output before low light and the camera model is the target. Those two steps stay
analytic, outside the network.

Student: a U-Net with an ImageNet ResNet-34 encoder (transfer learning). Its 5 input
channels are RGB, canny and depth. It predicts a residual on the input image and is
trained with L1 + VGG perceptual losses against the teacher (distillation). Train it on
the unpaired scenes only, so the 60 paired scenes that the failure rate uses stay held out.

`train_student_gan` (adversarial fine-tuning against real photos) is kept for
reproducibility. In our runs it made realism worse (see README).
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image

from .attacks import (INPUT_ATTACKS, attack_babyseat_camo, attack_dark_shirt, attack_dark_shirt_v3e, attack_low_light,
                      belt_visibility, recolour_class, scene_variation, sensor_grain, shirt_e110, varied_light)
from .camera_model import apply_camera
from .data import load_real, load_sim
from .segmentation import class_map, class_mask, load_canny, load_depth

# v3d: dark shirt only. v1/v3c also used suitcase_camo, which made a fixed feature hard to see
TEACHER_INPUT_ATTACKS = ["dark_shirt"]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# --- teacher -----------------------------------------------------------------

def teacher_input(data_dir, stem, attacks=TEACHER_INPUT_ATTACKS):
    """Attacked synthetic image: what the student sees."""
    img = load_sim(data_dir, stem)
    classes = class_map(data_dir, stem)
    for name in attacks:
        img = INPUT_ATTACKS[name](img, classes)
    return img


def generate_teacher(sd_pipe, camera, data_dir, stems, out_dir, strength=0.35, seed=0):
    """Pipeline 1 output before low light and the camera model, cached as PNGs."""
    from .pipeline1 import pipeline1

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        path = out_dir / f"{stem}.png"
        if not path.exists():
            img = pipeline1(sd_pipe, camera, data_dir, stem, strength=strength, seed=seed,
                            attacks=TEACHER_INPUT_ATTACKS, use_camera=False)
            Image.fromarray(img).save(path)


# --- networks ----------------------------------------------------------------

class _Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class StudentUNet(nn.Module):
    """U-Net with an ImageNet ResNet-34 encoder. Input RGB + canny + depth in [0, 1]; output RGB in [0, 1]."""

    def __init__(self, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet34(weights=weights)
        conv = nn.Conv2d(5, 64, 7, stride=2, padding=3, bias=False)
        with torch.no_grad():  # keep the pretrained RGB filters; start the extra channels at their mean
            conv.weight[:, :3] = r.conv1.weight
            conv.weight[:, 3:] = r.conv1.weight.mean(1, keepdim=True)
        self.stem = nn.Sequential(conv, r.bn1, r.relu)
        self.pool = r.maxpool
        self.enc1, self.enc2, self.enc3, self.enc4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up4 = _Up(512, 256, 256)
        self.up3 = _Up(256, 128, 128)
        self.up2 = _Up(128, 64, 64)
        self.up1 = _Up(64, 64, 64)
        self.up0 = _Up(64, 5, 32)
        self.head = nn.Conv2d(32, 3, 1)

    def forward(self, x):
        rgb = x[:, :3]
        norm = torch.cat([(rgb - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x), x[:, 3:] * 2 - 1], 1)
        s0 = self.stem(norm)
        e1 = self.enc1(self.pool(s0))
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        d = self.up4(e4, e3)
        d = self.up3(d, e2)
        d = self.up2(d, e1)
        d = self.up1(d, s0)
        d = self.up0(d, norm)
        return (rgb + torch.tanh(self.head(d))).clamp(0, 1)


class VGGPerceptual(nn.Module):
    """L1 distance between VGG-16 features (relu1_2, relu2_2, relu3_3, relu4_3)."""

    def __init__(self):
        super().__init__()
        f = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features.eval()
        self.slices = nn.ModuleList([f[:4], f[4:9], f[9:16], f[16:23]])
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, a, b):
        a = (a - IMAGENET_MEAN.to(a)) / IMAGENET_STD.to(a)
        b = (b - IMAGENET_MEAN.to(b)) / IMAGENET_STD.to(b)
        loss = 0.0
        for s in self.slices:
            a, b = s(a), s(b)
            loss = loss + F.l1_loss(a, b)
        return loss


class PatchDiscriminator(nn.Module):
    """70x70-style PatchGAN with spectral norm (used only by train_student_gan)."""

    def __init__(self, ch=64):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.net = nn.Sequential(
            sn(nn.Conv2d(3, ch, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ch, ch * 2, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ch * 2, ch * 4, 4, 2, 1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ch * 4, ch * 8, 4, 1, 1)), nn.LeakyReLU(0.2, True),
            sn(nn.Conv2d(ch * 8, 1, 4, 1, 1)),
        )

    def forward(self, x):
        return self.net(x * 2 - 1)


# --- training ----------------------------------------------------------------

def student_input(data_dir, stem):
    """5-channel uint8 array (H, W, 5): attacked synthetic RGB, canny, depth."""
    return np.concatenate(
        [teacher_input(data_dir, stem), load_canny(data_dir, stem)[..., None], load_depth(data_dir, stem)[..., None]], -1
    )


def load_student_data(data_dir, teacher_dir, stems, device="cuda"):
    x = np.stack([student_input(data_dir, s) for s in stems])
    y = np.stack([np.asarray(Image.open(Path(teacher_dir) / f"{s}.png").convert("RGB")) for s in stems])
    return (torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device),
            torch.from_numpy(y).permute(0, 3, 1, 2).contiguous().to(device))


def train_student(data_dir, teacher_dir, stems, out_path, steps=4000, batch=12, crop=512, lr=2e-4,
                  lambda_perc=0.5, log=print, seed=0):
    """Distil the teacher into StudentUNet. Data stays on the GPU as uint8; crops are random."""
    torch.manual_seed(seed)
    x, y = load_student_data(data_dir, teacher_dir, stems)
    net = StudentUNet().cuda().train()
    perc = VGGPerceptual().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    n, _, h, w = x.shape
    for step in range(steps):
        idx = torch.randint(0, n, (batch,), device="cuda")
        top, left = int(torch.randint(0, h - crop + 1, (1,))), int(torch.randint(0, w - crop + 1, (1,)))
        xb = x[idx, :, top:top + crop, left:left + crop].float() / 255
        yb = y[idx, :, top:top + crop, left:left + crop].float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(xb)
            l1 = F.l1_loss(pred.float(), yb)
            lp = perc(pred.float(), yb)
            loss = l1 + lambda_perc * lp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps - 1:
            log(f"step {step} l1 {l1.item():.4f} perc {lp.item():.4f}")
    torch.save(net.state_dict(), out_path)
    return net.eval()


def _random_crops(t, n, size):
    _, _, h, w = t.shape
    out = []
    for i in torch.randint(0, t.shape[0], (n,)).tolist():
        top, left = int(torch.randint(0, h - size + 1, (1,))), int(torch.randint(0, w - size + 1, (1,)))
        out.append(t[i, :, top:top + size, left:left + size])
    return torch.stack(out)


def train_student_gan(data_dir, teacher_dir, stems, real_stems, init_path, out_path, steps=3000, batch=8,
                      crop=512, d_crop=256, lr_g=5e-5, lr_d=2e-4, lambda_perc=0.5, lambda_adv=0.05,
                      log=print, seed=0):
    """Fine-tune a student with a hinge-GAN loss against real photos.

    Keep `real_stems` disjoint from the scenes used to compare methods; the realism metrics use
    the same real photos. In our runs this made realism worse at lambda_adv=0.05.
    """
    torch.manual_seed(seed)
    x, y = load_student_data(data_dir, teacher_dir, stems)
    real = torch.from_numpy(np.stack([load_real(data_dir, s) for s in real_stems])).permute(0, 3, 1, 2).contiguous().cuda()
    net = StudentUNet(pretrained=False).cuda()
    net.load_state_dict(torch.load(init_path, map_location="cuda"))
    net.train()
    disc = PatchDiscriminator().cuda().train()
    perc = VGGPerceptual().cuda()
    opt_g = torch.optim.Adam(net.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=lr_d, betas=(0.5, 0.999))
    n, _, h, w = x.shape
    for step in range(steps):
        idx = torch.randint(0, n, (batch,), device="cuda")
        top, left = int(torch.randint(0, h - crop + 1, (1,))), int(torch.randint(0, w - crop + 1, (1,)))
        xb = x[idx, :, top:top + crop, left:left + crop].float() / 255
        yb = y[idx, :, top:top + crop, left:left + crop].float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(xb).float()
        fake_p = _random_crops(pred.detach(), batch, d_crop)
        real_p = _random_crops(real, batch, d_crop).float() / 255
        real_p = torch.where(torch.rand(batch, 1, 1, 1, device="cuda") < 0.5, real_p, real_p.flip(-1))
        loss_d = F.relu(1 - disc(real_p)).mean() + F.relu(1 + disc(fake_p)).mean()
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()
        l1, lp = F.l1_loss(pred, yb), perc(pred, yb)
        adv = -disc(_random_crops(pred, batch, d_crop)).mean()
        loss_g = l1 + lambda_perc * lp + lambda_adv * adv
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()
        if step % 100 == 0 or step == steps - 1:
            log(f"step {step} l1 {l1.item():.4f} perc {lp.item():.4f} adv {adv.item():.3f} d {loss_d.item():.3f}")
    torch.save(net.state_dict(), out_path)
    return net.eval()


# --- inference ---------------------------------------------------------------

def load_student(path, device="cuda"):
    net = StudentUNet(pretrained=False)
    net.load_state_dict(torch.load(path, map_location=device))
    return net.to(device).eval()


@torch.inference_mode()
def pipeline2(net, camera, data_dir, stem, seed=0, use_camera=True, led=None, protect=False):
    """Input attacks -> student [-> restore protected regions] -> low light -> camera [-> LED specks].

    protect=True copies label-critical regions (phone, belt, small objects) back from the attacked
    input, as Pipeline 1 does; use it with the v3c student. `led` is a fit_led_model() result.
    """
    device = next(net.parameters()).device
    x = torch.from_numpy(student_input(data_dir, stem)).permute(2, 0, 1)[None].to(device).float() / 255
    h, w = x.shape[-2:]
    x = F.pad(x, (0, (-w) % 32, 0, (-h) % 32), mode="replicate")
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        y = net(x)
    if protect:
        from .segmentation import protect_mask

        gen = y[0, :, :h, :w].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
        m = protect_mask(data_dir, stem)[..., None]
        gen = np.clip(m * teacher_input(data_dir, stem).astype(np.float32) + (1 - m) * gen, 0, 255).astype(np.uint8)
    else:
        gen = (y[0, :, :h, :w].float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    gen = attack_low_light(gen, class_map(data_dir, stem))
    if not use_camera:
        return gen
    out = apply_camera(gen, camera, seed)
    if led is not None:
        from .camera_model import add_led_dots

        out = add_led_dots(out, led, seed)
    return out


@torch.inference_mode()
def pipeline2_v3d(net, camera, led, data_dir, stem, seed=0, shirt="v3d", grain=0.0, grain_shadow=None, e110=False,
                  light_gain=1.0, belt_guard=0.0, babyseat=None):
    """The v3d generator: per-scene shirt colour -> student -> restore protected regions
    -> per-scene low light (level, falloff, colour temperature) -> camera model -> LED specks.

    Every per-scene parameter is seeded by the scene name (attacks.scene_variation), so the output
    is deterministic. Use it with the v3d student and camera/LED models fitted on data.HALF_A.
    shirt="v3e" swaps in the whole-shirt mask (attacks.attack_dark_shirt_v3e); use it with
    segmentation.use_masks_v2(), which decodes all 1,060 scenes correctly. Everything else is v3d.
    grain > 0 adds low-light sensor grain before the camera model (attacks.sensor_grain; 0.5 = v3d_noise50),
    optionally only in the shadows (grain_shadow=(lo, hi)).
    e110=True applies Farhan's E1.10 shirt rule with shirt="v3e" (attacks.shirt_e110: black on belt scenes, no maroon).
    light_gain scales the per-scene cabin light level (capped at 1.0): 1.2 is the R1 setting (2026-10-31), which brings
    the image histogram closer to the real photos; 1.0 gives the builds before it.
    belt_guard > 0 (off by default): when the driver wears a belt that stays visible in the render but not in the
    output (attacks.belt_visibility < 0.5, the threshold of Farhan's validity check), the scene is made again with
    light_gain=belt_guard. In 2026-10-31's build only drivers whose shirt is black in the render hit this (19 of 1,000
    scenes at light 1.2; 1.6 brings 18 of them back); scenes 0-29 never do.
    babyseat (off by default; 2026-10-31 test): "camo" gives the baby seat the seat colour (attacks.attack_babyseat_camo),
    an RGB tuple recolours it to that colour; either way its shading is kept and it is restored as a protected class.
    """
    from .camera_model import add_led_dots
    from .segmentation import protect_mask

    device = next(net.parameters()).device
    var = scene_variation(stem)
    var["exposure"] = min(1.0, var["exposure"] * light_gain)
    classes = class_map(data_dir, stem)
    label = json.loads((Path(data_dir) / "labels" / f"{stem}.json").read_text())
    if shirt in (None, "none"):
        inp = load_sim(data_dir, stem)
    elif shirt == "v3e":
        colour = shirt_e110(stem, var["shirt"], label.get("driver_safety_belt")) if e110 else var["shirt"]
        inp = attack_dark_shirt_v3e(load_sim(data_dir, stem), classes, colour=colour,
                                    tshirt=label.get("driver_tshirt_color"))
    else:
        inp = attack_dark_shirt(load_sim(data_dir, stem), classes, colour=var["shirt"])
    if babyseat == "camo":
        inp = attack_babyseat_camo(inp, classes)
    elif babyseat is not None:
        inp = recolour_class(inp, classes, "baby_seat", babyseat)
    five = np.concatenate([inp, load_canny(data_dir, stem)[..., None], load_depth(data_dir, stem)[..., None]], -1)
    x = torch.from_numpy(five).permute(2, 0, 1)[None].to(device).float() / 255
    h, w = x.shape[-2:]
    x = F.pad(x, (0, (-w) % 32, 0, (-h) % 32), mode="replicate")
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        y = net(x)
    gen = y[0, :, :h, :w].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
    m = protect_mask(data_dir, stem)[..., None]
    gen = np.clip(m * inp.astype(np.float32) + (1 - m) * gen, 0, 255).astype(np.uint8)
    gen = varied_light(gen, classes, var)
    if grain > 0:
        gen = sensor_grain(gen, var["exposure"], grain, seed, grain_shadow)
    gen = apply_camera(gen, camera, seed)
    gen = add_led_dots(gen, led, seed)
    if belt_guard and shirt in ("v3e", None, "none") and label.get("driver_safety_belt") == "YES":
        belt = class_mask(classes, ["driver_belt"])
        if belt.sum() >= 150 and belt_visibility(gen, belt) < 0.5 <= belt_visibility(load_sim(data_dir, stem), belt):
            return pipeline2_v3d(net, camera, led, data_dir, stem, seed=seed, shirt=shirt, grain=grain,
                                 grain_shadow=grain_shadow, e110=e110, light_gain=belt_guard, babyseat=babyseat)
    return gen


# --- student v3 / v3b: EPE-style adversarial fine-tuning -------------------------
# Following "Enhancing Photorealism Enhancement" (Richter et al.):
#  * compare in the same domain: the student output passes through a differentiable
#    low light + camera model (LUT, vignette, blur) before the discriminator, because real
#    photos include the camera and the raw student output does not (student v2's failure);
#  * matched patches: each synthetic patch is paired with its nearest real patch in VGG space;
#  * a perceptual discriminator on frozen VGG-16 features;
#  * v3b: real photos have the red LED specks inpainted away (v3 learned to paint red blobs),
#    and the specks are painted deterministically afterwards (camera_model.add_led_dots).

PATCH = 256


class DiffCamera(nn.Module):
    """Differentiable low light + camera model (LUT, vignette, blur; no noise/JPEG)."""

    def __init__(self, cam, size=(540, 960)):
        super().__init__()
        from .camera_model import radial_grid

        self.register_buffer("lut", torch.tensor(cam["lut"], dtype=torch.float32) / 255)
        gain = np.clip(np.polyval(cam["vignette"], radial_grid(size) ** 2), 0.3, 1.3)
        self.register_buffer("vignette", torch.tensor(gain, dtype=torch.float32)[None, None])
        s = max(cam["blur_sigma"], 1e-3)
        r = int(np.ceil(3 * s))
        k = torch.exp(-torch.arange(-r, r + 1, dtype=torch.float32) ** 2 / (2 * s * s))
        self.register_buffer("kernel", k / k.sum())
        self.radius = r

    def lut_apply(self, x):
        pos = x.clamp(0, 1) * 255
        lo = pos.floor().clamp(0, 254)
        frac = pos - lo
        lo = lo.long()
        return torch.stack([self.lut[c][lo[:, c]] + (self.lut[c][lo[:, c] + 1] - self.lut[c][lo[:, c]]) * frac[:, c]
                            for c in range(3)], 1)

    def forward(self, x, gain, vig):
        y = self.lut_apply(x * gain) * vig
        k, r = self.kernel, self.radius
        y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
        y = F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
        return y.clamp(0, 1)


class VGGFeatureDiscriminator(nn.Module):
    """Small trainable heads on frozen VGG-16 features (relu2_2, relu3_3, relu4_3)."""

    def __init__(self):
        super().__init__()
        f = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features.eval()
        self.slices = nn.ModuleList([f[:9], f[9:16], f[16:23]])
        for p in self.slices.parameters():
            p.requires_grad_(False)
        sn = nn.utils.spectral_norm
        self.heads = nn.ModuleList([
            nn.Sequential(sn(nn.Conv2d(c, 128, 3, padding=1)), nn.LeakyReLU(0.2, True), sn(nn.Conv2d(128, 1, 1)))
            for c in (128, 256, 512)
        ])

    def forward(self, x):
        h = (x - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x)
        outs = []
        for s, head in zip(self.slices, self.heads):
            h = s(h)
            outs.append(head(h).flatten(1))
        return torch.cat(outs, 1)


class DinoFeatureDiscriminator(nn.Module):
    """Small trainable heads on frozen DINOv2-S/14 patch tokens (layers 4, 8, 12), the F1 round-2 discriminator:
    DINO features give stronger perceptual gradients than CNN features (ADD/LADD, one-step decoder distillation)."""

    def __init__(self, name="facebook/dinov2-small"):
        super().__init__()
        from transformers import Dinov2Model

        self.dino = Dinov2Model.from_pretrained(name).eval()
        for p in self.dino.parameters():
            p.requires_grad_(False)
        c = self.dino.config.hidden_size
        sn = nn.utils.spectral_norm
        self.heads = nn.ModuleList([
            nn.Sequential(sn(nn.Conv2d(c, 128, 3, padding=1)), nn.LeakyReLU(0.2, True), sn(nn.Conv2d(128, 1, 1)))
            for _ in range(3)
        ])

    def forward(self, x):
        h = (F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False) - IMAGENET_MEAN.to(x)) / IMAGENET_STD.to(x)
        hs = self.dino(pixel_values=h, output_hidden_states=True).hidden_states
        outs = []
        for i, head in zip((4, 8, 12), self.heads):
            t = hs[i][:, 1:]  # patch tokens, without CLS
            n = int(t.shape[1] ** 0.5)
            outs.append(head(t.transpose(1, 2).reshape(len(t), -1, n, n)).flatten(1))
        return torch.cat(outs, 1)


class EnsembleDiscriminator(nn.Module):
    """VGG and DINOv2 heads side by side (vision-aided GAN style ensemble); scores concatenated, with the DINO scores
    repeated so both networks weigh the same in the hinge loss (VGG has 28x more score locations on a 256 patch)."""

    def __init__(self):
        super().__init__()
        self.vgg, self.dino = VGGFeatureDiscriminator(), DinoFeatureDiscriminator()
        self.heads = nn.ModuleList([self.vgg.heads, self.dino.heads])

    def forward(self, x):
        v, d = self.vgg(x), self.dino(x)
        return torch.cat([v, d.repeat(1, max(1, v.shape[1] // d.shape[1]))], 1)


def make_discriminator(kind):
    return {"vgg": VGGFeatureDiscriminator, "dino": DinoFeatureDiscriminator, "both": EnsembleDiscriminator}[kind]()


def diff_augment(x, g):
    """DiffAugment without colour ops: a random shift (up to 1/8 of the patch, zero fill) and one cutout (1/2 side)
    per sample, differentiable, applied the same way to real and fake patches. Colour is left alone because it is
    exactly what the discriminator has to judge."""
    n, _, h, w = x.shape
    s = h // 8
    dy = torch.randint(-s, s + 1, (n,), generator=g).tolist()
    dx = torch.randint(-s, s + 1, (n,), generator=g).tolist()
    pad = F.pad(x, (s, s, s, s))
    x = torch.stack([pad[i, :, s + dy[i]:s + dy[i] + h, s + dx[i]:s + dx[i] + w] for i in range(n)])
    cy = torch.randint(0, h, (n,), generator=g).tolist()
    cx = torch.randint(0, w, (n,), generator=g).tolist()
    mask = torch.ones_like(x[:, :1])
    for i in range(n):
        mask[i, :, max(cy[i] - h // 4, 0):cy[i] + h // 4, max(cx[i] - w // 4, 0):cx[i] + w // 4] = 0
    return x * mask


@torch.no_grad()
def _patch_embed(imgs, coords, vgg):
    embs = []
    for i in range(0, len(coords), 64):
        batch = torch.stack([imgs[n, :, y:y + PATCH, x:x + PATCH] for n, y, x in coords[i:i + 64]]).float() / 255
        embs.append(F.normalize(vgg((batch - IMAGENET_MEAN.to(batch)) / IMAGENET_STD.to(batch)).mean((2, 3)), dim=1))
    return torch.cat(embs)


def build_matched_pairs(fake_imgs, real_imgs, per_fake=20, per_real=60, keep=0.5, seed=0):
    """Pair each sampled fake patch with its nearest real patch (VGG relu4_3); keep the best `keep` fraction."""
    g = np.random.default_rng(seed)
    _, _, h, w = fake_imgs.shape

    def coords(n, k):
        return [(i, int(g.integers(0, h - PATCH)), int(g.integers(0, w - PATCH))) for i in range(n) for _ in range(k)]

    vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features[:23].cuda().eval()
    fc, rc = coords(len(fake_imgs), per_fake), coords(len(real_imgs), per_real)
    sim = _patch_embed(fake_imgs, fc, vgg) @ _patch_embed(real_imgs, rc, vgg).T
    best, idx = sim.max(1)
    order = torch.argsort(best, descending=True)[: int(keep * len(fc))].tolist()
    return [(fc[k], rc[int(idx[k])], float(best[k])) for k in order]


def _redness(x):
    """How much a pixel is saturated red (0 for non-red pixels)."""
    return F.relu(x[:, 0] - torch.maximum(x[:, 1], x[:, 2]) - 0.15)


def train_student_v3(data_dir, teacher_dir, stems, real_stems, camera, init_path, out_path, clean_real=True,
                     steps=3000, batch=12, lr_g=5e-5, lr_d=2e-4, lambda_perc=0.5, lambda_adv=0.02, lambda_red=10.0,
                     log=print, seed=0, keep=0.5, disc_kind="vgg", diffaug=False, r1=0.0, ema=0.0, light_gain=0.0):
    """EPE-style fine-tune of a student.

    Defaults give v3c: clean_real=True removes LED specks from real photos (v3b) and lambda_red=10
    penalises saturated red that the teacher target (after the same camera) does not have, which
    stops the student painting red blobs. Use pipeline2(..., protect=True, led=...) at inference.
    v3 = clean_real=False, lambda_red=0; v3b = clean_real=True, lambda_red=0.

    F1 round 2 (off by default, so the defaults are unchanged): disc_kind "dino" or "both" (DINOv2 heads, alone or
    with the VGG heads), diffaug (shift + cutout on real and fake patches, diff_augment), r1 (gamma of an R1 penalty
    on real patches) and ema (decay of an EMA copy of the student, which is then what gets saved).
    light_gain > 0 (off by default): the cabin gain in front of the camera model is each scene's inference level and
    left/right falloff (attacks.scene_variation, exposure x light_gain capped at 1.0, as in pipeline2_v3d) instead of
    a fixed 0.55, so the discriminator sees the light the submission uses (1.2 since R1, 2026-10-31).

    Keep `real_stems` disjoint from the scenes used to compare methods (we trained the discriminator
    on 0-29 and compared on 30-59), since the realism metrics use the same real photos.
    """
    import cv2

    from .camera_model import remove_red_specks
    from .segmentation import class_mask

    torch.manual_seed(seed)
    x, y = load_student_data(data_dir, teacher_dir, stems)
    reals = [load_real(data_dir, s) for s in real_stems]
    if clean_real:
        reals = [remove_red_specks(r) for r in reals]
    real = torch.from_numpy(np.stack(reals)).permute(0, 3, 1, 2).contiguous().cuda()
    def cabin(s):
        inside = ~class_mask(class_map(data_dir, s), ["exterior"])
        if not light_gain:
            return np.where(inside, 0.55, 1.0)
        var = scene_variation(s)
        side = 1.0 + var["side_light"] * np.linspace(-1, 1, inside.shape[1])[None, :]
        return np.where(inside, min(1.0, var["exposure"] * light_gain) * side, 1.0)

    gain = torch.from_numpy(np.stack([cv2.GaussianBlur(cabin(s).astype(np.float32), (0, 0), 8)
                                      for s in stems])).cuda()[:, None].half()
    cam = DiffCamera(camera).cuda()
    # Matching uses the teacher target after the camera model, the closest proxy for the student output
    proxy = torch.stack([(cam(y[i:i + 1].float() / 255, gain[i:i + 1].float(), cam.vignette) * 255).round().byte()[0]
                         for i in range(len(stems))])
    pairs = build_matched_pairs(proxy, real, keep=keep, seed=seed)
    del proxy
    log(f"{len(pairs)} matched pairs, similarity {pairs[-1][2]:.3f}..{pairs[0][2]:.3f}")

    net = StudentUNet(pretrained=False).cuda()
    net.load_state_dict(torch.load(init_path, map_location="cuda"))
    net.train()
    disc = make_discriminator(disc_kind).cuda().train()
    perc = VGGPerceptual().cuda()
    opt_g = torch.optim.Adam(net.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.heads.parameters(), lr=lr_d, betas=(0.5, 0.999))
    ema_net = None
    if ema:
        import copy

        ema_net = copy.deepcopy(net).eval()
        for p in ema_net.parameters():
            p.requires_grad_(False)
    g_aug = torch.Generator().manual_seed(seed + 11)
    aug = (lambda t: diff_augment(t, g_aug)) if diffaug else (lambda t: t)
    P = PATCH
    for step in range(steps):
        sel = [pairs[k] for k in np.random.randint(0, len(pairs), batch)]
        xb = torch.stack([x[n, :, a:a + P, b:b + P] for (n, a, b), _, _ in sel]).float() / 255
        yb = torch.stack([y[n, :, a:a + P, b:b + P] for (n, a, b), _, _ in sel]).float() / 255
        gb = torch.stack([gain[n, :, a:a + P, b:b + P] for (n, a, b), _, _ in sel]).float()
        vb = torch.stack([cam.vignette[0, :, a:a + P, b:b + P] for (n, a, b), _, _ in sel])
        rb = torch.stack([real[n, :, a:a + P, b:b + P] for _, (n, a, b), _ in sel]).float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = net(xb).float()
        fake = cam(pred, gb, vb)
        if r1:
            rb.requires_grad_(True)
        d_real = disc(aug(rb))
        loss_d = F.relu(1 - d_real).mean() + F.relu(1 + disc(aug(fake.detach()))).mean()
        if r1:
            grad, = torch.autograd.grad(d_real.sum(), rb, create_graph=True)
            loss_d = loss_d + 0.5 * r1 * grad.pow(2).flatten(1).sum(1).mean()
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()
        l1, lp = F.l1_loss(pred, yb), perc(pred, yb)
        adv = -disc(aug(fake)).mean()
        loss_g = l1 + lambda_perc * lp + lambda_adv * adv
        if lambda_red:
            loss_g = loss_g + lambda_red * F.relu(_redness(fake) - _redness(cam(yb, gb, vb))).mean()
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()
        if ema_net is not None:
            with torch.no_grad():
                for pe, p in zip(ema_net.parameters(), net.parameters()):
                    pe.lerp_(p, 1 - ema)
                for be, b in zip(ema_net.buffers(), net.buffers()):
                    be.copy_(b)
        if step % 100 == 0 or step == steps - 1:
            log(f"step {step} l1 {l1.item():.4f} perc {lp.item():.4f} adv {adv.item():.3f} d {loss_d.item():.3f}")
    final = ema_net if ema_net is not None else net
    torch.save(final.state_dict(), out_path)
    return final.eval()
