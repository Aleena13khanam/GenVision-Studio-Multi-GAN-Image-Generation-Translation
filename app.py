import gradio as gr
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os

# -------------------------------
# Device
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# TRANSFORMS
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

def denorm(img):
    return img * 0.5 + 0.5

# Remember the most recent uploaded image size (so we can resize outputs
# to match what the user provided).
LAST_INPUT_SIZE = None  # (width, height)
DEFAULT_OUTPUT_SIZE = (512, 512)  # (width, height)

def resize_to_last_input(output_chw, target_wh):
    """
    output_chw: numpy array (C,H,W) with values in [0,1]
    target_wh: (width, height)
    returns: numpy array (H,W,C) uint8
    """
    target_w, target_h = target_wh
    output_hwc = np.transpose(output_chw, (1, 2, 0))  # (H,W,C)
    output_hwc = np.clip(output_hwc, 0.0, 1.0)
    output_uint8 = (output_hwc * 255.0).astype(np.uint8)
    resized = Image.fromarray(output_uint8).resize((target_w, target_h), resample=Image.BILINEAR)
    return np.array(resized)

# -------------------------------
# MODELS (same as your notebook)
# -------------------------------

# DCGAN / (saved WGAN generator weights) Generator
class Generator(nn.Module):
    def __init__(self, z_dim):
        super().__init__()
        # Matches the notebook's DCGAN Generator architecture.
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, 256, 4, 1, 0),  # 1x1 -> 4x4
            nn.BatchNorm2d(256),
            nn.ReLU(),

            nn.ConvTranspose2d(256, 128, 4, 2, 1),  # 4x4 -> 8x8
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 8x8 -> 16x16
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(64, 3, 4, 2, 1),  # 16x16 -> 64x64
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


# CycleGAN Generator (matches notebook's CycleGenerator)
class ImageGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1),  # 64 -> 32
            nn.ReLU(),

            nn.Conv2d(64, 128, 4, 2, 1),  # 32 -> 16
            nn.ReLU(),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),  # 16 -> 32
            nn.ReLU(),

            nn.ConvTranspose2d(64, 3, 4, 2, 1),  # 32 -> 64
            nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


# Pix2Pix Generator (matches notebook's UNetGenerator)
class UNetGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.down = nn.Conv2d(3, 64, 4, 2, 1)
        self.up = nn.ConvTranspose2d(64, 3, 4, 2, 1)

    def forward(self, x):
        d = self.down(x)
        return self.up(d)


# -------------------------------
# LOAD MODELS
# -------------------------------
z_dim = 100

dcgan_gen = Generator(z_dim).to(device)
wgan_gen = Generator(z_dim).to(device)
pix2pix_gen = UNetGenerator().to(device)
cyclegan_gen = ImageGenerator().to(device)

# LOAD PATHS (change if needed)
def load_state_dict_if_exists(model, path):
    try:
        state = torch.load(path, map_location=device)
        model.load_state_dict(state)
        return True, f"- Loaded: `{path}`"
    except FileNotFoundError:
        return False, f"- Missing weights: `{path}`"
    except Exception as e:
        return False, f"- Failed to load `{path}`: {e}"

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR_CANDIDATES = [
    os.path.join(PROJECT_DIR, "saved_models"),
    PROJECT_DIR,  # your checkpoints appear to be stored here
]

def load_weight_file(model, basename):
    """Try loading `basename` from multiple candidate directories."""
    last_msg = None
    for d in WEIGHTS_DIR_CANDIDATES:
        path = os.path.join(d, basename)
        ok, msg = load_state_dict_if_exists(model, path)
        last_msg = msg
        if ok:
            return True, msg
    return False, last_msg or f"- Missing weights: `{basename}`"

weight_status = []
_, msg = load_weight_file(dcgan_gen, "dcgan_generator.pth")
weight_status.append(msg)
_, msg = load_weight_file(wgan_gen, "wgan_generator.pth")
weight_status.append(msg)
_, msg = load_weight_file(pix2pix_gen, "pix2pix_generator.pth")
weight_status.append(msg)
_, msg = load_weight_file(cyclegan_gen, "cyclegan_G_AB.pth")
weight_status.append(msg)

# Helpful console output (lets us confirm weights loaded).
print("\n".join(weight_status))

dcgan_gen.eval()
wgan_gen.eval()
pix2pix_gen.eval()
cyclegan_gen.eval()

# -------------------------------
# FUNCTIONS
# -------------------------------

def generate_dcgan():
    noise = torch.randn(1, z_dim, 1, 1).to(device)
    with torch.no_grad():
        img = dcgan_gen(noise).cpu()[0]
    img = denorm(img).cpu().numpy()  # (C,H,W)
    target_wh = LAST_INPUT_SIZE or DEFAULT_OUTPUT_SIZE
    return resize_to_last_input(img, target_wh)

def generate_wgan():
    noise = torch.randn(1, z_dim, 1, 1).to(device)
    with torch.no_grad():
        img = wgan_gen(noise).cpu()[0]
    img = denorm(img).cpu().numpy()  # (C,H,W)
    target_wh = LAST_INPUT_SIZE or DEFAULT_OUTPUT_SIZE
    return resize_to_last_input(img, target_wh)

def pix2pix_translate(image):
    global LAST_INPUT_SIZE
    if image is None:
        target_wh = LAST_INPUT_SIZE or DEFAULT_OUTPUT_SIZE
        pil_in = Image.fromarray(np.zeros((DEFAULT_OUTPUT_SIZE[1], DEFAULT_OUTPUT_SIZE[0], 3), dtype=np.uint8))
    else:
        if isinstance(image, Image.Image):
            pil_in = image
            target_wh = (pil_in.size[0], pil_in.size[1])  # (w,h)
        else:
            arr = np.array(image)
            target_wh = (arr.shape[1], arr.shape[0])  # (w,h)
            pil_in = Image.fromarray(arr)
        LAST_INPUT_SIZE = target_wh

    img = transform(pil_in).unsqueeze(0).to(device)
    with torch.no_grad():
        output = pix2pix_gen(img).cpu()[0]
    output = denorm(output).cpu().numpy()  # (C,H,W)
    return resize_to_last_input(output, target_wh)

def cyclegan_translate(image):
    global LAST_INPUT_SIZE
    if image is None:
        target_wh = LAST_INPUT_SIZE or DEFAULT_OUTPUT_SIZE
        pil_in = Image.fromarray(np.zeros((DEFAULT_OUTPUT_SIZE[1], DEFAULT_OUTPUT_SIZE[0], 3), dtype=np.uint8))
    else:
        if isinstance(image, Image.Image):
            pil_in = image
            target_wh = (pil_in.size[0], pil_in.size[1])  # (w,h)
        else:
            arr = np.array(image)
            target_wh = (arr.shape[1], arr.shape[0])  # (w,h)
            pil_in = Image.fromarray(arr)
        LAST_INPUT_SIZE = target_wh

    img = transform(pil_in).unsqueeze(0).to(device)
    with torch.no_grad():
        output = cyclegan_gen(img).cpu()[0]
    output = denorm(output).cpu().numpy()  # (C,H,W)
    return resize_to_last_input(output, target_wh)

# -------------------------------
# GRADIO UI
# -------------------------------

with gr.Blocks() as app:
    gr.Markdown("# 🎨 Generative AI Assignment Demo")
    gr.Markdown("## Model Weights Status\n" + "\n".join(weight_status))

    with gr.Tab("DCGAN"):
        btn1 = gr.Button("Generate Image")
        out1 = gr.Image(height=512, width=512)
        btn1.click(generate_dcgan, outputs=out1)

    with gr.Tab("WGAN-GP"):
        btn2 = gr.Button("Generate Image")
        out2 = gr.Image(height=512, width=512)
        btn2.click(generate_wgan, outputs=out2)

    with gr.Tab("Pix2Pix"):
        inp3 = gr.Image(height=512, width=512)
        out3 = gr.Image(height=512, width=512)
        btn3 = gr.Button("Translate")
        btn3.click(pix2pix_translate, inputs=inp3, outputs=out3)

    with gr.Tab("CycleGAN"):
        inp4 = gr.Image(height=512, width=512)
        out4 = gr.Image(height=512, width=512)
        btn4 = gr.Button("Translate")
        btn4.click(cyclegan_translate, inputs=inp4, outputs=out4)

app.launch()