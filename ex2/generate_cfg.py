import torch
from pathlib import Path
from ex02_model import Unet
from ex02_diffusion import Diffusion, cosine_beta_schedule
from ex02_main import sample_and_save_images

device = "cuda"

model = Unet(
    dim=32,
    channels=3,
    dim_mults=(1, 2, 4),
    class_free_guidance=True,
    p_uncond=0.1,
    num_classes=10
).to(device)

model.load_state_dict(
    torch.load("outputs/cfg_150epochs/ckpt.pt", map_location=device)
)
model.eval()

diffusor = Diffusion(200, cosine_beta_schedule, 32, device)

n_images = 8
y = torch.full((n_images,), 3, device=device, dtype=torch.long)

for w in [0, 1, 2, 3, 4, 5]:
    torch.manual_seed(1)

    sample_and_save_images(
        n_images, diffusor, model, device,
        Path(f"outputs/cfg_comparison/guidance_{w}"),
        y=y, w=w
    )