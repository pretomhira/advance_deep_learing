import torch
from ex02_model import Unet
from ex02_diffusion import Diffusion, cosine_beta_schedule
from ex02_main import sample_and_save_images

device = "cuda"

model = Unet(dim=32, channels=3, dim_mults=(1, 2, 4)).to(device)
model.load_state_dict(
    torch.load("outputs/cosine_2_3/ckpt.pt", map_location=device)
)
model.eval()

diffusor = Diffusion(200, cosine_beta_schedule, 32, device)

sample_and_save_images(
    8, diffusor, model, device, "outputs/cosine_debug"
)