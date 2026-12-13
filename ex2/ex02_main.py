import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torchvision.transforms import Compose, ToTensor, Lambda, ToPILImage, CenterCrop, Resize
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np
from pathlib import Path
import os

from ex02_model import Unet
from ex02_diffusion import (Diffusion, linear_beta_schedule, cosine_beta_schedule, sigmoid_beta_schedule)
from torchvision.utils import save_image

import argparse
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser(description='Train a neural network to diffuse images')
    parser.add_argument('--batch_size', type=int, default=64, help='input batch size for training (default: 64)')
    parser.add_argument('--timesteps', type=int, default=100, help='number of timesteps for diffusion model (default: 100)')
    parser.add_argument('--epochs', type=int, default=5, help='number of epochs to train (default: 5)')
    parser.add_argument('--lr', type=float, default=0.003, help='learning rate (default: 0.003)')
    # parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='disables CUDA training')
    parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--log_interval', type=int, default=100, help='how many batches to wait before logging training status')
    parser.add_argument('--save_model', action='store_true', default=False, help='For Saving the current Model')
    parser.add_argument('--run_name', type=str, default="DDPM")
    parser.add_argument('--dry_run', action='store_true', default=False, help='quickly check a single pass')
    parser.add_argument("--scheduler", type=str, default="linear", choices=["linear", "cosine", "sigmoid"])
    return parser.parse_args()

@torch.no_grad()
def sample_and_save_images(n_images, diffusor, model, device, store_path, y=None, w=0.0):
    # DONE (2.2): Implement - adapt code and method signature as needed
    os.makedirs(store_path, exist_ok=True)
    model.eval()

    # 2.4 changes
    images = diffusor.sample(model, image_size=diffusor.img_size, batch_size=n_images, channels=3, y=y, w=w)

    final_images = torch.from_numpy(images[-1]).float()
    final_images = ((final_images + 1) / 2).clamp(0, 1)

    print(f"Generated image min: {final_images.min().item():.4f}")
    print(f"Generated image max: {final_images.max().item():.4f}")
    print(f"Generated image mean: {final_images.mean().item():.4f}")

    save_image(
        final_images,
        os.path.join(store_path, "generated_images.png"),
        nrow=4
    )

    #reverse diffusion
    selected_steps = np.linspace(0, len(images) - 1, 8, dtype=int)

    reverse_images = []
    for step in selected_steps:
        img = torch.from_numpy(images[step][0]).float()
        img = ((img + 1) / 2).clamp(0, 1)

        reverse_images.append(img)

    reverse_images = torch.stack(reverse_images)

    save_image(
        reverse_images,
        os.path.join(store_path, "reverse_diffusion.png"),
        nrow=len(reverse_images)
    )

    model.train()


@torch.no_grad()
def test(model, testloader, diffusor, device, args):
    # DONE (2.2): implement testing functionality, including generation of stored images.
    model.eval()

    total_loss = 0.0
    total_images = 0

    for images, labels in testloader:
        images = images.to(device)

        # 2.4 changes
        labels = labels.to(device)
        y = labels if model.class_free_guidance else None

        t = torch.randint(                  #selection of diffusion timestep for each image
            0,
            diffusor.timesteps,
            (len(images),),
            device=device
        ).long()


        loss = diffusor.p_losses(           #noise prediction loss
            model, images, t, loss_type="l2", y=y
        )

        total_loss += loss.item() * len(images)
        total_images += len(images)

        if args.dry_run:
            break

    average_loss = total_loss / total_images
    print(f"Test loss (MSE): {average_loss:.6f}")

    model.train()
    return average_loss

@torch.no_grad()
def visualize_forward_diffusion(diffusor, image, store_path):
    store_path = Path(store_path)
    store_path.mkdir(parents=True, exist_ok=True)

    image = image.unsqueeze(0).to(diffusor.device)
    images = [image[0].cpu()]

    selected_steps = np.linspace(
        0, diffusor.timesteps - 1, 6, dtype=int
    )

    for step in selected_steps:
        t = torch.tensor([step], device=diffusor.device)
        noisy_image = diffusor.q_sample(image, t)
        images.append(noisy_image[0].cpu())
    images = torch.stack(images)
    images = ((images + 1) / 2).clamp(0, 1)
    save_image(
        images,
        store_path / "forward_diffusion.png",
        nrow=len(images)
    )

def train(model, trainloader, optimizer, diffusor, epoch, device, args):
    batch_size = args.batch_size
    timesteps = args.timesteps

    total_loss = 0.0  #added for 2.3
    total_images = 0  #added for 2.3

    pbar = tqdm(trainloader)
    for step, (images, labels) in enumerate(pbar):

        images = images.to(device)

        labels = labels.to(device)                          # 2.4 changes
        y = labels if model.class_free_guidance else None   # 2.4 changes

        optimizer.zero_grad()

        # Algorithm 1 line 3: sample t uniformly for every example in the batch
        t = torch.randint(0, timesteps, (len(images),), device=device).long()
        loss = diffusor.p_losses(model, images, t, loss_type="l2", y=y)

        loss.backward()
        optimizer.step()

        # Added for 2.3: accumulate training loss
        total_loss += loss.item() * len(images)
        total_images += len(images)

        if step % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, step * len(images), len(trainloader.dataset),
                100. * step / len(trainloader), loss.item()))
        if args.dry_run:
            break

    return total_loss / total_images  #added for 2.3


    #   (2.3): beta schedules
def plot_beta_schedules(timesteps, store_path):
    os.makedirs(store_path, exist_ok=True)

    beta_start = 0.0001
    beta_end = 0.02

    linear = linear_beta_schedule(beta_start, beta_end, timesteps)
    cosine = cosine_beta_schedule(timesteps)
    sigmoid = sigmoid_beta_schedule(beta_start, beta_end, timesteps)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(linear.numpy(), label="Linear")
    axes[0].plot(cosine.numpy(), label="Cosine")
    axes[0].plot(sigmoid.numpy(), label="Sigmoid")

    axes[0].set_title("All Beta Schedules")
    axes[0].set_xlabel("Timestep")
    axes[0].set_ylabel("Beta")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(linear.numpy(), label="Linear")
    axes[1].plot(sigmoid.numpy(), label="Sigmoid", color="tab:green")

    axes[1].set_title("Linear vs Sigmoid (Zoomed)")
    axes[1].set_xlabel("Timestep")
    axes[1].set_ylabel("Beta")
    axes[1].set_ylim(0, 0.021)
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(store_path, "beta_schedules.png"), dpi=300)
    plt.close()


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    timesteps = args.timesteps
    image_size = 32  # TODO (2.5): Adapt to new dataset
    channels = 3
    epochs = args.epochs
    batch_size = args.batch_size
    device = "cuda" if not args.no_cuda and torch.cuda.is_available() else "cpu"

    class_free_guidance = True     # 2.4 changes
    p_uncond = 0.1
    w = 1.0

    model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4), class_free_guidance=class_free_guidance, p_uncond=p_uncond, num_classes=10).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr)

# (2.3)
    if args.scheduler == "linear":
        my_scheduler = lambda t: linear_beta_schedule(0.0001, 0.02, t)
    elif args.scheduler == "cosine":
        my_scheduler = cosine_beta_schedule
    elif args.scheduler == "sigmoid":
        my_scheduler = lambda t: sigmoid_beta_schedule(0.0001, 0.02, t)
    diffusor = Diffusion(timesteps, my_scheduler, image_size, device)
    print(f"Scheduler: {args.scheduler}")
    print(f"Beta shape: {diffusor.betas.shape}")
    print(f"Beta min: {diffusor.betas.min().item():.6f}")
    print(f"Beta max: {diffusor.betas.max().item():.6f}")

    # define image transformations (e.g. using torchvision)
    transform = Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),    # turn into torch Tensor of shape CHW, divide by 255
        transforms.Lambda(lambda t: (t * 2) - 1)   # scale data to [-1, 1] to aid diffusion process
    ])
    reverse_transform = Compose([
        Lambda(lambda t: (t.clamp(-1, 1) + 1) / 2),
        Lambda(lambda t: t.permute(1, 2, 0)),  # CHW to HWC
        Lambda(lambda t: t * 255.),
        Lambda(lambda t: t.numpy().astype(np.uint8)),
        ToPILImage(),
    ])

    dataset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=True, transform=transform)
    trainset, valset = torch.utils.data.random_split(dataset, [int(len(dataset) * 0.9), len(dataset) - int(len(dataset) * 0.9)])
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    # Download and load the test data
    testset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=False, transform=transform)
    testloader = DataLoader(testset, batch_size=int(batch_size/2), shuffle=True)

    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        train_loss = train(model, trainloader, optimizer, diffusor, epoch, device, args)
        val_loss = test(model, valloader, diffusor, device, args)

        train_losses.append(train_loss) #added for 2.3
        val_losses.append(val_loss)     #added for 2.3

    test_loss = test(model, testloader, diffusor, device, args)

    save_path = Path(__file__).resolve().parent / "outputs" / args.run_name # DONE: Adapt to your needs
    save_path.mkdir(parents=True, exist_ok=True)
    with open(save_path / "test_loss.txt", "w") as f:
        f.write(f"{test_loss:.6f}\n")
    plot_beta_schedules(timesteps, save_path)

    losses = np.column_stack((train_losses, val_losses))

    np.savetxt(
        save_path / "losses.csv",
        losses,
        delimiter=",",
        header="train_loss,val_loss",
        comments=""
    )

    image, _ = testset[0]
    visualize_forward_diffusion(diffusor, image, save_path)

    n_images = 8
    # 2.4 changes
    if class_free_guidance:
        y = torch.full((n_images,), 3, device=device, dtype=torch.long)
        for w in [0.0, 1.0, 3.0, 5.0]:
            torch.manual_seed(args.seed)
            sample_and_save_images(n_images, diffusor, model, device, save_path / f"guidance_{w}", y=y, w=w)
    else:
        sample_and_save_images(n_images, diffusor, model, device, save_path)

    torch.save(model.state_dict(), save_path / "ckpt.pt")


if __name__ == '__main__':
    args = parse_args()
    # DONE (2.2): Add visualization capabilities
    run(args)
