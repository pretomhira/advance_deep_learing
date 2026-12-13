import torch
import torch.nn.functional as F
from ex02_helpers import extract
from tqdm import tqdm


def linear_beta_schedule(beta_start, beta_end, timesteps):
    """
    standard linear beta/variance schedule as proposed in the original paper
    """
    return torch.linspace(beta_start, beta_end, timesteps)

def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    # DONE (2.3): Implement cosine beta/variance schedule as discussed in the paper mentioned above
    steps = timesteps + 1
    t = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((t / timesteps) + s) / (1 + s) * torch.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, max=0.999).float()

def sigmoid_beta_schedule(beta_start, beta_end, timesteps):
    """
    sigmoidal beta schedule - following a sigmoid function
    """
    s_limit = 6.0
    x = torch.linspace(-s_limit, s_limit, timesteps)
    sigmoid_values = torch.sigmoid(x)
    return beta_start + sigmoid_values * (beta_end - beta_start)


class Diffusion:

    # TODO (2.4): Adapt all methods in this class for the conditional case. You can use y=None to encode that you want to train the model fully unconditionally.

    def __init__(self, timesteps, get_noise_schedule, img_size, device="cuda"):
        """
        Takes the number of noising steps, a function for generating a noise schedule as well as the image size as input.
        """
        self.timesteps = timesteps

        self.img_size = img_size
        self.device = device

        # define beta schedule
        self.betas = get_noise_schedule(self.timesteps)

        # DONE (2.2): Compute the central values for the equation in the forward pass already here so you can quickly use them in the forward pass.
        # Note that the function torch.cumprod may be of help

        # define alphas
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(
            1.0 - self.alphas_cumprod
        )

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        self.posterior_mean_coef = (
                self.betas / self.sqrt_one_minus_alphas_cumprod
        )
        self.sqrt_betas = torch.sqrt(self.betas)

    # @torch.no_grad()
    # def p_sample(self, model, x, t, t_index):
    #     # DONE (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension
    #     # Equation 11 in the paper
    #     # Use our model (noise predictor) to predict the mean
    #     predicted_noise = model(x, t)
    #     sqrt_recip_alpha = extract(
    #         self.sqrt_recip_alphas, t, x.shape
    #     )
    #
    #     noise_coefficient = extract(
    #         self.posterior_mean_coef, t, x.shape
    #     )
    #
    #     model_mean = sqrt_recip_alpha * (
    #             x - noise_coefficient * predicted_noise
    #     )
    #
    #     # DONE (2.2): The method should return the image at timestep t-1.
    #     if t_index == 0:
    #         return model_mean
    #
    #     noise = torch.randn_like(x)
    #     sqrt_beta = extract(self.sqrt_betas, t, x.shape)
    #     return model_mean + sqrt_beta * noise

    @torch.no_grad()
    def p_sample(self, model, x, t, t_index, y=None, w=0.0):
        # DONE (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension
        # Equation 11 in the paper
        # Use our model (noise predictor) to predict the mean
        if y is None:       # 2.4 changes
            predicted_noise = model(x, t)
        else:
            noise_cond = model(x, t, y)
            noise_uncond = model(x, t)

            predicted_noise = (1 + w) * noise_cond - w * noise_uncond

        alpha = extract(self.alphas, t, x.shape)
        alpha_bar = extract(self.alphas_cumprod, t, x.shape)
        beta = extract(self.betas, t, x.shape)

        pred_x0 = (x - torch.sqrt(1 - alpha_bar) * predicted_noise) / torch.sqrt(alpha_bar)

        pred_x0 = pred_x0.clamp(-1.0, 1.0)

        # DONE (2.2): The method should return the image at timestep t-1.
        if t_index == 0:
            return pred_x0

        alpha_bar_prev = extract(self.alphas_cumprod, t - 1, x.shape)

        model_mean = (torch.sqrt(alpha_bar_prev) * beta * pred_x0 + torch.sqrt(alpha) * (1 - alpha_bar_prev) * x) / (1 - alpha_bar)

        noise = torch.randn_like(x)
        return model_mean + torch.sqrt(beta) * noise



    # Algorithm 2 (including returning all images)
    @torch.no_grad()
    def sample(self, model, image_size, batch_size=16, channels=3, y=None, w=0.0):
        # DONE (2.2): Implement the full reverse diffusion loop from random noise to an image, iteratively ''reducing'' the noise in the generated image.
        img = torch.randn(
            (batch_size, channels, image_size, image_size),
            device=self.device
        )

        imgs = []
        for i in reversed(range(self.timesteps)):
            t = torch.full(
                (batch_size,), i,
                device=self.device,
                dtype=torch.long
            )

            img = self.p_sample(model, img, t, i, y=y, w=w)     # 2.4 changes

            if i in [199, 150, 100, 50, 10, 0]:
                print(
                    f"Step {i}: "
                    f"min={img.min().item():.3f}, "
                    f"max={img.max().item():.3f}, "
                    f"mean={img.mean().item():.3f}, "
                    f"std={img.std().item():.3f}"
                )

            imgs.append(img.cpu().numpy())

        return imgs

    # forward diffusion (using the nice property)
    def q_sample(self, x_zero, t, noise=None):
        # DONE (2.2): Implement the forward diffusion process using the beta-schedule defined in the constructor; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero)

        sqrt_alpha = extract(
            self.sqrt_alphas_cumprod, t, x_zero.shape
        )

        sqrt_one_minus_alpha = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_zero.shape
        )

        return sqrt_alpha * x_zero + sqrt_one_minus_alpha * noise

#2.4 changes
    def p_losses(self, denoise_model, x_zero, t, noise=None, loss_type="l1", y=None):
        # DONE (2.2): compute the input to the network using the forward diffusion process and predict the noise using the model; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn_like(x_zero)
        x_noisy = self.q_sample(x_zero, t, noise)
        predicted_noise = denoise_model(x_noisy, t, y)

        if loss_type == 'l1':
            # DONE (2.2): implement an L1 loss for this task
            loss = F.l1_loss(noise, predicted_noise)
        elif loss_type == 'l2':
            # DONE (2.2): implement an L2 loss for this task
            loss = F.mse_loss(noise, predicted_noise)
        else:
            raise NotImplementedError()

        return loss
