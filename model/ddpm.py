"""
DDPM Model Implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class DDPM(nn.Module):
    def __init__(self, model, img_size=32, channels=3, timesteps=1000, beta_start=1e-4, beta_end=0.02):
        super(DDPM, self).__init__()
        self.model = model
        self.img_size = img_size
        self.channels = channels
        self.timesteps = timesteps
        
        # Define beta schedule
        self.beta = self._cosine_variance_schedule(timesteps) if False else self._linear_variance_schedule(timesteps, beta_start, beta_end)
        self.alpha = 1. - self.beta
        self.alpha_bar = torch.cumprod(self.alpha, dim=0)
        
        # Precompute values for sampling
        self.register_buffer('alphas_cumprod', self.alpha_bar)
        self.register_buffer('alphas_cumprod_prev', F.pad(self.alpha_bar[:-1], (1, 0), value=1.0))
        
        # Calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alpha_bar))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - self.alpha_bar))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - self.alpha_bar))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / self.alpha_bar))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / self.alpha_bar - 1))
        
        # Calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.beta * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        # Log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.posterior_log_variance_clipped = torch.log(self.posterior_variance.clamp(min =1e-20))
        self.posterior_mean_coef1 = self.beta * torch.sqrt(self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1. - self.alphas_cumprod_prev) * torch.sqrt(self.alpha) / (1. - self.alphas_cumprod)

    def _linear_variance_schedule(self, timesteps, beta_start=1e-4, beta_end=0.02):
        return torch.linspace(beta_start, beta_end, timesteps)

    def _cosine_variance_schedule(self, timesteps, s=0.008):
        """
        Cosine schedule as proposed in https://arxiv.org/abs/2102.09672
        """
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def q_sample(self, x_start, t, noise=None):
        """
        Forward Diffusion Process
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(self, x_start, t, noise=None):
        """
        Calculate the loss for training
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.model(x_noisy, t)

        loss = F.mse_loss(noise, predicted_noise)
        return loss

    @torch.no_grad()
    def p_sample(self, x, t, t_index):
        """
        Reverse Diffusion Process (Single step)
        """
        betas_t = extract(self.beta, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas_cumprod, t, x.shape)
        
        # Equation 11 in the paper
        # Use our model (noise predictor) to predict the mean
        model_mean = sqrt_recip_alphas_t * (
            x - betas_t * self.model(x, t) / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            # Algorithm 2 line 4:
            return model_mean + torch.sqrt(posterior_variance_t) * noise 

    @torch.no_grad()
    def p_sample_loop(self, shape):
        """
        Generate samples from noise
        """
        device = next(self.model.parameters()).device

        img = torch.randn(shape, device=device)
        imgs = []

        for i in reversed(range(0, self.timesteps)):
            img = self.p_sample(img, torch.full((shape[0],), i, device=device, dtype=torch.long), i)
            imgs.append(img.cpu().numpy())
        return imgs

    @torch.no_grad()
    def sample(self, image_size, batch_size=16, channels=3):
        """
        Generate samples
        """
        return self.p_sample_loop(shape=(batch_size, channels, image_size, image_size))

def extract(a, t, x_shape):
    batch_size = t.shape[0]
    # Ensure both tensors are on the same device
    a = a.to(t.device)
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))