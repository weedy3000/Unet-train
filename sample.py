"""
Sampling script for DDPM model
"""

import torch
import argparse
import os
from tqdm import tqdm

from model import UNet, DDPM
from data import save_images

def sample():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Sample from DDPM model')
    parser.add_argument('--model_path', type=str, required=True, help='Path to trained model')
    parser.add_argument('--dataset_type', type=str, default='folder', help='Type of dataset (folder, mnist, or dummy)')
    parser.add_argument('--image_size', type=int, default=32, help='Image size')
    parser.add_argument('--channels', type=int, default=3, help='Number of image channels')
    parser.add_argument('--timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    parser.add_argument('--num_samples', type=int, default=16, help='Number of samples to generate')
    parser.add_argument('--results_folder', type=str, default='./results', help='Path to save results')
    args = parser.parse_args()

    # Create results folder if it doesn't exist
    os.makedirs(args.results_folder, exist_ok=True)
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Set channels based on dataset type if not explicitly provided
    channels = args.channels
    if args.dataset_type == 'mnist' and args.channels == 3:
        channels = 1  # MNIST is grayscale
        print("Using 1 channel for MNIST dataset")
    
    # Initialize model
    unet_model = UNet(in_channels=channels, out_channels=channels)
    model = DDPM(
        unet_model,
        img_size=args.image_size,
        channels=channels,
        timesteps=args.timesteps
    ).to(device)
    
    # Load model weights
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    print(f"Generating {args.num_samples} samples...")
    
    # Generate samples
    with torch.no_grad():
        samples = model.sample(
            image_size=args.image_size, 
            batch_size=args.num_samples, 
            channels=args.channels
        )
        
        # Save samples
        save_images(
            torch.tensor(samples[-1]), 
            os.path.join(args.results_folder, 'generated_samples.png'),
            nrow=4
        )
    
    print(f"Samples saved to {os.path.join(args.results_folder, 'generated_samples.png')}")

if __name__ == "__main__":
    sample()