"""
Training script for DDPM model
"""

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
import argparse
import os
from tqdm import tqdm

from model import UNet, DDPM
from data import get_data_loader, save_images

def train():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train DDPM model')
    parser.add_argument('--data_path', type=str, default='./data', help='Path to training data')
    parser.add_argument('--dataset_type', type=str, default='mnist', help='Type of dataset (folder, mnist, or dummy)')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
    parser.add_argument('--image_size', type=int, default=32, help='Image size')
    parser.add_argument('--channels', type=int, default=3, help='Number of image channels')
    parser.add_argument('--timesteps', type=int, default=1000, help='Number of diffusion timesteps')
    parser.add_argument('--save_and_sample_every', type=int, default=10, help='Save model and sample every n epochs')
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
    
    # Optimizer
    optimizer = Adam(model.parameters(), lr=args.lr)
    
    # Data loader
    dataloader = get_data_loader(
        data_path=args.data_path,
        batch_size=args.batch_size,
        image_size=args.image_size,
        dataset_type=args.dataset_type
    )
    
    # TensorBoard writer
    writer = SummaryWriter(log_dir=os.path.join(args.results_folder, 'logs'))
    
    # Training loop
    for epoch in range(args.epochs):
        total_loss = 0
        pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{args.epochs}')

        for step, (batch, _) in enumerate(pbar):
            batch = batch.to(device)
            optimizer.zero_grad()

            # Sample timesteps
            t = torch.randint(0, args.timesteps, (batch.shape[0],), device=device).long()

            # Calculate loss
            loss = model.p_losses(batch, t, noise=None)

            # Backward pass
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

            # Log to TensorBoard
            global_step = epoch * len(dataloader) + step
            writer.add_scalar('Loss', loss.item(), global_step)

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} completed. Average Loss: {avg_loss}")
        writer.add_scalar('Average Loss per Epoch', avg_loss, epoch)
        
        # Save model and generate samples
        if (epoch + 1) % args.save_and_sample_every == 0:
            # Save model
            torch.save(model.state_dict(), os.path.join(args.results_folder, f'model-{epoch+1}.pt'))
            
            # Generate samples
            model.eval()
            with torch.no_grad():
                samples = model.sample(image_size=args.image_size, batch_size=16, channels=channels)
                # Save last sample
                save_images(torch.tensor(samples[-1]), os.path.join(args.results_folder, f'sample-{epoch+1}.png'))
            model.train()
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(args.results_folder, 'model-final.pt'))
    writer.close()
    print("Training completed!")

if __name__ == "__main__":
    train()