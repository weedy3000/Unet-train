# DDPM Diffusion Model

This project implements a Denoising Diffusion Probabilistic Model (DDPM) for image generation based on the paper [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239).

## Project Structure

- `model/` - Contains the DDPM model implementation
  - `unet.py` - UNet architecture for noise prediction
  - `ddpm.py` - DDPM implementation with forward and reverse diffusion processes
- `data/` - Data loading and preprocessing utilities
  - `dataset.py` - Data loading and image processing functions
- `train.py` - Training script
- `sample.py` - Sampling/inference script
- `requirements.txt` - Python dependencies

## Installation

1. Clone this repository
2. Install the required dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

### Training

To train the model, run:
```
python train.py [--data_path PATH] [--dataset_type TYPE] [--epochs N] [--batch_size N] [--lr LR]
```

Arguments:
- `--data_path`: Path to training data (default: './data')
- `--dataset_type`: Type of dataset (folder, mnist, or dummy) (default: 'mnist')
- `--epochs`: Number of training epochs (default: 100)
- `--batch_size`: Batch size (default: 128)
- `--lr`: Learning rate (default: 2e-4)
- `--image_size`: Image size (default: 32)
- `--channels`: Number of image channels (default: 3)
- `--timesteps`: Number of diffusion timesteps (default: 1000)
- `--save_and_sample_every`: Save model and sample every n epochs (default: 10)
- `--results_folder`: Path to save results (default: './results')

Examples:
1. Train on MNIST dataset:
   ```
   python train.py --dataset_type mnist --data_path ./data
   ```

2. Train on custom image folder:
   ```
   python train.py --dataset_type folder --data_path /path/to/your/images
   ```

3. Train with dummy data:
   ```
   python train.py --dataset_type dummy
   ```

If the specified data path doesn't exist or dataset_type is 'dummy', the training will use a dummy dataset for demonstration purposes.

### Testing

To verify that the model is working correctly, you can run the following test scripts:

```bash
# Test basic DDPM model functionality
python test_ddpm.py

# Test the full training pipeline (including data loading)
python test_training.py

# Run comprehensive tests (verify all fixes)
python final_test.py

# Test data loader fixes
python test_dataloader.py

# Test device mismatch issue fix
python test_device_fix.py

# Test MNIST dataset channel mismatch issue
python test_mnist_channels.py

# Test sampling channel fixes
python test_sampling_fix.py
```

### Windows Compatibility

This implementation is now fully compatible with Windows systems. We have fixed the following issues:

1. Resolved attribute reference errors in the DDPM model
2. Fixed pickle errors in the data loader (Lambda expression issue)
3. Adjusted multiprocessing settings to ensure proper operation on Windows
4. Fixed device mismatch issues to ensure the model works properly on both CPU and GPU
5. Fixed MNIST dataset channel mismatch issue to ensure the model and data use the same number of channels

If you encounter any issues on Windows, please ensure you use the `num_workers=0` setting.

### Sampling

To generate samples from a trained model, run:
```
# For color images (CelebA, custom datasets)
python sample.py --model_path PATH [--num_samples N] [--results_folder PATH]

# For MNIST dataset (grayscale)
python sample.py --model_path PATH [--num_samples N] [--results_folder PATH] --channels 1
```

Arguments:
- `--model_path`: Path to trained model (required)
- `--num_samples`: Number of samples to generate (default: 16)
- `--results_folder`: Path to save results (default: './results')
- `--channels`: Number of image channels (default: 3, use 1 for MNIST/grayscale)

## Model Architecture

The model is based on a UNet architecture that predicts noise at each timestep. The forward process gradually adds noise to images, while the reverse process learns to remove noise step by step.

## References

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672)