
from dataset import*
from torch.utils.data import DataLoader
from utils import*
from network import*
from trainingloop import*
from loss import *
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def plot_loss_from_checkpoint(checkpoint_path, save_path=None):
    """
    Load losses from a saved checkpoint and plot the training/validation loss curve.
    
    Args:
        checkpoint_path (str): Path to the .pth checkpoint file.
        save_path (str, optional): If provided, save the figure to this path.
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    train_losses = checkpoint.get('train_losses', [])
    val_losses = checkpoint.get('val_losses', [])

    if not train_losses or not val_losses:
        print("⚠️ No loss information found in checkpoint.")
        return

    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label='Train Loss', marker='o')
    plt.plot(val_losses, label='Validation Loss', marker='x')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
        print(f"✅ Loss curve saved to {save_path}")

def load_model(checkpoint_path, model, device='cpu'):
    """
    Load the model weights and optimizer state from checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print(f"✅ Model loaded from {checkpoint_path}")

    plot_loss_from_checkpoint(checkpoint_path, save_path="output/loss_curve.png")

    return model

params=parameters(device=device)
dataset_test = CircleDataset(params, length=1)
dataloader_test = DataLoader(dataset_test, batch_size=1, shuffle=False)
model = Network(input_channels=params.channels, num_classes=len(params.colors))
model_name=params.save_dir + "/model_epoch_" + str(params.num_epoch) + ".pth"
model = load_model(model_name, model, device=device)


with torch.no_grad():
    for sample in dataloader_test:
        pred=model(sample['image'].to(device))
        max_idx = torch.argmax(pred, dim=1)
        print(f"Predicted color: {params.colors[max_idx.item()]}") 
        print(f"Ground truth color: {params.colors[sample['color'].item()]}")       
        save_rgb_image(sample, f"{params.output_path}/inference_image.png")