from dataset import*
from torch.utils.data import DataLoader
from utils import*
from network import*
from trainingloop import*
from loss import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

params=parameters(device=device)
dataset_train = CircleDataset(params, length=1000)
dataloader_train = DataLoader(dataset_train, batch_size=params.batch_size, shuffle=True)

dataset_test = CircleDataset(params, length=200)
dataloader_test = DataLoader(dataset_test, batch_size=params.batch_size, shuffle=False)

model=Network(input_channels=params.channels, num_classes=len(params.colors))
model.to(device)

loss=loss_module(params)
trainer=training_loop(params, model)

trainer.train(dataloader_train, dataloader_test)

# for i, sample in enumerate(dataloader):
#     print(f"Batch {i}: image shape {sample['image'].shape}, color {sample['color']}, radius {sample['radius']}")
#     save_rgb_image(sample, f"{params.output_path}/image.png")
#     pred=model(sample['image'])
#     loss_value=loss.compute(pred,sample)

#     print(f"Predictions: {pred.shape}, Loss: {loss_value.item()}")
#     exit(0)

