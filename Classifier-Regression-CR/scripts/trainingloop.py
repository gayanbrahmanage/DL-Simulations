
from parameters import*
import torch.optim as optim
from loss import*
import torch
import os 

class training_loop(object):

    def __init__(self, param, model):
        super(training_loop, self).__init__()
        self.param=param
        self.optimizer=optim.Adam(model.parameters(), lr=param.learning_rate)
        self.model=model
        self.loss=loss_module(param)

        # place to save models and logs
        self.save_dir = param.save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        # log training and validation losses
        self.train_losses = []
        self.val_losses = []

    def train_step(self, epoch, dataloader):
        # set model to training mode
        self.model.train()
        running_loss = 0.0

        for i, sample in enumerate(dataloader) :
            #print(label)
            pred=self.model(sample['image'].to(self.param.device))
            #print(pred)
            loss=self.loss.compute(pred,sample)

            # compute gradients
            loss.backward()
            # update the weights or optimize 
            self.optimizer.step()
            # set grad to zero to avoid accumulating for next iteration 
            self.optimizer.zero_grad()

            running_loss += loss.item()

        epoch_loss = running_loss / len(dataloader)
        self.train_losses.append(epoch_loss)
        print(f'Epoch [{epoch+1}/{self.param.num_epoch}], Train Loss: {epoch_loss:.4f}')
        return epoch_loss


    def test_step(self, epoch, dataloader):
        # set model for eval mode
        self.model.eval()
        correct=0
        total=0
        running_loss = 0.0
        # no gradient tracking 
        with torch.no_grad():
            for sample in dataloader:
                pred=self.model(sample['image'].to(self.param.device))
                loss=self.loss.compute(pred,sample)
                running_loss += loss.item()
        epoch_loss = running_loss / len(dataloader)
        self.val_losses.append(epoch_loss)
        print(f'Epoch [{epoch+1}/{self.param.num_epoch}], Val Loss: {epoch_loss:.4f}')
        return epoch_loss

    def save_checkpoint(self, epoch):
        save_path = os.path.join(self.save_dir, f"model_epoch_{epoch+1}.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }, save_path)
        print(f"✅ Model saved at {save_path}")

    def train(self, train_loader, test_loader):
        print("Training Started")
        for epoch in range (0, self.param.num_epoch):
            self.train_step(epoch, train_loader)
            self.test_step(epoch, test_loader)
            # save model every few epochs (e.g., every 5)
            #if (epoch + 1) % 5 == 0 or (epoch + 1) == self.param.num_epoch:
            self.save_checkpoint(epoch)

        # save final logs
        torch.save({
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }, os.path.join(self.save_dir, "losses.pth"))
        print("📊 Training complete, losses saved!")