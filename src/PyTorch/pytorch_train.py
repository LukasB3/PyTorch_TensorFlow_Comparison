import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time

import random
import numpy as np

from config import Config

from .pytorch_model import PyTorchNet

import logging
logger = logging.getLogger(__name__)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(Config.SEED)
         
class PyTorchTrain(Config):

    def __init__(self):
        
        self.TRAIN_PATH = Config.TRAIN_PATH
        self.VAL_PATH = Config.VAL_PATH
        self.PYTORCH_MODEL_PATH = Config.PYTORCH_MODEL_PATH

        self.PYTORCH_MODEL_FILE = Config.PYTORCH_MODEL_FILE

        self.EPOCHS = Config.EPOCHS
        self.BATCH_SIZE = Config.BATCH_SIZE
        self.LEARNING_RATE = Config.LEARNING_RATE
        self.device = torch.device(Config.PYTORCH_DEVICE)
        self.NUM_CLASSES = Config.NUM_CLASSES

        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.loss_function = nn.CrossEntropyLoss()
        self.optimizer = None

    def workflow(self):

        logger.info("PyTorch  Traininig")
        logger.info("")
        
        self._prepare_data()
        self._build_model()
        self._fit()
        self._save_model()

        return None

    def _prepare_data(self):
        """
        preprocess data
        """
        logger.info("---------------- Preparing data ----------------")

        # identifying class names (by folders), store paths to all images, assign numeric labels
        train_data = datasets.ImageFolder(self.TRAIN_PATH, transform=self._transform_images())
        val_data   = datasets.ImageFolder(self.VAL_PATH, transform=self._transform_images())

        logger.info(f"Training images: {len(train_data)}, Validation images: {len(val_data)}")

        # prepares batching, shuffling. loads images when iterated over in training
        self.train_loader = DataLoader(train_data, batch_size=self.BATCH_SIZE, shuffle=True)
        self.val_loader = DataLoader(val_data, batch_size=self.BATCH_SIZE, shuffle=False)

        logger.info(f"Train batches: {len(self.train_loader)}, Validation batches: {len(self.val_loader)}")
        logger.info("")

    def _transform_images(self):
        """
        resize images to 64x64, then transform to tensors
        """
        return transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])
    
    def _build_model(self):
        self.model = PyTorchNet(num_classes=self.NUM_CLASSES).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.LEARNING_RATE)
        logger.info("---------------- Model ----------------")
        logger.info(self.model)
        logger.info("")

        logger.info("----------- Training Parameters -----------")
        logger.info(f"Device: {self.device}")
        logger.info(f"EPOCHS: {self.EPOCHS}")
        logger.info(f"BATCH_SIZE: {self.BATCH_SIZE}")
        logger.info(f"LEARNING_RATE: {self.LEARNING_RATE}")
        logger.info(f"Optimizer: {self.optimizer.__class__.__name__}")
        logger.info(f"Loss Function: {self.loss_function.__class__.__name__}")
        logger.info("")  

    def _fit(self):

        logger.info("----------- Training -----------")

        total_start = time.time()

        for epoch in range(1, self.EPOCHS + 1):

            start = time.time()

            train_loss, train_acc = self._train_one_epoch()
            val_loss, val_acc = self._evaluate()

            elapsed = time.time() - start

            logger.info(f"Epoch {epoch}/{self.EPOCHS} | train loss {train_loss:.4f}, acc {train_acc:.2f}% "
                        f"| val loss {val_loss:.4f}, acc {val_acc:.2f}% | time {elapsed:.3f}s")
            
        total_elapsed = time.time() - total_start 
        minutes = int(total_elapsed // 60)
        seconds = int(total_elapsed % 60)
        logger.info(f"Total training time: {minutes:02d}mm:{seconds:02d}ss")
 
    def _train_one_epoch(self):
        
        # dropout enabled, BatchNorm uses batch statistics
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            # reset gradients from previous batch
            self.optimizer.zero_grad()
            # forward pass through CNN --> outputs = value for each class (shape: [32, 2]), e.g. [0.49524984, 0.14219575])
            outputs = self.model(images)
            # compute average loss of whole badge
            loss = self.loss_function(outputs, labels)
            # backpropagation (computes gradient for each parameter)
            loss.backward()
            # uses all stored gradients to modify weights and biases
            self.optimizer.step()

            # total loss aggregated
            total_loss += loss.item()
            # selects the index of highest probability. --> predictions == tensor([0, 1, 0, 0, 1, 1, ...])  with length of batch_size
            predictions = outputs.argmax(1)
            # number of samples in batch
            total += labels.size(0)
            # compare predictions with actual lables and count amount where it's true
            correct += (predictions == labels).sum().item()

        # calculate loss averaged over all batches
        train_loss = total_loss / len(self.train_loader)
        # calculate accuracy across all samples in epoch
        train_acc = 100.0 * correct / total

        return train_loss, train_acc
    
    @torch.no_grad()
    def _evaluate(self):
        
        # disable dropout, BatchNorm uses running statistics
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in self.val_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            outputs = self.model(images)

            total_loss += self.loss_function(outputs, labels).item()
            predictions = outputs.argmax(1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        val_loss = total_loss / len(self.val_loader)
        val_acc = 100.0 * correct / total

        return val_loss, val_acc

    def _save_model(self):
        """
        saving state dict not model itself as recommended in official pytorch documentation:
        https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
        """
        save_path = self.PYTORCH_MODEL_PATH / self.PYTORCH_MODEL_FILE
        torch.save(self.model.state_dict(), save_path)
