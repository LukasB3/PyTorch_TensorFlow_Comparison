import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from config import Config
from .pytorch_model import PyTorchNet

import logging
logger = logging.getLogger(__name__)

class PyTorchTester(Config):

    def __init__(self):

        self.TEST_PATH = Config.TEST_PATH
        self.PYTORCH_MODEL_PATH = Config.PYTORCH_MODEL_PATH
        self.PYTORCH_MODEL_FILE = Config.PYTORCH_MODEL_FILE

        self.BATCH_SIZE = Config.BATCH_SIZE
        self.device = torch.device(Config.PYTORCH_DEVICE)
        self.NUM_CLASSES = Config.NUM_CLASSES

        self.model = None
        self.test_loader = None
        self.loss_function = nn.CrossEntropyLoss()

        self.model_path = self.PYTORCH_MODEL_PATH / self.PYTORCH_MODEL_FILE

    def workflow(self):

        logger.info("PyTorch Testing")
        logger.info("")
        
        self._check_for_prerequisites()
        self._prepare_data()
        self._load_model()
        self._test()

        return None
    
    def _check_for_prerequisites(self):

        if not self.model_path.exists():
            raise FileNotFoundError(f"PyTorch model not found in: {self.model_path}. Run --py_train first.")

    def _prepare_data(self):

        test_data = datasets.ImageFolder(self.TEST_PATH, transform=self._transform_images())

        self.test_loader = DataLoader(test_data, batch_size=self.BATCH_SIZE, shuffle=False)

    def _transform_images(self):
    
        return transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])

    def _load_model(self):
      
        model_path = self.PYTORCH_MODEL_PATH / self.PYTORCH_MODEL_FILE
        self.model = PyTorchNet(num_classes=self.NUM_CLASSES).to(self.device)

        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)

        self.model.eval()

        logger.info("---------------- Loaded Model ----------------")
        logger.info(self.model)
        logger.info("")

    @torch.no_grad()
    def _test(self):
 
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in self.test_loader:
            images, labels = images.to(self.device), labels.to(self.device)

            outputs = self.model(images)
            total_loss += self.loss_function(outputs, labels).item()

            predictions = outputs.argmax(1)
            total += labels.size(0)
            correct += (predictions == labels).sum().item()

        test_loss = total_loss / len(self.test_loader)
        test_acc = 100.0 * correct / total

        logger.info("---------------- Test Result ----------------")
        logger.info(f"Test loss: {test_loss:.4f}, Test accuracy: {test_acc:.2f}%")

        return test_loss, test_acc
