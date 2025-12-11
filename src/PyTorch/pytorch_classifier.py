import torch
from torchvision import transforms
from PIL import Image

from config import Config
from .pytorch_model import PyTorchNet  

import logging
logger = logging.getLogger(__name__)

class PyTorchClassifier(Config):

    def __init__(self):

        self.USER_INPUT_PATH = Config.USER_INPUT_PATH
        self.PYTORCH_MODEL_PATH = Config.PYTORCH_MODEL_PATH
        self.NUM_CLASSES = Config.NUM_CLASSES

        self.model_path = self.PYTORCH_MODEL_PATH / Config.PYTORCH_MODEL_FILE

        self.device = torch.device(Config.PYTORCH_DEVICE)

        self.transform = transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
        ])

        # needs to match order of dirs in e.g. Data/train
        self.class_names = ["Cat", "Dog"]

        self.model= self._load_model()

    def workflow(self):
        
        logger.info("Pytorch Classification")
        logger.info("")

        logger.info("---------------- Model ----------------")
        logger.info(self.model)
        logger.info("")

        self._check_for_prerequisites()
        self._classify_images()

        return None

    def _check_for_prerequisites(self):

        # user input must contain files
        if not any(self.USER_INPUT_PATH.iterdir()):
             raise FileNotFoundError(f"User input directory is empty: {self.USER_INPUT_PATH}\n"
                                     f"Please put images here and label them correctly so you can identify them as cat or dog.")

        # required model file must exist
        if not self.model_path.exists():
            raise FileNotFoundError(f"PyTorch model not found in: {self.model_path}. Run --py_train first.")
        
    def _classify_images(self):

        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
        image_paths = sorted(p for p in self.USER_INPUT_PATH.iterdir()
                             if p.is_file() and p.suffix.lower() in image_extensions)

        logger.info("---------------- Classifications ----------------")
        for img_path in image_paths:
            label, conf = self._classify_image(img_path)
            logger.info(f"Image name: {img_path.name} | Predicted: {label} ({conf:.2%})")

        return None

    def _load_model(self):
        
        # load model skeleton
        model = PyTorchNet(num_classes=self.NUM_CLASSES).to(self.device)
        # load the saved weights from training
        state_dict = torch.load(self.model_path, map_location=self.device)
        # put weights into the model
        model.load_state_dict(state_dict)
        # set model to eval mode, meaning: disable dropout, BatchNorm uses running statistics
        model.eval()

        return model

    def _classify_image(self, image_path):
        # load image and convert to rgb (model epects 3 channel input, so ensure it here)
        image = Image.open(image_path).convert("RGB")
        # preprocess image same way as in training. 
        # model by default expects input of N = batch size, C = number of channels, H = height, W = width
        # we are classifying 1 image in loop, so we set N to 1 here with unsqueeze(0)
        transformed_model_input = self.transform(image).unsqueeze(0).to(self.device) 

        with torch.no_grad():
            #raw output of neural network (shape of logits is [1, 2] (1 = batch size, 2 = number of classes)) 
            logits = self.model(transformed_model_input)
            # get probabilites along dim 1 (classes) with softmax --> e.g. [[0.92, 0.08]]
            probabilities = torch.softmax(logits, dim=1)
            # return value itself (conf) and index (idx)
            conf, idx = torch.max(probabilities, dim=1)

        label = self.class_names[idx.item()]
        confidence = conf.item()

        return label, confidence
    