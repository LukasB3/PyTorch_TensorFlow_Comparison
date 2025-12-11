from pathlib import Path
import torch
import tensorflow as tf

class Config:

    """ PATHS """
    ROOT_DIR = Path.cwd()
    DATA_PATH = ROOT_DIR / "Data"
    TRAIN_PATH = DATA_PATH / "train"
    VAL_PATH = DATA_PATH / "val"
    TEST_PATH = DATA_PATH / "test"

    LOG_PATH = ROOT_DIR / "Log"
    USER_INPUT_PATH = DATA_PATH / "user_input"

    MODEL_PATH = ROOT_DIR / "Model"
    PYTORCH_MODEL_PATH = MODEL_PATH / "Pytorch"
    TENSORFLOW_MODEL_PATH = MODEL_PATH / "Tensorflow"

    DATA_PATH.mkdir(parents=True, exist_ok=True)
    TRAIN_PATH.mkdir(parents=True, exist_ok=True)
    VAL_PATH.mkdir(parents=True, exist_ok=True)
    TEST_PATH.mkdir(parents=True, exist_ok=True)
    USER_INPUT_PATH.mkdir(parents=True, exist_ok=True)
    LOG_PATH.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.mkdir(parents=True, exist_ok=True)
    PYTORCH_MODEL_PATH.mkdir(parents=True, exist_ok=True)
    TENSORFLOW_MODEL_PATH.mkdir(parents=True, exist_ok=True)

    """ File Names """
    PYTORCH_MODEL_FILE = "pytorch_cnn.pth"
    TENSORFLOW_MODEL_FILE = "tensorflow_cnn.keras"

    """ Model Setup """
    NUM_CLASSES = 2

    """ Hyperparameter """
    EPOCHS = 30
    BATCH_SIZE = 32
    LEARNING_RATE = 0.001

    """ device """
    PYTORCH_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    if tf.config.list_physical_devices("GPU"):
        TENSORFLOW_DEVICE = "/GPU:0"
    else:
        TENSORFLOW_DEVICE = "/CPU:0"

    SEED = 42
    
    pass