import click
import random
import numpy as np
import torch
import os 
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
import sys

from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent

from config import Config
from src.get_kaggle_data.get_data import DataPreperation
from src.PyTorch import PyTorchTrain, PyTorchTester, PyTorchClassifier
from src.TensorFlow import TensorFlowTrain, TensorFlowTester, TensorFlowClassifier

import warnings
from PIL import ImageFile

import logging
def setup_logging(log_filename: str):
    """
    used for logging, encode in utf-8 (needed for tensorflow)
    """

    log_path = Config.LOG_PATH / log_filename

    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    formatter = logging.Formatter("%(message)s")

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[console_handler, file_handler],
        force=True,
    )

# supress unecessary warning
ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore", message="Truncated File Read")
warnings.filterwarnings("ignore", message="'pin_memory' argument is set as true")

def set_seed(seed):
    """
    set seed to make Frameworks comparable
    """
    random.seed(seed)
    np.random.seed(seed)

    # PyTorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # TensorFlow
    tf.random.set_seed(seed)

@click.command()
@click.option('--download',is_flag=True,help='Download the Cats vs Dogs dataset from Kaggle')
@click.option('--py_train',is_flag=True, help='Train PyTorch Model')
@click.option('--tf_train',is_flag=True, help='Train TensorFlow Model')
@click.option('--py_test',is_flag=True, help='Test PyTorch Model')
@click.option('--tf_test',is_flag=True, help='Test TensorFlow Model')
@click.option('--py_class',is_flag=True, help='Classify image using PyTorch Model')
@click.option('--tf_class',is_flag=True, help='Classify image using TensorFlow Model')
def main(download, py_train, tf_train, py_test, tf_test, py_class, tf_class):

    if py_train:
        log_filename = "pytorch_train.log"
    elif tf_train:
        log_filename = "tensorflow_train.log"
    elif py_test:
        log_filename = "pytorch_testing.log"
    elif tf_test:
        log_filename = "tensorflow_testing.log"
    elif py_class:
        log_filename = "pytorch_classification.log"
    elif tf_class:
        log_filename = "tensorflow_classification.log"
    else:
        log_filename = "logfile.log"

    setup_logging(log_filename)

    set_seed(Config.SEED)

    if download:
        data_prep = DataPreperation()
        data_prep.download_dataset_from_kaggle()
        data_prep.split_data()
        data_prep.clean_data()


    if py_train:
        train = PyTorchTrain()
        train.workflow()
    
    if tf_train:
        train = TensorFlowTrain()
        train.workflow()

    if py_test:
        tester = PyTorchTester()
        tester.workflow()
    
    if tf_test:
        tester = TensorFlowTester()
        tester.workflow()

    if py_class:
        classifier = PyTorchClassifier()
        classifier.workflow()

    if tf_class:
        classifier = TensorFlowClassifier()
        classifier.workflow()

if __name__ == "__main__":
    main()
