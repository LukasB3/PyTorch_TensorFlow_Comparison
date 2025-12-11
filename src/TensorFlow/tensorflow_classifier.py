from pathlib import Path

import numpy as np
import tensorflow as tf

from keras.utils import load_img, img_to_array

from config import Config

import logging
logger = logging.getLogger(__name__)

class TensorFlowClassifier(Config):

    def __init__(self):

        self.USER_INPUT_PATH = Config.USER_INPUT_PATH
        self.TENSORFLOW_MODEL_PATH = Config.TENSORFLOW_MODEL_PATH
        self.TENSORFLOW_MODEL_FILE = Config.TENSORFLOW_MODEL_FILE

        self.model_path = self.TENSORFLOW_MODEL_PATH / self.TENSORFLOW_MODEL_FILE
        self.device = Config.TENSORFLOW_DEVICE

        self.image_size = (64, 64)
        # needs to match order of dirs in e.g. Data/train
        self.class_names = ["Cat", "Dog"]

        self.model: tf.keras.Model | None = None

    def workflow(self):

        logger.info("TensorFlow Classification")
        logger.info("")

        self._check_for_prerequisites()
        self._load_model()

        logger.info("---------------- Model ----------------")
        self.model.summary(print_fn=lambda x: logger.info(x))
        logger.info("")

        self._classify_images()

        return None

    def _check_for_prerequisites(self):

        # user input must contain files
        if not any(self.USER_INPUT_PATH.iterdir()):
            raise FileNotFoundError(
                f"User input directory is empty: {self.USER_INPUT_PATH}\n"
                f"Please put images here and label them correctly so you can identify them as cat or dog."
            )

        # required model file must exist
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"TensorFlow model not found in: {self.model_path}. Run --tf_train first."
            )

    def _load_model(self):

        with tf.device(self.device):
            # load full Keras model (architecture + weights), compiled or not
            self.model = tf.keras.models.load_model(self.model_path, compile=False)

    def _classify_images(self):

        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
        image_paths = sorted(
            p for p in self.USER_INPUT_PATH.iterdir()
            if p.is_file() and p.suffix.lower() in image_extensions
        )

        logger.info("---------------- Classifications ----------------")
        for img_path in image_paths:
            label, conf = self._classify_image(img_path)
            logger.info(f"Image name: {img_path.name} | Predicted: {label} ({conf:.2%})")

        return None

    def _classify_image(self, image_path: Path):

        # load image and resize to training size
        img = load_img(image_path, target_size=self.image_size, color_mode="rgb")
        # to array: (H, W, 3), values in [0, 255]
        x = img_to_array(img).astype("float32")
        # normalize like training (Rescaling 1./255)
        x /= 255.0
        # add batch dimension: (1, H, W, 3)
        x = np.expand_dims(x, axis=0)

        with tf.device(self.device):
            logits = self.model(x, training=False)
            probs = tf.nn.softmax(logits, axis=1)
            conf = tf.reduce_max(probs, axis=1)
            idx = tf.argmax(probs, axis=1, output_type=tf.int32)

        label = self.class_names[int(idx.numpy()[0])]
        confidence = float(conf.numpy()[0])

        return label, confidence
