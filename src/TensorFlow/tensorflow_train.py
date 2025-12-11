import math
import time
import tensorflow as tf

from config import Config
from .tensorflow_model import create_tensorflow_model

import logging
logger = logging.getLogger(__name__)

class TensorFlowTrain(Config):

    def __init__(self):

        self.TRAIN_PATH = Config.TRAIN_PATH
        self.VAL_PATH = Config.VAL_PATH
        self.TENSORFLOW_MODEL_PATH = Config.TENSORFLOW_MODEL_PATH
        self.TENSORFLOW_MODEL_FILE = Config.TENSORFLOW_MODEL_FILE

        self.EPOCHS = Config.EPOCHS
        self.BATCH_SIZE = Config.BATCH_SIZE
        self.LEARNING_RATE = Config.LEARNING_RATE
        self.device = Config.TENSORFLOW_DEVICE
        self.NUM_CLASSES = Config.NUM_CLASSES

        self.model = None
        self.train_ds = None
        self.val_ds = None

        tf.random.set_seed(Config.SEED)

    def workflow(self):

        logger.info("TensorFlow Training")
        logger.info("")

        self._prepare_data()
        self._build_and_compile_model()
        self._fit()
        self._save_model()

        return None

    def _prepare_data(self):
        
        logger.info("---------------- Preparing data ----------------")

        train_count = self._count_files(self.TRAIN_PATH)
        val_count = self._count_files(self.VAL_PATH)

        logger.info(f"Training images: {train_count}, Validation images: {val_count}")

        raw_train_ds = tf.keras.utils.image_dataset_from_directory(
            self.TRAIN_PATH,
            image_size=(64, 64),
            batch_size=self.BATCH_SIZE,
            shuffle=True,
            seed=Config.SEED,
            label_mode="int",
        )

        raw_val_ds = tf.keras.utils.image_dataset_from_directory(
            self.VAL_PATH,
            image_size=(64, 64),
            batch_size=self.BATCH_SIZE,
            shuffle=False,
            label_mode="int",
        )

        self.train_ds = raw_train_ds.map(self._preprocess_images)
        self.val_ds   = raw_val_ds.map(self._preprocess_images)

        # done only for logging
        train_batches = math.ceil(train_count / self.BATCH_SIZE) if train_count > 0 else 0
        val_batches = math.ceil(val_count / self.BATCH_SIZE) if val_count > 0 else 0

        logger.info(f"Train batches: {train_batches}, Validation batches: {val_batches}")
        logger.info("")

    def _preprocess_images(self, images, labels):
       
        images = tf.cast(images, tf.float32) / 255.0
        return images, labels

    def _count_files(self, root):
        """
        Helper function for logging image counts.
        """
        return len(list(root.glob("*/*.jpg")))

    def _build_and_compile_model(self):

        with tf.device(self.device):
            self.model = create_tensorflow_model(num_classes=self.NUM_CLASSES)

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.LEARNING_RATE),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=["accuracy"],
        )

        logger.info("---------------- Model ----------------")
        self.model.summary(print_fn=lambda x: logger.info(x))
        logger.info("")

        logger.info("----------- Training Parameters -----------")
        logger.info(f"Device: {self.device}")
        logger.info(f"EPOCHS: {self.EPOCHS}")
        logger.info(f"BATCH_SIZE: {self.BATCH_SIZE}")
        logger.info(f"LEARNING_RATE: {self.LEARNING_RATE}")
        logger.info(f"Optimizer: {self.model.optimizer.__class__.__name__}")
        logger.info(f"Loss Function: {self.model.loss.__class__.__name__}")
        logger.info("")

    def _fit(self):

        logger.info("----------- Training -----------")
        total_start = time.time()

        self.model.fit(self.train_ds, validation_data=self.val_ds, epochs=self.EPOCHS)

        self.model.fit(self.train_ds,
            validation_data=self.val_ds,
            epochs=self.EPOCHS,
            verbose=0,
            callbacks=[TrainingLoggingCallback()],
        )

        total_elapsed = time.time() - total_start
        minutes = int(total_elapsed // 60)
        seconds = int(total_elapsed % 60)
        logger.info(f"Total training time: {minutes:02d}mm:{seconds:02d}ss")

    def _save_model(self):
        """
        save full keras model, so architecture and weights. this is how it's
        officially recommended
        """
        save_path = self.TENSORFLOW_MODEL_PATH / self.TENSORFLOW_MODEL_FILE
        self.model.save(save_path)

# ----------------------------------- for logging ----------------------------------- #
class TrainingLoggingCallback(tf.keras.callbacks.Callback):

    def on_train_begin(self, logs=None):
        self.total_epochs = self.params.get("epochs", "?")

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_start = time.time()
        self.current_epoch = epoch + 1

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}

        epoch_time = time.time() - self.epoch_start

        loss = logs.get("loss")
        acc = logs.get("accuracy") or logs.get("acc")
        val_loss = logs.get("val_loss")
        val_acc = logs.get("val_accuracy") or logs.get("val_acc")

        # Format values safely
        def fmt(v, multiplier=1.0, suffix=""):
            if v is None:
                return "n/a"
            return f"{v * multiplier:.2f}{suffix}"

        msg = (
            f"Epoch {self.current_epoch}/{self.total_epochs} | "
            f"train loss {fmt(loss)}, acc {fmt(acc, 100, '%')} | "
            f"val loss {fmt(val_loss)}, acc {fmt(val_acc, 100, '%')} | "
            f"time {epoch_time:.3f}s"
        )

        logger.info(msg)