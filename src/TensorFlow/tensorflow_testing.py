import tensorflow as tf
from config import Config

import logging
logger = logging.getLogger(__name__)

class TensorFlowTester(Config):

    def __init__(self):
        self.TEST_PATH = Config.TEST_PATH
        self.TENSORFLOW_MODEL_PATH = Config.TENSORFLOW_MODEL_PATH
        self.TENSORFLOW_MODEL_FILE = Config.TENSORFLOW_MODEL_FILE

        self.BATCH_SIZE = Config.BATCH_SIZE
        self.device = Config.TENSORFLOW_DEVICE

        self.model = None
        self.test_ds = None
        self.model_path = self.TENSORFLOW_MODEL_PATH / self.TENSORFLOW_MODEL_FILE

    def workflow(self):

        logger.info("TensorFlow Testing")
        logger.info("")

        self._check_for_prerequisites()
        self._prepare_data()
        self._load_model()
        self._test()

        return None

    def _check_for_prerequisites(self):

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"TensorFlow model not found in: {self.model_path}. Run --tf_train first."
            )

    def _prepare_data(self):

        test_ds = tf.keras.utils.image_dataset_from_directory(
            self.TEST_PATH,
            image_size=(64, 64),
            batch_size=self.BATCH_SIZE,
            shuffle=False,
            label_mode="int",
        )

        self.test_ds = (
            test_ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y))
            .prefetch(buffer_size=tf.data.AUTOTUNE)
        )

    def _load_model(self):

        with tf.device(self.device):
            self.model = tf.keras.models.load_model(self.model_path)

        logger.info("---------------- Loaded Model ----------------")
        self.model.summary(print_fn=lambda x: logger.info(x))
        logger.info("")

    def _test(self):

        logger.info("---------------- Test Result ----------------")

        results = self.model.evaluate(self.test_ds, verbose=0)
        loss, acc = results[0], results[1]
        logger.info(f"Test loss: {loss:.4f}, Test accuracy: {acc * 100:.2f}%")

        return results
