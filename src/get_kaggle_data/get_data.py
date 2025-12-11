import subprocess
from pathlib import Path
import random, shutil
from PIL import Image, UnidentifiedImageError

import logging
logger = logging.getLogger(__name__)


class DataPreperation:
    def __init__(self):

        self.PROJECT_ROOT = Path.cwd()
        self.DOWNLOAD_DIR = (self.PROJECT_ROOT / "Data").resolve()
        self.DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
        
        self.KAGGLE_CRED_PATH = Path.home() / ".kaggle" / "kaggle.json"
        self.DATASET_NAME = "bhavikjikadara/dog-and-cat-classification-dataset"

        self.SRC_ROOT = self.DOWNLOAD_DIR / "PetImages"
        self.DST_ROOT = self.DOWNLOAD_DIR

        self.TEST_RATIO = 0.1
        self.VAL_RATIO = 0.1

    def download_dataset_from_kaggle(self):
        """
        Download cats and dogs dataset from Kaggle:
        https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset
        """

        if not self._check_kaggle_credentials():
            return None

        logger.info(f"Downloading dataset '{self.DATASET_NAME}' to:\n{self.DOWNLOAD_DIR}")

        try:
            subprocess.run(
                [
                    "kaggle", "datasets", "download",
                    "-d", self.DATASET_NAME,
                    "-p", str(self.DOWNLOAD_DIR),
                    "--unzip",
                ],
                check=True,
            )
            logger.info("Dataset downloaded and extracted successfully.")
        except subprocess.CalledProcessError:
            logger.error("Failed to download dataset from Kaggle.", exc_info=True)

    def _check_kaggle_credentials(self):
        """
        Helper function to let user know if no Kaggle credentials are found.
        """

        if not self.KAGGLE_CRED_PATH.exists():
            logger.error("Kaggle API credentials not found.")
            logger.error(f"Expected file: {self.KAGGLE_CRED_PATH}")
            logger.info(
                "\nTo fix this:\n"
                "1. Go to https://www.kaggle.com/settings/account\n"
                "2. Scroll to 'API' section and click 'Create New Token'\n"
                "3. Move the downloaded kaggle.json file to this location:\n"
                f"   {self.KAGGLE_CRED_PATH}\n"
                "\nThen re-run this command."
            )
            return False
        return True

    def split_data(self, seed=42):
        """
        Split data into 80% train, 10% val, 10% test.
        """
        random.seed(seed)

        for split in ("train", "val", "test"):
            for cls in ("Cat", "Dog"):
                (self.DST_ROOT / split / cls).mkdir(parents=True, exist_ok=True)

        for cls in ("Cat", "Dog"):
            files = list((self.SRC_ROOT / cls).glob("*.jpg"))
            random.shuffle(files)

            n = len(files)
            n_test = int(n * self.TEST_RATIO)
            n_val = int(n * self.VAL_RATIO)
            n_train = n - n_val - n_test

            splits = {
                "train": files[:n_train],
                "val": files[n_train:n_train + n_val],
                "test": files[n_train + n_val:],
            }

            for split, items in splits.items():
                for src in items:
                    dst = self.DST_ROOT / split / cls / src.name
                    shutil.move(src, dst)

            logger.info(f"[{cls}] total={n} -> train={n_train}, val={n_val}, test={n_test}")

        shutil.rmtree(self.SRC_ROOT)

        logger.info(f"Split complete. Data moved to: {self.DST_ROOT}")

    def clean_data(self):
        """
        remove corrupted images. drop images with nsupported channel counts.
        reencode valid images as clean RGB JPEGs to strip extraneous bytes
        """

        total_removed = 0
        total_fixed = 0

        for split_dir in ("train", "val", "test"):
            for cls in ("Cat", "Dog"):
                folder = self.DST_ROOT / split_dir / cls
                if not folder.exists():
                    continue

                for img_path in folder.glob("*.jpg"):
                    try:
                        # open and load to trigger any decode errors
                        with Image.open(img_path) as img:
                            img.load()

                            # remove images with unusual channel counts
                            n_channels = len(img.getbands())
                            if n_channels not in (1, 3, 4):
                                total_removed += 1
                                logger.warning(
                                    f"Removing image with unsupported channel count "
                                    f"({n_channels}) at: {img_path}"
                                )
                                img_path.unlink(missing_ok=True)
                                continue

                            # reencode to a clean JPEG to strip extraneous bytes
                            img = img.convert("RGB")
                            img.save(img_path, format="JPEG", quality=95)
                            total_fixed += 1

                    except (UnidentifiedImageError, OSError, IOError, ValueError):
                        total_removed += 1
                        logger.warning(f"Removing corrupted file: {img_path}")
                        img_path.unlink(missing_ok=True)

        logger.info( f"Data cleanup complete. Removed {total_removed} corrupted/invalid files, "
                    f"re-encoded {total_fixed} images.")
