from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .common import augment_lr, get_patch_lr


class DataLoader_nyu:
    def __init__(self, args, mode):
        samples = DataLoadPreprocess(args, mode)
        distributed = getattr(args, "distributed", False)
        if mode == "train":
            self.training_samples = samples
            self.train_sampler = DistributedSampler(samples) if distributed else None
            sampler = self.train_sampler
            batch_size = args.batch_size
        else:
            self.testing_samples = samples
            self.eval_sampler = None
            if distributed:
                from utils import DistributedSamplerNoEvenlyDivisible

                self.eval_sampler = DistributedSamplerNoEvenlyDivisible(samples, shuffle=False)
            sampler = self.eval_sampler
            batch_size = 1

        self.data = DataLoader(
            samples,
            batch_size=batch_size,
            shuffle=mode == "train" and sampler is None,
            num_workers=getattr(args, "num_threads", 0),
            pin_memory=torch.cuda.is_available(),
            sampler=sampler,
        )


class DataLoadPreprocess(Dataset):
    def __init__(self, args, mode):
        if mode not in {"train", "online_eval"}:
            raise ValueError(f"Invalid NYU mode {mode!r}. Use 'train' or 'online_eval'.")
        self.train = mode == "train"
        self.scale = args.scale
        if self.scale <= 0:
            raise ValueError(f"NYU scale must be positive, got {self.scale}.")
        if self.train:
            self.patch_size = args.patch_size
            if self.patch_size <= 0 or self.patch_size % self.scale or self.patch_size % 32:
                raise ValueError(
                    f"NYU patch size {self.patch_size} must be positive and divisible by both "
                    f"32 and the scale ({self.scale})."
                )

        split = "train" if self.train else "test"
        split_path = Path(args.data_path).expanduser() / split
        if not split_path.is_dir():
            raise FileNotFoundError(f"Missing NYU split directory {split_path}. Check --data_path.")

        self.samples = []
        patterns = ("*.jpg", "*.png", f"*_{self.scale}.npy")
        for scene in sorted(split_path.iterdir()):
            if not scene.is_dir() or scene.name.startswith("."):
                continue
            rgb, depth, lr = (
                sorted(path for path in scene.glob(pattern) if path.is_file() and not path.name.startswith("."))
                for pattern in patterns
            )
            if not rgb or len(rgb) != len(depth) or len(rgb) != len(lr):
                raise ValueError(
                    f"NYU scene {scene} needs equal nonzero counts of RGB {patterns[0]}, "
                    f"GT {patterns[1]}, and LR {patterns[2]} files. "
                    f"Found RGB={len(rgb)}, GT={len(depth)}, LR={len(lr)}."
                )
            self.samples.extend(zip(rgb, depth, lr))

        if not self.samples:
            raise ValueError(f"No NYU scene directories with samples under {split_path}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, depth_path, lr_path = self.samples[index]
        image = read_image(image_path)
        depth = read_image(depth_path)
        lr = read_depth_array(lr_path)

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected a three-channel RGB image at {image_path}, got {image.shape}.")
        height, width = image.shape[:2]
        if depth.shape != (height, width):
            raise ValueError(f"Expected GT shape {(height, width)} at {depth_path}, got {depth.shape}.")
        if height % self.scale or width % self.scale:
            raise ValueError(f"RGB size {(height, width)} at {image_path} must be divisible by scale {self.scale}.")
        expected_lr = (height // self.scale, width // self.scale)
        if lr.shape != expected_lr:
            raise ValueError(f"Expected LR shape {expected_lr} at {lr_path}, got {lr.shape}.")
        if self.train:
            if self.patch_size >= min(height, width):
                raise ValueError(
                    f"NYU patch size {self.patch_size} must be smaller than both dimensions "
                    f"of {image_path}, got {(height, width)}."
                )
        elif height % 32 or width % 32:
            raise ValueError(f"Evaluation RGB size {(height, width)} at {image_path} must be divisible by 32.")

        valid = np.zeros((height, width), dtype=bool)
        valid[45:472, 43:608] = True
        depth[~valid] = 0
        depth = depth[:, :, None]
        lr = lr[:, :, None]

        if self.train:
            image, depth, lr = get_patch_lr(image, depth, lr, self.patch_size, self.scale)
            image, depth, lr = augment_lr(image, depth, lr)

        return {
            "guidance": to_tensor(image / 255.0),
            "gt": to_tensor(depth / 1000.0),
            "lr": to_tensor(lr / 1000.0),
            "name": str(image_path),
        }


def read_image(path):
    try:
        with Image.open(path) as image:
            return np.array(image)
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read NYU image {path}: {error}") from error


def read_depth_array(path):
    try:
        with path.open("rb") as file:
            array = np.load(file, allow_pickle=False)
            if not isinstance(array, np.ndarray) or array.dtype.kind not in "uif":
                raise ValueError("expected a real numeric .npy array")
            return array
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read NYU LR depth {path}: {error}") from error


def to_tensor(array):
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).float()
