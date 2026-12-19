import random


def get_patch_lr(image, depth, lr, patch_size, scale):
    height, width = image.shape[:2]
    lr_x = random.randrange((width - patch_size) // scale + 1)
    lr_y = random.randrange((height - patch_size) // scale + 1)
    x, y = lr_x * scale, lr_y * scale
    lr_size = patch_size // scale

    return (
        image[y:y + patch_size, x:x + patch_size],
        depth[y:y + patch_size, x:x + patch_size],
        lr[lr_y:lr_y + lr_size, lr_x:lr_x + lr_size],
    )


def augment_lr(image, depth, lr):
    if random.random() < 0.5:
        image = image[:, ::-1].copy()
        depth = depth[:, ::-1].copy()
        lr = lr[:, ::-1].copy()
    if random.random() < 0.5:
        image = image[::-1].copy()
        depth = depth[::-1].copy()
        lr = lr[::-1].copy()
    return image, depth, lr
