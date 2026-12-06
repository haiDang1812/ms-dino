"""Dataset layout handling.

Two layouts are supported with one code path, because the transfer experiment of
paper §V runs the identical pipeline on all three datasets:

    MVTec AD 2   {cat}/train/good
                 {cat}/test_public/{good,bad}
                 {cat}/test_public/ground_truth/bad/<stem>_mask.png

    VisA / AD    {cat}/train/good
                 {cat}/test/{good,bad}
                 {cat}/ground_truth/bad/<stem>.png
"""
import glob
import os

import numpy as np
from PIL import Image

from . import config

Image.MAX_IMAGE_PIXELS = None


def list_images(directory, extensions=None):
    """Sorted image paths directly inside ``directory``."""
    extensions = config.IMG_EXT if extensions is None else extensions
    return sorted(sum([glob.glob(os.path.join(directory, e))
                       for e in extensions], []))


def capture_condition(path):
    """Condition recorded in the filename — 'regular', 'shift_1', ... (Table VII)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return stem.split('_', 1)[1] if '_' in stem else 'unknown'


def default_test_split(root):
    """Name of the split directory to score when the caller names none.

    Returns the directory *name*, not paths — ``find_test_split`` returns those.
    MVTec AD 2 keeps the labelled split in ``test_public``; VisA and MVTec AD
    use ``test``. The private AD 2 splits are never a default: they have no
    ground truth, so scoring them locally produces nothing to check.
    """
    for name in ('test_public', 'test'):
        if os.path.isdir(os.path.join(root, name)):
            return name
    raise FileNotFoundError(
        f'{root}: no test_public/ or test/ directory. Name the split '
        f'explicitly with --splits.')


def find_test_split(root):
    """Return ``(bad_paths, good_paths, gt_for)`` for either layout."""
    if os.path.isdir(os.path.join(root, 'test_public')):
        bad = list_images(os.path.join(root, 'test_public', 'bad'))
        good = list_images(os.path.join(root, 'test_public', 'good'))

        def gt_for(p):
            return p.replace('/bad/', '/ground_truth/bad/').replace('.png', '_mask.png')
    else:
        bad = list_images(os.path.join(root, 'test', 'bad'))
        good = list_images(os.path.join(root, 'test', 'good'))

        def gt_for(p):
            stem = os.path.splitext(os.path.basename(p))[0]
            for ext in ('.png', '.PNG', '.jpg'):
                candidate = os.path.join(root, 'ground_truth', 'bad', stem + ext)
                if os.path.exists(candidate):
                    return candidate
            return None
    return bad, good, gt_for


def split_train(root, max_train=None, n_val=None):
    """Split ``train/good`` into bank images and held-out normals.

    The held-out set is what (mu, sigma) and the threshold are measured on. It
    never overlaps the bank images, which is the whole point: the calibration is
    anchored to normal data the bank has not memorised.
    """
    max_train = config.MAX_TRAIN if max_train is None else max_train
    n_val = config.N_VAL if n_val is None else n_val
    train = list_images(os.path.join(root, 'train', 'good'))
    if not train:
        return [], []
    if max_train and len(train) > max_train + n_val:
        return train[:max_train], train[max_train:max_train + n_val]
    return train[:-n_val], train[-n_val:]


def load_mask(gt_path, shape_hw):
    """Ground-truth mask as bool at native resolution; zeros when absent."""
    if not gt_path or not os.path.exists(gt_path):
        return np.zeros(shape_hw, bool)
    return np.asarray(Image.open(gt_path).convert('L')) > 127


def resize_mask(mask, res, mode=Image.NEAREST):
    """Downsample a bool mask for metric computation at ``res`` x ``res``."""
    img = Image.fromarray(mask.astype(np.uint8) * 255).resize((res, res), mode)
    return np.asarray(img) > 127


def discover_categories(data_root):
    """Category directories that contain a ``train`` folder."""
    return sorted(d for d in os.listdir(data_root)
                  if os.path.isdir(os.path.join(data_root, d, 'train')))
