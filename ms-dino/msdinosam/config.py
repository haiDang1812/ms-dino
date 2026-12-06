"""Frozen configuration for MS-DINO-SAM.

Every constant here was fixed before the reported runs and must not be changed
without re-running the whole table it feeds. The paper section each one backs is
named in its comment.

Runtime-mutable settings (``SCALES``, ``OVERLAP``, ``AMP``) stay module-level on
purpose: ablation entry points override them for one run. Always reference them
through the module (``from msdinosam import config`` then ``config.SCALES``),
never by value import, or an override will not be seen.
"""

# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
CATEGORIES = ['can', 'fabric', 'fruit_jelly', 'rice',
              'sheet_metal', 'vial', 'wallplugs', 'walnuts']

IMG_EXT = ('*.png', '*.jpg', '*.JPG', '*.jpeg', '*.bmp')

# Capture conditions of MVTec AD 2, encoded in each test filename as
# ``<index>_<condition>.png``. These are the columns of paper Table VII, in the
# order the table prints them. Consumers filter against this list, so a filename
# that does not parse to one of these is dropped rather than becoming a column.
CONDITIONS = ('regular', 'overexposed', 'underexposed',
              'shift_1', 'shift_2', 'shift_3')

# --------------------------------------------------------------------------
# Windowing — paper Table II
#   (tiles_per_side, patch_grid_per_tile)
#   fine    (3, 48) -> 25 windows @ 768^2, score grid 144^2
#   context (2, 36) ->  9 windows @ 576^2, score grid  72^2
# OVERLAP 2 = stride is half a crop, so every interior cell is seen 4 times.
# --------------------------------------------------------------------------
SCALES = [(3, 48), (2, 36)]
OVERLAP = 2

# --------------------------------------------------------------------------
# Backbone — paper §III-A
# Layer indices are given on a 12-layer scale and rescaled to the real depth,
# so [2..9] becomes [4,6,8,10,12,14,16,18] on a 24-layer ViT-L.
# --------------------------------------------------------------------------
DEFAULT_MODEL = 'v3_large'
DEFAULT_LAYERS = [2, 3, 4, 5, 6, 7, 8, 9]
DEFAULT_SAM = 'facebook/sam-vit-base'

HF_ALIASES = {
    'v3_base': 'facebook/dinov3-vitb16-pretrain-lvd1689m',
    'v3_large': 'facebook/dinov3-vitl16-pretrain-lvd1689m',
    'v3_huge': 'facebook/dinov3-vith16plus-pretrain-lvd1689m',
    'v2_base': 'facebook/dinov2-with-registers-base',
    'v2_large': 'facebook/dinov2-with-registers-large',
    'v2_giant': 'facebook/dinov2-with-registers-giant',
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# --------------------------------------------------------------------------
# Memory bank — paper §III-C
# --------------------------------------------------------------------------
CAND_SIZE = 200_000     # descriptors subsampled per scale before coreset
BANK_SIZE = 50_000      # greedy k-center output size
CORESET_DPROJ = 128     # random projection dim used by the k-center search
MAX_TRAIN = 200         # training images used to build the bank
N_VAL = 16              # held-out normals for (mu, sigma) and the threshold

# --------------------------------------------------------------------------
# Map post-processing — paper §III-D
# NOTE: the Gaussian is parameterised sigma=4 but truncated at +/-2 px, so it is
# effectively a 5x5 box filter. The operative quantity is kernel width relative
# to the 256^2 canvas, not sigma. Kept as-is because it is what produced the
# reported numbers.
# --------------------------------------------------------------------------
CANVAS = 256
SMOOTH_K, SMOOTH_SIGMA = 5, 4.0
GUIDED_EPS = 1e-3

# --------------------------------------------------------------------------
# Threshold rule — paper §III-D, tau = 1.15 * P95(held-out normal pixels)
# --------------------------------------------------------------------------
RULE_PCT, RULE_GAIN = 95.0, 1.15

# --------------------------------------------------------------------------
# SAM mask refinement — paper §III-D
# --------------------------------------------------------------------------
MIN_AREA = 400          # minimum connected-component area to become a prompt
MAX_PROMPTS = 8         # keep the 8 largest components
MAX_AREA_FRAC = 0.35    # discard a returned mask covering more than 35%

# --------------------------------------------------------------------------
# Evaluation resolution — paper §IV-A
# AUPRO depends on the resolution map and ground truth are compared at, so each
# table names its own. MVTec AD 2 is scored at 512 px, VisA and MVTec AD at 256
# px to match the protocol of the work they are compared against.
# --------------------------------------------------------------------------
EVAL_RES_AD2 = 512
EVAL_RES_CLASSIC = 256
FPR_LIMIT_AD2 = 0.05    # benchmark integration limit
FPR_LIMIT_CLASSIC = 0.30

# --------------------------------------------------------------------------
# Numerics
# --------------------------------------------------------------------------
AMP = True              # fp16 autocast in the encoder; fp32 elsewhere
ENC_BATCH = 16
SEED = 0
