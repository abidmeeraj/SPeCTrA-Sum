# Model constants
IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
DEFAULT_IMAGE_TOKEN = "<image>"

# Image anchor pattern: <IMG1>, <IMG2>, ...
import re

IMG_ANCHOR_PATTERN = re.compile(r"<IMG(\d+)>")
