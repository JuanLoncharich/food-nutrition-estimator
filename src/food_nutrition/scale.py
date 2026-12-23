"""Put a photo at the scale the model was trained on, from the real size of the plate.

Every atlas photo was shot with one fixed studio setup, so the model only ever saw food at one scale:
a "Plato playo grande" spans ~318 of the 448 pixels of the model's input, centred. If the user says
how wide their plate is (cm) and where it is in the photo, we cut and resize the photo so that each
centimetre gets the same number of pixels as in the atlas, centred on the plate.

The atlas plate's real size is not documented: ~23 cm is estimated from the fork in the same photos
(~19.5 cm long, foreshortened by the ~41 degree view; bitácora §3.19). An error there only scales all
grams by one constant factor, which the user's weighed plates can calibrate later.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from food_nutrition.model_a.data import IMG_HW

ATLAS_PLATE_PX = 318.0   # width of the atlas "Plato playo grande" in the model's 448-px-wide input
ATLAS_PLATE_CM = 23.0    # its estimated real diameter
PX_PER_CM = ATLAS_PLATE_PX / ATLAS_PLATE_CM


@dataclass
class Plate:
    """Where the plate is in the (upright) photo, in photo pixels, and its real diameter."""
    cx: float
    cy: float
    width_px: float  # horizontal diameter in the photo (at 45 degrees the plate is an ellipse: its width)
    cm: float


def border_colour(a: np.ndarray) -> tuple[int, int, int]:
    b = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
    return tuple(int(v) for v in np.median(b, 0))


def window(plate: Plate) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) in photo pixels of the 4:3 window that puts the plate at the atlas scale, centred."""
    h, w = IMG_HW
    per_px = PX_PER_CM * plate.cm / plate.width_px  # model pixels per photo pixel
    ww, wh = w / per_px, h / per_px
    return plate.cx - ww / 2, plate.cy - wh / 2, plate.cx + ww / 2, plate.cy + wh / 2


def canonical_crop(photo: Image.Image, plate: Plate) -> np.ndarray:
    """RGB uint8 at IMG_HW, the photo seen at the atlas scale; outside the photo is the border colour."""
    im = photo.convert("RGB")
    x0, y0, x1, y1 = window(plate)
    fill = border_colour(np.asarray(im))
    # PIL's crop pads outside the image with black; paste onto the border colour instead
    canvas = Image.new("RGB", (max(1, round(x1 - x0)), max(1, round(y1 - y0))), fill)
    canvas.paste(im, (round(-x0), round(-y0)))
    h, w = IMG_HW
    return np.array(canvas.resize((w, h), Image.Resampling.BILINEAR, reducing_gap=None))


def zoom_factor(plate: Plate, photo_w: int, photo_h: int) -> float:
    """How much closer (> 1) or farther (< 1) the canonical view is than the plain centre crop."""
    h, w = IMG_HW
    crop_w = photo_h * w / h if photo_w / photo_h > w / h else photo_w
    plain = w / crop_w  # model pixels per photo pixel in the plain crop
    return PX_PER_CM * plate.cm / plate.width_px / plain
