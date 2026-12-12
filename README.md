# Image registration

```python
import math
import cv2
from register import register_image
from register.transforms import PerspectiveTransform

image = cv2.imread("image.png", cv2.IMREAD_GRAYSCALE)
template = cv2.imread("template.png", cv2.IMREAD_GRAYSCALE)
transform = register_image(image, template, PerspectiveTransform())
if not math.isfinite(transform.loss_):
    raise ValueError("Invalid registration")
cv2.imwrite("registered.png", transform.warp(image, template.shape))
```

Lower `loss_` is better. `transform_points(points)` maps template to image
coordinates, each normalized by its own longest side.

```bash
pip install -e '.[cli]'
register-image image.png template.png --out registered.png --blend blend.png
register-image --help
```
