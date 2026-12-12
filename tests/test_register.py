from copy import deepcopy
from typing import cast

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

import register
from register.transforms import (
    AffineTransform,
    AnisotropicSimilarityTransform,
    BernsteinTransform,
    PerspectiveTransform,
    RationalBernsteinTransform,
    RationalLegendreTransform,
    RigidTransform,
    SimilarityTransform,
    Transform,
)


def test_register_against_self_should_produce_identity_transformation() -> None:
    img = np.asarray(Image.open("tests/assets/temp1.jpg"))
    transform = register.register_image(img, img, AffineTransform())
    np.testing.assert_array_almost_equal(
        transform.matrix_, np.array([[0, 0], [1, 0], [0, 1]]), decimal=5
    )


def test_register_featureless_image_raises() -> None:
    template = np.asarray(Image.open("tests/assets/temp1.jpg").convert("L"))
    blank = np.full_like(template, 128)
    with pytest.raises(ValueError, match="Found 0 keypoints in the image"):
        register.register_image(blank, template, AffineTransform())


def test_keypoint_cap_keeps_every_scale() -> None:
    # Strong fine-scale keypoints would crowd weaker coarse ones out of a global cap.
    fine = [cv2.KeyPoint(float(x), 0.0, 8.0, -1, 100.0 + x) for x in range(50)]
    coarse = [cv2.KeyPoint(float(x), 0.0, 64.0, -1, 10.0 + x) for x in range(5)]

    kept = register._strongest_per_scale(fine + coarse, 20)

    assert len(kept) == 20
    assert sorted(kp.response for kp in kept if kp.size == 64) == [10, 11, 12, 13, 14]
    fine_kept = sorted(kp.response for kp in kept if kp.size == 8)
    assert fine_kept == [100.0 + x for x in range(35, 50)]  # the strongest fine ones


@pytest.mark.parametrize(
    ("transform", "min_improvement"),
    [
        (PerspectiveTransform(), 6.0),
        (AffineTransform(), 1.5),
        (RigidTransform(), 1.5),
        (SimilarityTransform(), 1.5),
        (AnisotropicSimilarityTransform(), 1.5),
        (BernsteinTransform(degrees=2), 6.0),
        (RationalBernsteinTransform(), 6.0),
        (RationalLegendreTransform(), 6.0),
    ],
)
def test_register_image1_transforms(
    images: tuple[NDArray[np.uint8], NDArray[np.uint8]],
    transform: Transform,
    min_improvement: float,
) -> None:
    image, template = images
    register.register_image(image, template, transform)
    assert np.isfinite(transform.loss_)
    registered_image = transform.warp(image, template.shape)
    method_name = type(transform).__name__.replace("Transform", "").lower()
    Image.fromarray(registered_image).save(f"registered_{method_name}.png")

    # These non-affine models can capture perspective distortion.
    # Their overlap should beat even a good affine fit (~5x unregistered).
    assert ink_dice(registered_image, template) > min_improvement * ink_dice(
        image, template
    )


def ink_dice(image: NDArray[np.uint8], template: NDArray[np.uint8]) -> float:
    image_ink, template_ink = ink_mask(image), ink_mask(template)
    return 2 * (image_ink & template_ink).sum() / (image_ink.sum() + template_ink.sum())


def ink_mask(image: NDArray[np.uint8]) -> NDArray[np.bool]:
    return cv2.adaptiveThreshold(
        image, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 35, 10
    ).astype(bool)


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_register_rescaled_copy_maps_pixel_centers(scale: float) -> None:
    template = np.asarray(Image.open("tests/assets/temp1.jpg").convert("L"))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    image = cast(
        NDArray[np.uint8],
        cv2.resize(template, None, fx=scale, fy=scale, interpolation=interpolation),
    )
    transform = register.register_image(image, template, AffineTransform())

    ys, xs = np.mgrid[0 : template.shape[0] : 256, 0 : template.shape[1] : 256]
    template_points = np.stack([xs.ravel(), ys.ravel()], axis=-1)
    normalized = (template_points / max(template.shape)).astype(np.float32)
    image_points = transform.transform_points(normalized) * max(image.shape)

    # cv2.resize aligns pixel centers: template pixel x lands on image pixel
    # (x + 0.5) * scale - 0.5.
    np.testing.assert_allclose(
        image_points, (template_points + 0.5) * scale - 0.5, atol=0.15
    )


def test_features_and_matches_compare_by_identity() -> None:
    features = register.Features(
        points=np.eye(2, dtype=np.float32),
        descriptors=np.array([[0, 0], [255, 255]], dtype=np.uint8),
    )
    matches = register.match_features(features, features)
    for result in (features, matches):
        other = deepcopy(result)
        assert result != other
        assert len({result, other}) == 2


def test_match_features_keeps_only_mutual_nearest_neighbors() -> None:
    rng = np.random.default_rng(0)
    template_descriptors = rng.integers(0, 256, (3, 64), dtype=np.uint8)
    near_copy = template_descriptors[0].copy()
    near_copy[:5] ^= 1  # 5 bits away from template descriptor 0
    # Image keypoints 0 and 1 both have template keypoint 0 as their best match;
    # only image keypoint 0 is mutual.
    image_descriptors = np.stack([
        template_descriptors[0],
        near_copy,
        template_descriptors[1],
        template_descriptors[2],
    ])
    image_keypoints = np.arange(8, dtype=np.float32).reshape(4, 2)
    template_keypoints = np.arange(6, dtype=np.float32).reshape(3, 2) + 100

    matched = register.match_features(
        register.Features(points=image_keypoints, descriptors=image_descriptors),
        register.Features(points=template_keypoints, descriptors=template_descriptors),
    )

    matches = {
        (tuple(i), tuple(t))
        for i, t in zip(matched.image_points.tolist(), matched.template_points.tolist())
    }
    expected = {
        (tuple(image_keypoints[i].tolist()), tuple(template_keypoints[t].tolist()))
        for i, t in [(0, 0), (2, 1), (3, 2)]
    }
    assert matches == expected


@pytest.mark.parametrize("n", [0, 1])
def test_matching_requires_a_runner_up_on_both_sides(n: int) -> None:
    points = np.eye(2, dtype=np.float32)
    descriptors = np.zeros((2, 32), dtype=np.uint8)
    descriptors[1] = 255
    full = register.Features(points=points, descriptors=descriptors)
    few = register.Features(points=points[:n], descriptors=descriptors[:n])

    for image, template in [(few, full), (full, few)]:
        matches = register.match_features(image, template)
        assert matches.image_points.shape == matches.template_points.shape == (0, 2)
        assert matches.weights.shape == (0,)


@pytest.mark.parametrize("width", [32, 64])
def test_match_weights_use_fraction_of_differing_bits(width: int) -> None:
    # Flip one bit per byte: the same relative distance for ORB and TEBLID.
    points = np.eye(2, dtype=np.float32)
    descriptors = np.zeros((2, width), dtype=np.uint8)
    descriptors[1] = 255
    image = register.Features(points=points, descriptors=descriptors ^ np.uint8(1))
    template = register.Features(points=points, descriptors=descriptors)

    matches = register.match_features(image, template)
    assert len(matches.weights) == 2
    np.testing.assert_allclose(
        matches.weights, np.exp(-register.MATCH_WEIGHT_DECAY / 8)
    )
