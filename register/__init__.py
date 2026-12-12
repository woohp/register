import itertools
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from .transforms import Transform

TARGET_MAX_SIZE = 1_200
MAX_KEYPOINTS = 2_000  # BRISK keypoints kept per image, shared across scales
# Hamming-distance margins (in bits) by which a match must beat the runner-up:
# an image keypoint's best template match must be clearly better than its second best,
# and a template keypoint's best image match must be unique.
IMAGE_MATCH_MARGIN = 10
TEMPLATE_MATCH_MARGIN = 1
MATCH_WEIGHT_DECAY = 20

f32Array = NDArray[np.float32]
u8Array = NDArray[np.uint8]


@dataclass(kw_only=True, frozen=True, eq=False)
class Features:
    """Normalized (x, y) points and their binary descriptors, one row per point."""

    points: f32Array
    descriptors: u8Array


@dataclass(kw_only=True, frozen=True, eq=False)
class Matches:
    """Corresponding normalized points and weights, best matches first.

    Pass template points first to `fit`, then image points and weights.
    """

    image_points: f32Array
    template_points: f32Array
    weights: f32Array


def register_image[T: Transform](image: u8Array, template: u8Array, transform: T) -> T:
    """Fit `transform` to map template coordinates to image coordinates and return it.

    Read `transform.loss_` to reject bad registrations, and `transform.warp` to align
    the image to the template.
    """
    image_features = detect_features(image)
    reference = detect_features(template)
    transform._check_enough("keypoints in the image", len(image_features.points))
    transform._check_enough("keypoints in the template", len(reference.points))

    matches = match_features(image_features, reference)
    return transform.fit(matches.template_points, matches.image_points, matches.weights)


def resize_and_blur(image: u8Array) -> u8Array:
    image = aspect_aware_resize(image, TARGET_MAX_SIZE)
    # A 3x3 kernel truncates the sigma=2 Gaussian to nearly box-blur weights of about
    # (0.32, 0.36, 0.32), so the kernel size caps the blur strength. Changing either the
    # kernel size or sigma would shift detection results.
    return cast(u8Array, cv2.GaussianBlur(image, ksize=(3, 3), sigmaX=2.0, sigmaY=2.0))


def aspect_aware_resize(image: u8Array, max_size: float) -> u8Array:
    ratio = max_size / max(image.shape[:2])
    interpolation = cv2.INTER_AREA if ratio < 1 else cv2.INTER_CUBIC
    return cast(u8Array, cv2.resize(image, (0, 0), None, ratio, ratio, interpolation))


def detect_features(image: u8Array) -> Features:
    """Detect features with points normalized by the image's longest side."""
    detector = cv2.xfeatures2d.BRISK.create(octaves=5)
    # 5.0 is OpenCV's documented TEBLID sampling scale for BRISK keypoints.
    extractor = cv2.xfeatures2d.TEBLID.create(5.0, cv2.xfeatures2d.TEBLID_SIZE_512_BITS)

    return _detect_features(image, detector, extractor)


def _detect_features(
    image: u8Array, detector: cv2.Feature2D, extractor: cv2.Feature2D
) -> Features:
    max_size = max(image.shape[:2])
    small_image = resize_and_blur(image)
    keypoints: Sequence[cv2.KeyPoint] = _strongest_per_scale(
        detector.detect(small_image, None), MAX_KEYPOINTS
    )
    keypoints, descriptors = extractor.compute(small_image, keypoints)

    if not keypoints:  # descriptors is None rather than an empty array in this case
        no_descriptors = np.empty((0, extractor.descriptorSize()), dtype=np.uint8)
        return Features(
            points=np.empty((0, 2), dtype=np.float32), descriptors=no_descriptors
        )

    keypoints_array = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    # cv2.resize aligns pixel centers, so a small-image coordinate maps back as
    # (x + 0.5) / ratio - 0.5.
    ratio = TARGET_MAX_SIZE / max_size
    keypoints_array = ((keypoints_array + 0.5) / ratio - 0.5) / max_size
    return Features(points=keypoints_array, descriptors=cast(u8Array, descriptors))


def _strongest_per_scale(
    keypoints: Sequence[cv2.KeyPoint], limit: int
) -> list[cv2.KeyPoint]:
    """Keep up to `limit` keypoints, taking turns across scales, strongest first.

    Scales are octaves of keypoint size. Responses are not comparable across scales,
    and keeping the strongest overall can drop whole scales: when the page is much
    smaller in the photo than in the template, exactly the coarse template keypoints
    that match it.
    """
    by_scale: defaultdict[int, list[cv2.KeyPoint]] = defaultdict(list)
    for keypoint in sorted(keypoints, key=lambda kp: kp.response, reverse=True):
        by_scale[round(math.log2(keypoint.size))].append(keypoint)
    rounds = itertools.zip_longest(*by_scale.values())
    taken = (
        keypoint
        for round_ in rounds
        for keypoint in sorted(
            (kp for kp in round_ if kp is not None),
            key=lambda kp: kp.response,
            reverse=True,
        )
    )
    return list(itertools.islice(taken, limit))


def match_features(image: Features, template: Features) -> Matches:
    """Match binary descriptors in both directions, best matches first.

    Both margins need a runner-up. Fewer than two descriptors on either side
    yields no matches.
    """
    if min(len(image.descriptors), len(template.descriptors)) < 2:
        return _no_matches()

    # Each keypoint's two nearest neighbors on the other side, closest first.
    image_top2_distances, image_top2 = _hamming_top2(
        image.descriptors, template.descriptors
    )
    template_top2_distances, template_top2 = _hamming_top2(
        template.descriptors, image.descriptors
    )

    image_gap = image_top2_distances[:, 1] - image_top2_distances[:, 0]
    template_gap = template_top2_distances[:, 1] - template_top2_distances[:, 0]
    image_unambiguous = image_gap >= IMAGE_MATCH_MARGIN
    template_unambiguous = template_gap >= TEMPLATE_MATCH_MARGIN

    # Keep mutual nearest neighbors only, so every template keypoint is matched at
    # most once. Tie-breaking cannot change the result: a tie for the nearest
    # neighbor leaves a gap of 0, which fails both margins.
    best_template = image_top2[:, 0]
    mutual = template_top2[best_template, 0] == np.arange(len(image.descriptors))
    keep_image = image_unambiguous & mutual & template_unambiguous[best_template]

    matched_template = best_template[keep_image]
    distances = image_top2_distances[keep_image, 0].astype(np.float32)
    weights = _match_weights(distances, image.descriptors.shape[1])

    image_points = image.points[keep_image]
    template_points = template.points[matched_template]

    order = np.argsort(weights)[::-1]
    image_points = image_points[order]
    template_points = template_points[order]
    weights = weights[order]

    image_points.flags.writeable = False
    template_points.flags.writeable = False
    weights.flags.writeable = False

    return Matches(
        image_points=image_points, template_points=template_points, weights=weights
    )


def _match_weights(distances: f32Array, descriptor_bytes: int) -> f32Array:
    """Decay by the fraction of differing bits, independent of descriptor width."""
    return np.exp(distances * (-MATCH_WEIGHT_DECAY / (8 * descriptor_bytes)))


def _no_matches() -> Matches:
    empty = np.empty((0, 2), dtype=np.float32)
    return Matches(
        image_points=empty, template_points=empty, weights=np.empty(0, dtype=np.float32)
    )


def _hamming_top2(
    query: u8Array, train: u8Array
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Hamming distances to, and indices of, each query's two nearest train rows."""
    distances, indices = cv2.batchDistance(
        query, train, cv2.CV_32S, normType=cv2.NORM_HAMMING, K=2
    )
    return cast(NDArray[np.int32], distances), cast(NDArray[np.int32], indices)
