"""Compare register's matching and fitting with OpenCV's on SmartDoc 2015 Challenge 1.

Every sampled video frame is registered to its known template (the `02-edited` model
image), and each warp is compared with the ground-truth homography given by the
annotated page corners. Keypoints and descriptors come from a shared front end (a
binary detector and descriptor), so pipelines differ only in matching and estimation:
register's `match_features` and transforms against OpenCV's ratio-test matching and
`findHomography`. Every matcher is also paired with every estimator, which shows
whether a difference comes from the matching or from the estimation.

Get the data from https://github.com/jchazalon/smartdoc15-ch1-dataset (release v2.0.0)
and extract `frames.tar.gz` and `models.tar.gz` into `frames/` and `models/` under
--data.

Per frame, front end, matcher and estimator, it records: the mean error over a grid on
the page, in frame pixels; the official IoU of the page quadrilateral in document
space; a confidence score (higher is more confident: `-loss_` for register, the inlier
count for OpenCV); and the estimation time. Per frame, front end and matcher, it
records the number of matches, how many agree with the ground truth, and the time to
detect, describe and match (template features excluded, since a real system
precomputes them).
"""

import argparse
import csv
import gzip
import math
import operator
import time
from collections.abc import Callable
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

import register
from register import Features, Matches
from register.transforms import BernsteinTransform, PerspectiveTransform, Transform

Points = NDArray[np.float64]
Warp = Callable[[Points], Points]
f32Array = NDArray[np.float32]
u8Array = NDArray[np.uint8]

GRID_SIZE = 20
# A match agrees with the ground truth if it lands within this many frame pixels of
# where the true homography maps its template point.
CORRECT_MATCH_DISTANCE = 10.0
# By `model_subid` (0-4 within each document type): the first three documents of each
# type are for tuning and the last two for reporting, so tuned settings are never
# scored on the documents (or videos) they were tuned on.
SPLITS = {"tune": {0, 1, 2}, "test": {3, 4}, "all": {0, 1, 2, 3, 4}}


def _brisk(image: u8Array) -> Features:
    brisk = cv2.xfeatures2d.BRISK.create(octaves=5)
    return register._detect_features(image, brisk, brisk)


def _orb(image: u8Array) -> Features:
    # Let ORB cap each pyramid level rather than taking the strongest across levels.
    orb = cv2.ORB.create(nfeatures=register.MAX_KEYPOINTS)
    return register._detect_features(image, orb, orb)


FRONT_ENDS: dict[str, Callable[[u8Array], Features]] = {
    "brisk+teblid": register.detect_features,
    "brisk": _brisk,
    "orb": _orb,
}
REGISTER_ESTIMATORS: dict[str, Callable[[], Transform]] = {
    "register perspective": PerspectiveTransform,
    "register bernstein2": lambda: BernsteinTransform(degrees=2),
}
OPENCV_ESTIMATORS = {
    "opencv ransac": cv2.RANSAC,
    "opencv magsac": cv2.USAC_MAGSAC,
    "opencv accurate": cv2.USAC_ACCURATE,
    "opencv prosac": cv2.USAC_PROSAC,  # samples in match order, like register
}
RATIO_TEST = 0.75  # Lowe's ratio test, OpenCV's usual matching
INLIER_THRESHOLD = 3.0  # pixels at the detection scale (longest side TARGET_MAX_SIZE)
FIT_FIELDS = [
    "frame",
    "background",
    "features",
    "matcher",
    "estimator",
    "error",
    "iou",
    "score",
    "seconds",
]
MATCH_FIELDS = [
    "frame",
    "background",
    "features",
    "matcher",
    "matches",
    "correct",
    "seconds",
]


@dataclass(frozen=True)
class Case:
    frame: str
    model: str
    background: str
    corners: tuple[float, ...]  # tl, bl, br, tr as x, y pairs in frame pixels


@dataclass
class Template:
    image: u8Array
    corners: Points  # page corners in template pixels, ordered like Case.corners
    features: dict[str, Features]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--data", type=Path, default=Path.home() / "datasets/smartdoc15-ch1"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="output prefix for the result CSVs"
    )
    parser.add_argument("--split", choices=SPLITS, default="tune")
    parser.add_argument("--step", type=int, default=10, help="use every n-th frame")
    parser.add_argument("--limit", type=int, help="stop after this many frames")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    cases = load_cases(args.data, SPLITS[args.split], args.step)[: args.limit]
    print(f"{len(cases)} frames, split {args.split}")
    fits_path, matches_path = _paths(args.out)
    with (
        fits_path.open("w", newline="") as fits_file,
        matches_path.open("w", newline="") as matches_file,
        Pool(args.workers, _init_worker, (args.data,)) as pool,
    ):
        fits = csv.DictWriter(fits_file, FIT_FIELDS)
        matches = csv.DictWriter(matches_file, MATCH_FIELDS)
        fits.writeheader()
        matches.writeheader()
        results = pool.imap_unordered(evaluate, cases, chunksize=4)
        for i, (fit_rows, match_rows) in enumerate(results, 1):
            fits.writerows(fit_rows)
            matches.writerows(match_rows)
            if i % 100 == 0:
                print(f"{i}/{len(cases)}", flush=True)
    summarize(args.out)


def _paths(prefix: Path) -> tuple[Path, Path]:
    return prefix.with_name(f"{prefix.name}-fits.csv"), prefix.with_name(
        f"{prefix.name}-matches.csv"
    )


def load_cases(data: Path, documents: set[int], step: int) -> list[Case]:
    with gzip.open(data / "frames" / "metadata.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    return [
        Case(
            frame=row["image_path"],
            model=row["model_name"],
            background=row["bg_name"],
            corners=tuple(
                float(row[f"{c}_{xy}"]) for c in ("tl", "bl", "br", "tr") for xy in "xy"
            ),
        )
        for row in rows
        if int(row["model_subid"]) in documents
        and (int(row["frame_index"]) - 1) % step == 0
    ]


_data: Path
_templates: dict[str, Template] = {}


def _init_worker(data: Path) -> None:
    global _data
    _data = data
    cv2.setNumThreads(1)  # parallelism comes from the worker processes


def evaluate(case: Case) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    frame = cast(
        u8Array, cv2.imread(str(_data / "frames" / case.frame), cv2.IMREAD_GRAYSCALE)
    )
    template = _template(case.model)
    truth = cast(
        NDArray[np.float64],
        cv2.getPerspectiveTransform(
            template.corners.astype(np.float32),
            np.array(case.corners, dtype=np.float32).reshape(4, 2),
        ),
    )
    frame_size, template_size = max(frame.shape), max(template.image.shape)
    common = {"frame": case.frame, "background": case.background}

    fit_rows, match_rows = [], []
    for features, detect in FRONT_ENDS.items():
        start = time.perf_counter()
        frame_features = detect(frame)
        detection = time.perf_counter() - start
        for matcher, match in MATCHERS.items():
            start = time.perf_counter()
            matches = match(frame_features, template.features[features])
            seconds = detection + time.perf_counter() - start

            # Matches in pixels; the transforms fit in normalized coordinates.
            frame_pixels = matches.image_points.astype(np.float64) * frame_size
            template_pixels = matches.template_points.astype(np.float64) * template_size
            correct = 0
            if len(template_pixels):  # perspectiveTransform returns None for no points
                expected = cv2.perspectiveTransform(template_pixels[None], truth)[0]
                distances = np.linalg.norm(frame_pixels - expected, axis=-1)
                correct = int((distances < CORRECT_MATCH_DISTANCE).sum())
            run = {**common, "features": features, "matcher": matcher}
            match_rows.append({
                **run,
                "matches": len(matches.image_points),
                "correct": correct,
                "seconds": seconds,
            })

            for estimator, warp, score, seconds in [
                *_register_fits(matches, template_size, frame_size),
                *_opencv_fits(template_pixels, frame_pixels, frame_size),
            ]:
                error, iou = score_warp(warp, truth, template)
                fit_rows.append({
                    **run,
                    "estimator": estimator,
                    "error": error,
                    "iou": iou,
                    "score": score,
                    "seconds": seconds,
                })
    return fit_rows, match_rows


def _template(model: str) -> Template:
    if model not in _templates:
        path = _data / "models" / "02-edited" / f"{model}.png"
        image = cast(u8Array, cv2.imread(str(path), cv2.IMREAD_GRAYSCALE))
        height, width = image.shape
        # Pixel centers sit at integer coordinates, so the page edges are half a pixel
        # beyond the outermost centers.
        x0, y0, x1, y1 = -0.5, -0.5, width - 0.5, height - 0.5
        _templates[model] = Template(
            image=image,
            corners=np.array([[x0, y0], [x0, y1], [x1, y1], [x1, y0]]),
            features={name: detect(image) for name, detect in FRONT_ENDS.items()},
        )
    return _templates[model]


def ratio_match(frame_features: Features, template_features: Features) -> Matches:
    """Nearest neighbors that pass Lowe's ratio test, best ratio first."""
    if min(len(frame_features.points), len(template_features.points)) < 2:
        return register._no_matches()
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
        frame_features.descriptors, template_features.descriptors, k=2
    )
    kept = [
        (best.distance / second.distance, best)
        for best, second in pairs
        if best.distance < RATIO_TEST * second.distance
    ]
    kept.sort(key=operator.itemgetter(0))
    best_matches = [m for _, m in kept]
    frame_index = np.array([m.queryIdx for m in best_matches], dtype=np.int64)
    template_index = np.array([m.trainIdx for m in best_matches], dtype=np.int64)
    distances = np.array([m.distance for m in best_matches], dtype=np.float32)
    weights = register._match_weights(distances, frame_features.descriptors.shape[1])
    return Matches(
        image_points=frame_features.points[frame_index],
        template_points=template_features.points[template_index],
        weights=weights,
    )


MATCHERS: dict[str, Callable[[Features, Features], Matches]] = {
    "register": register.match_features,
    "ratio": ratio_match,
}


Result = tuple[str, Warp | None, float, float]  # estimator, warp, score, seconds


def _register_fits(
    matches: Matches,
    template_size: int,
    frame_size: int,
) -> list[Result]:
    results: list[Result] = []
    for estimator, make in REGISTER_ESTIMATORS.items():
        transform = make()
        if len(matches.image_points) < transform.min_samples:
            results.append((estimator, None, -math.inf, 0.0))
            continue
        start = time.perf_counter()
        transform.fit(matches.template_points, matches.image_points, matches.weights)
        seconds = time.perf_counter() - start
        warp = _register_warp(transform, template_size, frame_size)
        results.append((estimator, warp, -transform.loss_, seconds))
    return results


def _register_warp(transform: Transform, template_size: int, frame_size: int) -> Warp:
    def warp(points: Points) -> Points:
        normalized = (points / template_size).astype(np.float32)
        mapped = transform.transform_points(normalized)
        return mapped.astype(np.float64) * frame_size

    return warp


def _opencv_fits(source: Points, target: Points, frame_size: int) -> list[Result]:
    threshold = INLIER_THRESHOLD * frame_size / register.TARGET_MAX_SIZE
    results: list[Result] = []
    for estimator, method in OPENCV_ESTIMATORS.items():
        if len(source) < 4:
            results.append((estimator, None, -math.inf, 0.0))
            continue
        start = time.perf_counter()
        # The stubs say H is always an array, but OpenCV returns None when it fails.
        H, mask = cast(
            tuple[NDArray[np.float64] | None, NDArray[np.uint8]],
            cv2.findHomography(
                source, target, method, threshold, maxIters=10_000, confidence=0.999
            ),
        )
        seconds = time.perf_counter() - start
        if H is None:
            results.append((estimator, None, -math.inf, seconds))
        else:
            results.append((estimator, _homography_warp(H), float(mask.sum()), seconds))
    return results


def _homography_warp(H: NDArray[np.float64]) -> Warp:
    return lambda points: cv2.perspectiveTransform(points[None], H)[0]


def score_warp(
    warp: Warp | None, truth: NDArray[np.float64], template: Template
) -> tuple[float, float]:
    """Mean grid error in frame pixels, and the page IoU in document space."""
    if warp is None:
        return math.inf, 0.0
    (x0, y0), (x1, y1) = template.corners[0], template.corners[2]
    xs, ys = np.meshgrid(np.linspace(x0, x1, GRID_SIZE), np.linspace(y0, y1, GRID_SIZE))
    grid = np.stack([xs.ravel(), ys.ravel()], axis=-1)
    with np.errstate(all="ignore"):
        mapped = warp(grid)
    expected = cv2.perspectiveTransform(grid[None], truth)[0]
    error = float(np.linalg.norm(mapped - expected, axis=-1).mean())
    if not math.isfinite(error):
        return math.inf, 0.0

    # Official metric: project the predicted page into document space and compare it
    # with the page rectangle.
    predicted = cv2.perspectiveTransform(
        warp(template.corners)[None], np.linalg.inv(truth)
    )[0]
    predicted = predicted.astype(np.float32)
    if not cv2.isContourConvex(predicted):
        return error, 0.0
    page = template.corners.astype(np.float32)
    intersection, _ = cv2.intersectConvexConvex(predicted, page)
    union = cv2.contourArea(predicted) + cv2.contourArea(page) - intersection
    return error, float(intersection / union)


def summarize(prefix: Path, threshold: float = 10.0) -> None:
    """Print match quality, each pipeline's results, and the paired comparison."""
    fits_path, matches_path = _paths(prefix)
    with fits_path.open() as f:
        fits = list(csv.DictReader(f))
    with matches_path.open() as f:
        matches = list(csv.DictReader(f))

    print("\nmatches (medians per frame; 'hopeless': fewer than 4 correct matches)")
    columns = ["matches", "correct", "hopeless", "ms"]
    print(f"{'features':16}{'matcher':12}" + "".join(f"{c:>10}" for c in columns))
    for features in FRONT_ENDS:
        for matcher in MATCHERS:
            rows = [
                r
                for r in matches
                if r["features"] == features and r["matcher"] == matcher
            ]
            count = np.array([int(row["matches"]) for row in rows])
            correct = np.array([int(row["correct"]) for row in rows])
            seconds = np.array([float(row["seconds"]) for row in rows])
            values = [
                f"{np.median(count):.0f}",
                f"{np.median(correct):.0f}",
                f"{(correct < 4).mean():.1%}",
                f"{1000 * np.median(seconds):.0f}",
            ]
            print(f"{features:16}{matcher:12}" + "".join(f"{v:>10}" for v in values))

    print(f"\nestimates (failure: mean grid error > {threshold:g} frame pixels)")
    columns = ["n", "fail", "median", "p90 ok", "IoU", "AUC", "fit ms"]
    header = f"{'features':16}{'matcher':12}{'estimator':24}"
    print(header + "".join(f"{c:>8}" for c in columns))
    failed: dict[tuple[str, str, str], dict[str, bool]] = {}
    for features in FRONT_ENDS:
        for matcher in MATCHERS:
            for estimator in [*REGISTER_ESTIMATORS, *OPENCV_ESTIMATORS]:
                key = (features, matcher, estimator)
                rows = [
                    r
                    for r in fits
                    if (r["features"], r["matcher"], r["estimator"]) == key
                ]
                error = np.array([float(row["error"]) for row in rows])
                score = np.array([float(row["score"]) for row in rows])
                iou = np.array([float(row["iou"]) for row in rows])
                seconds = np.array([float(row["seconds"]) for row in rows])
                failed[key] = {r["frame"]: float(r["error"]) > threshold for r in rows}
                ok = error <= threshold
                p90 = np.percentile(error[ok], 90) if ok.any() else math.nan
                values = [
                    f"{len(rows)}",
                    f"{1 - ok.mean():.1%}",
                    f"{np.median(error):.2f}",
                    f"{p90:.2f}",
                    f"{iou.mean():.3f}",
                    f"{_auc(score[ok], score[~ok]):.3f}",
                    f"{1000 * np.median(seconds):.1f}",
                ]
                label = f"{features:16}{matcher:12}{estimator:24}"
                print(label + "".join(f"{v:>8}" for v in values))
        print()

    print(
        "register's pipeline vs OpenCV's (ratio test + estimator), frames failing for:"
    )
    columns = ["both", "register", "opencv"]
    print(f"{'features':16}{'opencv':24}" + "".join(f"{c:>10}" for c in columns))
    for features in FRONT_ENDS:
        ours = failed[features, "register", "register perspective"]
        for estimator in OPENCV_ESTIMATORS:
            theirs = failed[features, "ratio", estimator]
            ours_fail = np.array([ours[frame] for frame in ours])
            theirs_fail = np.array([theirs[frame] for frame in ours])
            values = [
                f"{(ours_fail & theirs_fail).sum()}",
                f"{(ours_fail & ~theirs_fail).sum()}",
                f"{(~ours_fail & theirs_fail).sum()}",
            ]
            print(f"{features:16}{estimator:24}" + "".join(f"{v:>10}" for v in values))


def _auc(positive: NDArray[np.float64], negative: NDArray[np.float64]) -> float:
    """Probability that a success scores higher than a failure (ties count half)."""
    if not len(positive) or not len(negative):
        return math.nan
    greater = (positive[:, None] > negative[None, :]).mean()
    ties = (positive[:, None] == negative[None, :]).mean()
    return float(greater + ties / 2)


if __name__ == "__main__":
    main()
