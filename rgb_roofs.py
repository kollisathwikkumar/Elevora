"""Image-guided roof masks for uncalibrated aerial RGB uploads."""
import cv2
import numpy as np


def _guided_score(rgb, score):
    """Fit the local roof probability to colour, then average overlapping fits."""
    colour = rgb.astype("float32") / 255.

    def mean(image):
        return cv2.boxFilter(image, -1, (11, 11))

    mean_colour = mean(colour)
    mean_score = mean(score)
    cross = mean(colour * score[..., None]) - mean_colour * mean_score[..., None]
    covariance = np.empty(score.shape + (3, 3), dtype="float32")
    for i in range(3):
        for j in range(i + 1):
            entry = mean(colour[..., i] * colour[..., j]) - mean_colour[..., i] * mean_colour[..., j]
            if i == j:
                entry += .002
            covariance[..., i, j] = covariance[..., j, i] = entry
    slopes = np.linalg.solve(covariance, cross[..., None])[..., 0]
    intercept = mean_score - np.sum(slopes * mean_colour, axis=-1)
    return np.sum(mean(slopes) * colour, axis=-1) + mean(intercept)


def rgb_roof_mask(rgb, original, mirrored, cover, woody):
    """Return roof support on the RGB grid independently of the height prediction.

    The class probabilities from the mirrored pass must be flipped back onto
    the RGB grid. cover[3] includes the supported wider-context roof repairs.
    """
    score = .5 * (original[1] + mirrored[1])
    # Keep sections restored by the wider view when native segmentation breaks
    # one large roof into pieces. Leave the native edge probabilities continuous.
    extended = cover[3] & (score < .45) & ~woody
    evidence = np.where(extended, .70, score).astype("float32")
    candidate = (_guided_score(rgb, evidence) >= .42) & ~woody
    count, components = cv2.connectedComponents(candidate.astype("uint8"), connectivity=8)
    confident_pixels = np.bincount(components[evidence >= .65], minlength=count)
    supported = confident_pixels >= 12
    supported[0] = False
    return supported[components]


def facade_axis(mask):
    contours, _ = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) != 1:
        return None
    polygon = cv2.approxPolyDP(contours[0], 2.8, True)[:, 0]
    ends = np.roll(polygon, -1, axis=0)
    delta = ends - polygon
    # Image borders clip roofs at arbitrary angles and do not indicate the eaves.
    bounds = np.array(mask.shape[::-1]) - 1
    clipped = np.any(((ends == 0) & (polygon == 0)) | ((ends == bounds) & (polygon == bounds)), axis=1)
    lengths = np.linalg.norm(delta, axis=1) * ~clipped
    if lengths.max(initial=0) < 25:
        return None
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    directions = np.deg2rad(np.arange(180))
    alignment = np.exp(-(np.sin(angles[:, None] - directions) / .055)**2)
    theta = directions[np.argmax(np.sum(alignment * lengths[:, None]**1.5, axis=0))]
    return np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
