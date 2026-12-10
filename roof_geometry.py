"""Roof-mask orientation geometry helpers shared across roof divider modules."""
import cv2
import numpy as np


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
