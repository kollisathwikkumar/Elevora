"""Localise individual units along visible pitched roofs in an RGB aerial image."""
import cv2
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks


def _plane_depths(colours, ridge, length):
    """Locate two sustained material transitions on opposite sides of the ridge."""
    median = np.median(colours[:, 4:-4], axis=1)
    distances = np.arange(8, min(ridge - 9, round(length * .55)))
    if not len(distances):
        return None
    depths = []
    for side in (-1, 1):
        sample = ridge + side * distances
        reference = median[ridge + side * 5]
        gradient = np.linalg.norm(median[sample + side * 2] - median[sample - side * 2], axis=1)
        interior = np.linalg.norm(median[sample - side * 3] - reference, axis=1)
        exterior = np.linalg.norm(median[sample + side * 5] - reference, axis=1)
        strength = .65 * gradient + .55 * np.minimum(32, exterior) - .52 * interior
        peaks = find_peaks(np.r_[-10, strength, -10], height=12, distance=4)[0] - 1
        if not len(peaks):
            return None
        weight = strength[peaks] * np.exp(-distances[peaks] / (.8 * length))
        depths.append(int(distances[peaks[np.argmax(weight)]]))
    return depths


def _module_count(interior, length, depth):
    """Estimate a whole number of roof units from translated roof texture."""
    detail = interior - ndimage.gaussian_filter(interior, (.3, 5))
    detail /= np.maximum(ndimage.gaussian_filter(abs(detail), (2, 7)), 4)
    detail = np.clip(detail, -3, 3)
    pitches = np.arange(max(13, round(.25 * depth)), min(interior.shape[1] // 2, round(depth * 1.7)) + 1)
    if len(pitches) < 3:
        return None
    correlation = []
    for shift in pitches:
        first, second = detail[:, :-shift], detail[:, shift:]
        norm = np.sqrt((first * first).sum() * (second * second).sum())
        correlation.append((first * second).sum() / max(norm, 1.))
    peaks = find_peaks(np.r_[0, correlation, 0], prominence=.08, height=.15)[0] - 1
    candidates = []
    for index in peaks:
        pitch = pitches[index]
        count = round(length / pitch)
        discrepancy = abs(length / count - pitch) / pitch
        if count >= 3 and discrepancy <= .10:
            candidates.append((correlation[index] - .15 * discrepancy, count))
    return max(candidates) if candidates else None


def _divide(lightness, top, bottom, length, count):
    """Check the repeated positions against independent front or rear ground texture."""
    smooth = cv2.GaussianBlur(lightness, (0, 0), .9)
    gradient = abs(np.roll(smooth, 2, axis=1) - np.roll(smooth, -2, axis=1))
    profiles = []
    for strip in (gradient[max(0, top-25):top-2], gradient[bottom+2:bottom+25]):
        if strip.size:
            energy = strip.mean(axis=0)
            profiles.append(energy / (ndimage.gaussian_filter1d(energy, 5) + 2))
    if not profiles:
        return None
    exterior = np.max(profiles, axis=0)
    interior = gradient[top:bottom].mean(axis=0)
    interior /= ndimage.gaussian_filter1d(interior, 5) + 2
    evidence = []
    cuts = []
    for position in np.arange(1, count) * length / count:
        band = np.arange(round(position) - 3, round(position) + 4)
        evidence.append(exterior[band].max())
        weights = .6 * exterior[band] + interior[band] - .09 * abs(band - position)
        cuts.append(band[np.argmax(weights)])
    if np.mean(np.asarray(evidence) > 1.12) < .40:
        return None
    return [0., *cuts, length], float(np.mean(evidence))


def _row_on_segment(lab, roof, segment):
    delta = segment[1] - segment[0]
    length = np.linalg.norm(delta)
    if length < 65:
        return None
    along = delta / length
    start = segment[0]
    if along[0] < 0:
        along = -along
        start = segment[1]
    across = np.array([-along[1], along[0]])
    ridge = 75
    columns = np.arange(round(length) + 1, dtype="float32")[None, :]
    rows = np.arange(-ridge, ridge + 1, dtype="float32")[:, None]
    x = start[0] + columns * along[0] + rows * across[0]
    y = start[1] + columns * along[1] + rows * across[1]
    region = cv2.remap(roof, x, y, cv2.INTER_NEAREST).astype(bool)
    if region[ridge-5:ridge+6, 4:-4].mean() < .81:
        return None
    colours = cv2.remap(lab, x, y, cv2.INTER_LINEAR)
    lightness = colours[..., 0]
    step = lightness[ridge+2:ridge+6].mean(0) - lightness[ridge-6:ridge-2].mean(0)
    signed = step * np.sign(np.median(step))
    if np.median(signed) < 13 or np.mean(signed > 9) < .67:
        return None
    depths = _plane_depths(colours, ridge, length)
    if depths is None:
        return None
    near, far = depths
    depth = near + far
    if depth < 20 or length < 2 * depth or min(depths) < .17 * depth:
        return None
    top, bottom = ridge - near, ridge + far
    if region[top+1:bottom-1].mean() < .74:
        return None
    fit = _module_count(lightness[top+2:bottom-2], length, depth)
    if fit is None or fit[0] < .16:
        return None
    repetition, count = fit
    local = _divide(lightness, top, bottom, length, count)
    if local is None:
        return None
    limits, strength = local
    polygons = []
    for first, last in zip(limits, limits[1:]):
        ends = np.array([first, last, last, first])[:, None]
        offsets = np.array([-near, -near, far, far])[:, None]
        polygons.append(start + ends * along + offsets * across)
    a, _, _, d = polygons[0]
    _, b, c, _ = polygons[-1]
    if _stronger_end_beyond_ridge(lab, a, d, -along) or _stronger_end_beyond_ridge(lab, b, c, along):
        return None
    return repetition * (1 + strength), polygons


def _stronger_end_beyond_ridge(lab, first, last, outward):
    """Veto a truncated row if a stronger full-depth edge lies just past its tip."""
    across = last - first
    depth = np.linalg.norm(across)
    if depth < 15:
        return False
    samples = np.linspace(2, depth - 2, round(depth) - 3)[:, None, None]
    reach = max(8, min(18, round(.2 * depth)))
    offsets = np.arange(-7, reach + 4)[None, :, None]
    xy = (first + samples * across / depth + offsets * outward).astype("float32")
    height, width = lab.shape[:2]
    if (xy[..., 0].min() < 0 or xy[..., 1].min() < 0 or
            xy[..., 0].max() >= width or xy[..., 1].max() >= height):
        return False
    colours = cv2.remap(lab, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR)
    colours = cv2.GaussianBlur(colours, (3, 3), .8)
    strength = np.median(np.linalg.norm(colours[:, 4:] - colours[:, :-4], axis=2), axis=0)
    # The central sample compares colours two pixels either side of the tip.
    center = 5
    near = strength[center-4:center+5].max()
    outside = strength[center+5:].max()
    return outside > max(near * 2, near + 15)


def _outside_eaves(roof, unit):
    """Fraction of each exterior strip visibly clear of the roof mask."""
    a, b, c, d = unit
    depth = np.linalg.norm(d - a)
    normal = (d - a) / depth
    distances = np.arange(max(3, int(.10 * depth)), max(10, int(.30 * depth)))
    offsets = distances[:, None] * normal
    samples = np.linspace(.08, .92, max(10, round(np.linalg.norm(b - a))))[:, None]
    result = []
    for start, end, exterior in ((a, b, -offsets), (d, c, offsets)):
        edge = start + samples * (end - start)
        xy = (edge[:, None, :] + exterior).astype("float32")
        strip = cv2.remap(roof, xy[..., 0], xy[..., 1], cv2.INTER_NEAREST,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=1)
        result.append(np.mean(strip == 0))
    return result


def roof_unit_proposals(rgb, roof_union):
    """Return local XY quadrilaterals for observed units, in descending confidence order."""
    if min(roof_union.shape) < 16 or np.count_nonzero(roof_union) < 500:
        return []
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    segments = cv2.createLineSegmentDetector().detect(grey)[0]
    if segments is None:
        return []
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype("float32")
    roof = np.asarray(roof_union, dtype="uint8")
    proposals = []
    for segment in segments[:, 0].reshape(-1, 2, 2):
        row = _row_on_segment(lab, roof, segment)
        if row is not None:
            proposals.append(row)

    selected = []
    masks = []
    for _, polygons in sorted(proposals, key=lambda row: -row[0]):
        # Repeated metal bands or roof fixtures can imitate a row of houses.
        # Require both putative eaves to border visible non-roof along the row.
        clear = np.asarray([_outside_eaves(roof, unit) for unit in polygons])
        if np.any(clear.mean(axis=0) <= .10) or np.any(clear.max(axis=0) <= .35):
            continue
        for polygon in polygons:
            footprint = np.zeros(roof.shape, dtype="uint8")
            cv2.fillPoly(footprint, [np.rint(polygon).astype("int32")], 1)
            area = np.count_nonzero(footprint)
            if area < 50:
                continue
            if any(np.count_nonzero(footprint & other) > .35 * min(area, old_area) for other, old_area in masks):
                continue
            selected.append(polygon)
            masks.append((footprint, area))
    return selected
