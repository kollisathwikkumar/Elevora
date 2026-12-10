"""Infer shared roof boundaries from repeated roof details and adjoining garden dividers."""

import cv2
import numpy as np
from scipy.ndimage import maximum_filter1d

from roof_geometry import facade_axis


def _warp_mask(mask, transform, size):
    return cv2.warpAffine(mask.astype("uint8"), transform, size, flags=cv2.INTER_NEAREST).astype(bool)


def _strip_with_gardens(rgb, mask):
    rows, cols = np.nonzero(mask)
    if len(cols) < 1150:
        return None
    axes = facade_axis(mask)
    if axes is None:
        return None
    points = np.column_stack((cols, rows)) @ axes.T
    length, depth = np.ptp(points, axis=0)
    if length < 80 or depth < 15 or length < 1.8*depth:
        return None
    margin = min(115, int(depth*1.05))
    origin = points.min(axis=0) - [2, margin]
    size = tuple(np.ceil([length+5, depth+2*margin+1]).astype(int))
    transform = np.column_stack((axes, -origin))
    cropped = cv2.warpAffine(rgb, transform, size)
    valid = _warp_mask(np.ones(mask.shape, "uint8"), transform, size)
    return cropped, _warp_mask(mask, transform, size), valid, axes, origin


def _segments(grey):
    lines = cv2.createLineSegmentDetector().detect(grey)[0]
    return lines.reshape(-1, 2, 2) if lines is not None else np.empty((0, 2, 2), "float32")


def _median_eaves(mask, columns):
    top = mask.argmax(axis=0)
    bottom = mask.shape[0]-1-mask[::-1].argmax(axis=0)
    return np.median(top[columns]), np.median(bottom[columns])


def _align_eaves(rgb, mask, valid):
    height, length = mask.shape
    spans = mask.sum(axis=0)
    columns = spans > .45*np.percentile(spans, 75)
    if not columns.any():
        return None
    top, bottom = _median_eaves(mask, columns)
    depth = bottom-top
    if depth < 18 or length < 2.5*depth:
        return None
    segments = _segments(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if not len(segments):
        return None
    midpoints = segments.mean(axis=1)[:, 1]
    central = (midpoints >= top-.2*depth) & (midpoints <= bottom+.2*depth)
    delta = segments[:, 1]-segments[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    directions = np.deg2rad(np.arange(-12, 13))
    alignment = np.exp(-(np.sin(angles[:, None]-directions)/.045)**2)
    votes = alignment * np.minimum(lengths, 80)[:, None]**1.55 * central[:, None]
    angle = directions[votes.sum(axis=0).argmax()]
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    center = np.array([length/2, (top+bottom)/2])
    transform = np.column_stack((rotation, center-rotation@center))
    size = (length, height)
    grey = cv2.cvtColor(cv2.warpAffine(rgb, transform, size), cv2.COLOR_RGB2GRAY)
    return grey, _warp_mask(mask, transform, size), _warp_mask(valid, transform, size), rotation, center, depth


def _photo_eaves(grey, mask, valid, depth):
    # Balconies and garden sheds can extend the semantic mask beyond the main roof.
    # Locate long roof edges in the photograph near each tentative eave.
    usable = mask.sum(axis=0) > .5*depth
    if not usable.any():
        return None
    smoothed = cv2.GaussianBlur(grey, (7, 3), 1.6)
    gradient = np.abs(cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3, scale=.125))
    response = np.quantile(np.where(valid[:, usable], gradient[:, usable], 0), .45, axis=1)
    levels = []
    for guess in _median_eaves(mask, usable):
        first = max(0, int(guess-depth*.34))
        stop = min(len(response), int(guess+depth*.34))
        rows = np.arange(first, stop)
        score = response[first:stop] * (1-.30*abs(rows-guess)/(.34*depth))
        levels.append(first+score.argmax() if len(score) else int(guess))
    top, bottom = levels
    return (top, bottom, usable) if bottom-top >= 16 else None


def _yard_profiles(grey, valid, top, bottom):
    height, length = grey.shape
    depth = bottom-top
    strengths = np.zeros((2, length))
    for first, last in _segments(grey):
        dx, dy = last-first
        if abs(dy) < max(7, .17*depth) or abs(dx) > .2*abs(dy):
            continue
        x, y = np.clip(((first+last)/2).astype(int), [0, 0], [length-1, height-1])
        if not valid[max(0,y-3):y+4, max(0,x-3):x+4].all():
            continue
        low, high = sorted((first[1], last[1]))
        slope = dx/dy
        # A candidate fence may be partially hidden by an overhang. Project its
        # visible segment back to the eave, attenuating short or distant segments.
        for side, eave in enumerate((top, bottom)):
            start, end = (eave-depth, eave-1) if side == 0 else (eave+1, eave+depth)
            gap = max(0, top-high) if side == 0 else max(0, low-bottom)
            reach = max(0, min(high,end)-max(low,start))/depth
            if gap > .48*depth or reach < .16:
                continue
            col = round(first[0]+(eave-first[1])*slope)
            if 0 <= col < length:
                weight = reach*(1-.7*gap/(.5*depth))*np.exp(-(slope/.18)**2*.45)
                strengths[side, col] = max(strengths[side, col], weight)
    return maximum_filter1d(strengths, 5, axis=1)


def _roof_profile(grey, top, bottom):
    smooth = cv2.GaussianBlur(grey, (3, 7), .8, sigmaY=2)
    gradient = np.abs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=.125))
    contrast = gradient/(cv2.blur(gradient, (17, 7))+1.2)
    cross_roof = np.clip(contrast[top+2:bottom-2], 0, 3)
    return maximum_filter1d(cross_roof.mean(axis=0), 3)


def _pitch_correlations(grey, top, bottom, usable, pitches):
    band = np.s_[top+3:bottom-3]
    texture = grey[band]-cv2.GaussianBlur(grey, (0, 0), 4)[band]
    texture = np.clip(texture/np.maximum(cv2.blur(abs(texture), (21, 7)), 4), -2.5, 2.5)
    correlations = []
    for pitch in pitches:
        common = usable[:-pitch] & usable[pitch:]
        left = texture[:, :-pitch][:, common]
        right = texture[:, pitch:][:, common]
        norm = np.sqrt((left*left).sum()*(right*right).sum())
        correlations.append(np.sum(left*right)/max(1, norm))
    return np.array(correlations)


def _phase_support(marks, pitch, repetition, yard, wall, evidence):
    radius = max(2, int(np.rint(.10*pitch)))
    candidates = np.clip(marks[:, None]+np.arange(-radius, radius+1), 0, len(evidence)-1)
    proximity = np.exp(-.5*((candidates-marks[:, None])/(.72*radius))**2)
    peak = (evidence[candidates]*proximity).argmax(axis=1)
    index = np.arange(len(marks))
    locations = candidates[index, peak]
    exterior, interior = yard[locations], wall[locations]
    supported = (exterior >= .16) | ((repetition >= .55) & (interior >= 1.35) & (exterior >= .13))
    supported &= (evidence[locations] >= .20) & (interior >= .55)
    intervals = np.diff(np.flatnonzero(supported))
    if supported.sum() < 3 or supported.mean() < .40:
        return None
    if not np.any(intervals == 1):
        if not (repetition >= .55 and np.all(intervals == 2) and interior[supported].mean() > 1.2):
            return None
    fit = evidence[locations]*proximity[index, peak]
    score = np.minimum(fit,.8).sum()*np.sqrt(supported.mean())+2*repetition
    return score, locations, supported


def _best_spacing(pitches, correlations, usable, yard, wall, evidence):
    best = None
    length = len(evidence)
    for index, pitch in enumerate(pitches):
        # Mirrored pairs of dwellings can repeat every other boundary.
        base = correlations[max(0,index-2):index+3].max()
        harmonic = np.abs(pitches-2*pitch) <= 3
        repetition = max(base, float(correlations[harmonic].max())*.78 if harmonic.any() and base > .11 else 0)
        if repetition < .31:
            continue
        for phase in range(pitch):
            marks = np.arange(phase, length, pitch)
            marks = marks[(marks > .28*pitch) & (marks < length-.28*pitch) & usable[marks]]
            if len(marks) < 3:
                continue
            result = _phase_support(marks, pitch, repetition, yard, wall, evidence)
            if result is not None and (best is None or result[0] > best[0]):
                score, locations, supported = result
                best = score, marks, locations, supported, pitch, repetition
    return best


def _supported_cuts(spacing, wall, evidence):
    _, marks, locations, supported, pitch, repetition = spacing
    cuts = []
    for index, mark in enumerate(marks):
        if supported[index]:
            col = locations[index]
        else:
            # Bridge one missing fence only between two observed dividers.
            if index == 0 or index+1 == len(marks) or repetition < .45:
                continue
            if not (supported[index-1] and supported[index+1]):
                continue
            nearby = np.clip(np.arange(mark-3, mark+4), 0, len(evidence)-1)
            if evidence[nearby].max() >= .065:
                col = nearby[evidence[nearby].argmax()]
            elif repetition >= .55 and wall[nearby].max() >= 1.35:
                col = nearby[wall[nearby].argmax()]
            else:
                continue
        if .53*pitch < col < len(evidence)-.53*pitch and wall[col] >= .35:
            cuts.append(col)
    return cuts


def yard_dividers(rgb, mask):
    """Return candidate shared boundary lines in the input photograph's pixel coordinates."""
    strip = _strip_with_gardens(rgb, mask)
    if strip is None:
        return []
    image, support, valid, axes, origin = strip
    aligned = _align_eaves(image, support, valid)
    if aligned is None:
        return []
    grey, support, valid, rotation, center, depth = aligned
    intensity = grey.astype("float32")
    eaves = _photo_eaves(intensity, support, valid, depth)
    if eaves is None:
        return []
    top, bottom, usable = eaves
    depth = bottom-top
    length = grey.shape[1]
    pitches = np.arange(max(15, int(.38*depth)), min(int(1.4*depth), length//3)+1)
    if not len(pitches):
        return []
    front, rear = _yard_profiles(grey, valid, top, bottom)
    yard = np.maximum(front, rear)
    if not yard.any():
        return []
    wall = _roof_profile(intensity, top, bottom)
    evidence = yard*(.45+np.clip(wall, 0, 1.8))+.27*np.minimum(front, rear)
    correlations = _pitch_correlations(intensity, top, bottom, usable, pitches)
    spacing = _best_spacing(pitches, correlations, usable, yard, wall, evidence)
    if spacing is None:
        return []
    cuts = _supported_cuts(spacing, wall, evidence)
    if len(cuts) < 2:
        return []
    mid = .5*(top+bottom)
    extent = 2*max(rgb.shape)
    lines = []
    for col in cuts:
        segment = np.array([[col, mid-extent], [col, mid+extent]])
        lines.append((((segment-center)@rotation+center+origin)@axes).tolist())
    return lines
