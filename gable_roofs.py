"""Tested RGB cue for attached end-gables: resolve alternating roof facets with cast shadows."""
import cv2
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks
from roof_geometry import facade_axis


def shadow_direction(rgb, roofs):
    """Estimate a direction from roofs toward darker adjacent ground, in image XY."""
    roofs = np.asarray(roofs, bool)
    if not roofs.any() or roofs.all():
        return None
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    vegetation = rgb[..., 1].astype(np.int16) - rgb[..., 0].astype(np.int16) > 8
    distance, nearest = ndimage.distance_transform_edt(~roofs, return_indices=True)
    y, x = np.indices(roofs.shape)
    sample = (distance > 5) & (distance < 25) & ~vegetation
    if sample.sum() < 400:
        return None
    angle = np.arctan2(y[sample]-nearest[0][sample], x[sample]-nearest[1][sample])
    bright = np.percentile(grey[~roofs], 65)
    dark = np.clip((bright-grey[sample]-5)/max(25., .4*bright), 0, 1)
    dark -= dark.mean()
    directions = np.linspace(0, 2*np.pi, 24, endpoint=False)
    weights = []
    for azimuth in directions:
        selected = np.cos(angle-azimuth) > .91
        weights.append(dark[selected].mean() if selected.sum() > 20 else 0.)
    vector = np.array([np.cos(directions) @ weights, np.sin(directions) @ weights])
    strength = np.linalg.norm(vector)
    return vector/strength if strength/12 >= .075 else None


def valley_dividers(rgb, mask, shadow):
    if shadow is None or np.count_nonzero(mask) < 1500:
        return []
    axes = facade_axis(mask)
    if axes is None or abs(shadow @ axes[0]) < .5:
        return []
    y, x = np.nonzero(mask)
    pos = np.column_stack([x,y]) @ axes.T
    origin = pos.min(axis=0)-1
    length, depth = np.ceil(pos.max(axis=0)-origin+2).astype(int)
    if length < 75 or depth < 16 or length < 1.75*depth:
        return []

    pad = 24
    matrix = np.column_stack([axes, -origin+[0,pad]])
    size = (int(length), int(depth+2*pad))
    region = cv2.warpAffine(mask.astype('uint8'), matrix, size, flags=cv2.INTER_NEAREST).astype(bool)
    grey = cv2.cvtColor(cv2.warpAffine(rgb, matrix, size),cv2.COLOR_RGB2GRAY).astype('float32')
    rows = np.arange(size[1])[:,None]
    top = region.argmax(axis=0)
    base = size[1]-1-region[::-1].argmax(axis=0)
    interior = region & (rows > top+.16*(base-top)) & (rows < base-.16*(base-top))
    height = interior.sum(axis=0)
    full = height > max(10, .3*height.max())
    if full.sum() < 48:
        return []
    width = np.median(region.sum(axis=0)[full])
    tone = (grey*interior).sum(0)/np.maximum(1,height)
    smooth = ndimage.gaussian_filter1d(np.interp(np.arange(length), np.flatnonzero(full), tone[full]), 1.3)
    # On the sunward side of a ridge the roof is bright. Along the shadow vector
    # a ridge produces a bright-to-dark transition, a valley a dark-to-bright one.
    step = (np.roll(smooth,-4)-np.roll(smooth,4))*np.sign(shadow @ axes[0])
    def peaks(signal):
        indices = find_peaks(signal, height=25, prominence=19, distance=11)[0]
        return indices[full[indices] & (indices>=5) & (indices<length-5)]
    valleys, ridges = peaks(step),peaks(-step)
    if len(valleys)<3 or len(ridges)<2:
        return []

    grey_smooth = cv2.GaussianBlur(grey,(0,0),1.)
    gradient = np.abs(np.roll(grey_smooth,2,axis=1)-np.roll(grey_smooth,-2,axis=1))
    exterior_signals = []
    for exterior in ((rows>top-20)&(rows<top-3), (rows>base+3)&(rows<base+20)):
        valid = exterior & (grey>4)
        energy = (gradient*valid).sum(axis=0)/np.maximum(1,valid.sum(axis=0))
        local = (energy+1)/(ndimage.gaussian_filter1d(energy,6)+1)
        exterior_signals.append((local,energy,valid.sum(axis=0)))
    exterior_agrees = set()
    for v in valleys:
        zone = slice(max(0,v-3),min(length,v+4))
        # A party-wall candidate also needs evidence of a continuing parcel edge
        # in the surroundings, independently of its internal roof facets.
        if any(np.any((ratio[zone]>1.25)&(amplitude[zone]>12)&(count[zone]>=9))
               for ratio,amplitude,count in exterior_signals):
            exterior_agrees.add(int(v))

    selected = set()
    for i in range(len(valleys)-2):
        a,b,c = valleys[i:i+3]
        pitch = (c-a)*.5
        if not .27*width <= pitch <= 1.35*width or abs((b-a)-(c-b))>.24*pitch:
            continue
        if not all(int(v) in exterior_agrees for v in (a,b,c)):
            continue
        if not all(np.count_nonzero((ridges>left+.20*pitch)&(ridges<right-.20*pitch))==1
                   for left,right in [(a,b),(b,c)]):
            continue
        selected.update(map(int,(a,b,c)))
    extent = 2*max(mask.shape)
    return [((np.array([[v,-extent],[v,extent]])+origin) @ axes).tolist() for v in sorted(selected)]
