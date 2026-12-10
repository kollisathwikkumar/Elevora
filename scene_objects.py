"""Presentation geometry derived from a frozen land-cover mask and local relief."""
import cv2
import numpy as np
from shapely import make_valid
from shapely.geometry import LineString, Polygon, box
from shapely.ops import split, unary_union
from scipy.ndimage import binary_propagation, distance_transform_edt, find_objects, gaussian_filter, label, maximum_filter

from local_roof_units import roof_unit_proposals
from gable_roofs import shadow_direction, valley_dividers
from yard_boundaries import yard_dividers


def refine_roofs(rgb, cover, woody, relief):
    """Use colour discontinuities to place the boundary of a seeded roof."""
    _, anchors, _, seeds = cover
    if not seeds.any() or seeds.all():
        return seeds.copy()
    distance, nearest = distance_transform_edt(~seeds, return_indices=True)
    weights = gaussian_filter(seeds.astype(float), 5)
    local = gaussian_filter(np.where(seeds, relief, 0.), 5) / np.maximum(weights, 1e-8)
    raised = relief > np.maximum(1e-8, .58 * local[tuple(nearest)])
    band = (distance <= 12) & raised & ~woody & ~anchors
    core = cv2.erode(seeds.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool)
    labels = np.full(seeds.shape, cv2.GC_BGD, dtype="uint8")
    labels[band] = cv2.GC_PR_BGD
    labels[seeds] = cv2.GC_PR_FGD
    labels[core] = cv2.GC_FGD
    if not core.any() or not (labels == cv2.GC_BGD).any():
        return seeds.copy()
    # On a featureless image the semantic outline is the available evidence.
    if np.max(np.ptp(rgb, axis=(0, 1))) < 4:
        return seeds.copy()
    cv2.grabCut(np.ascontiguousarray(rgb), labels, None, np.zeros((1, 65)),
                np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
    selected = (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)
    # Keep narrow detached roofs that had no interior seed for the graph cut.
    supported = binary_propagation(core, mask=seeds)
    outline = binary_propagation(core, mask=selected) | (seeds & ~supported)
    # Repair short cuts between two roof fragments only where the gap still
    # has semantic or colour support. Keep courtyards and contrasting alleys.
    count, components = cv2.connectedComponents(outline.astype("uint8"))
    if count <= 2:
        return outline
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    gaps = cv2.morphologyEx(outline.astype("uint8"), cv2.MORPH_CLOSE, kernel).astype(bool) & ~outline
    _, near = distance_transform_edt(~outline, return_indices=True)
    colour = rgb.astype("int16")
    similar = np.max(np.abs(colour - colour[tuple(near)]), axis=2) <= 24
    possible = gaps & raised & ~anchors & ~woody & (seeds | similar)
    pieces, _ = label(possible, structure=np.ones((3, 3)))
    for component, region in enumerate(find_objects(pieces), 1):
        y, x = region
        window = np.s_[max(0,y.start-1):y.stop+1, max(0,x.start-1):x.stop+1]
        piece = pieces[window] == component
        rim = cv2.dilate(piece.astype("uint8"), np.ones((3,3), "uint8")).astype(bool) & ~piece
        neighbours = np.unique(components[window][rim])
        if np.count_nonzero(neighbours) >= 2:
            outline[window] |= piece
    return outline


def _parent_polygon(rings, grid_shape):
    height, width = grid_shape
    bounds = box(0, 0, width-1, height-1)
    parent = Polygon(rings[0], rings[1:])
    if not parent.is_valid:
        # Raster contour simplification can make a hole graze an outer edge.
        # Close subpixel self-touches only if the repaired polygon reproduces the mask.
        parent = make_valid(parent).buffer(.51, join_style="mitre").buffer(-.51, join_style="mitre")
        parent = parent.intersection(bounds)
        if parent.geom_type != "Polygon" or parent.is_empty:
            return None
        before = np.zeros(grid_shape, "uint8")
        after = np.zeros_like(before)
        cv2.fillPoly(before, rings, 1)
        repaired = [np.rint(np.asarray(r.coords)).astype("int32") for r in (parent.exterior, *parent.interiors)]
        cv2.fillPoly(after, repaired, 1)
        if np.count_nonzero(after != before) > max(2, .001 * before.sum()):
            return None
    return parent


def _rings(polygon):
    return [np.asarray(r.coords)[:-1] for r in (polygon.exterior, *polygon.interiors)]


def local_unit_partition(rings, grid_shape, proposals):
    """Clip local house polygons to this roof and preserve its unresolved remainder."""
    if not proposals:
        return [rings]
    parent = _parent_polygon(rings, grid_shape)
    if parent is None:
        return [rings]
    accepted = []
    for proposal in proposals:
        if not parent.intersects(proposal):
            continue
        child = parent.intersection(proposal)
        # A proposal must lie mostly on this particular parent. A unit cannot
        # be assigned to both sides of an alley or to two disjoint roof pieces.
        if child.geom_type != "Polygon" or child.area < max(90, .62*proposal.area):
            continue
        if any(child.intersection(p).area > .05*min(p.area, child.area) for p in accepted):
            continue
        if accepted:
            child = child.difference(unary_union(accepted))
        if child.geom_type == "Polygon" and child.is_valid and child.area >= 90:
            accepted.append(child)
    if len(accepted) < 2:
        return [rings]
    coverage = unary_union(accepted)
    if coverage.area < .10 * parent.area:
        return [rings]
    remaining = parent.difference(coverage)
    pieces = [remaining] if remaining.geom_type == "Polygon" else getattr(remaining, "geoms", ())
    unit_area = np.median([p.area for p in accepted])
    unit_width = np.median([2 * p.area / p.length for p in accepted])
    kept = []
    for piece in pieces:
        if piece.geom_type != "Polygon" or piece.area < 120 or piece.buffer(-1).is_empty:
            continue
        # Clipping at an optical eave can leave a ribbon in the original mask.
        # Give it back to its adjacent roof before assigning building IDs.
        width = 2 * piece.area / piece.length
        if width < 2.2 or (piece.area < .20 * unit_area and width < .25 * unit_width):
            # Tiny numerical disagreement on a clipped edge can otherwise hide a shared wall.
            shared = [piece.boundary.intersection(child.boundary.buffer(.01)).length for child in accepted]
            index = int(np.argmax(shared))
            if shared[index] > 0:
                joined = accepted[index].union(piece)
                if joined.geom_type == "Polygon" and joined.is_valid:
                    accepted[index] = joined
            # A disconnected ribbon has insufficient support for a building of its own.
            continue
        kept.append(piece)
    return [_rings(p) for p in [*accepted, *kept]]


def partition_outline(rings, grid_shape, rgb, detect):
    """Find seams in photo coordinates, then cut the same vector outline used in 3D."""
    h, w = rgb.shape[:2]
    scale = np.array([w / grid_shape[1], h / grid_shape[0]])
    native_rings = [np.rint((r + .5) * scale - .5).astype("int32") for r in rings]
    support = np.zeros((h, w), "uint8")
    cv2.fillPoly(support, native_rings, 1)
    dividers = detect(rgb, support.astype(bool))
    if not len(dividers):
        return [rings]

    parent = _parent_polygon(rings, grid_shape)
    if parent is None:
        return [rings]
    pieces = [parent]
    for divider in dividers:
        line = LineString((np.asarray(divider) + .5) / scale - .5)
        next_pieces = [part for piece in pieces for part in split(piece, line).geoms]
        # A cut across a concave wing or courtyard may produce an extra sliver.
        if len(next_pieces) != len(pieces) + 1 or any(part.area < 90 for part in next_pieces):
            return [rings]
        pieces = next_pieces

    result = []
    for piece in pieces:
        outlines = _rings(piece)
        if not Polygon(outlines[0], outlines[1:]).is_valid:
            return [rings]
        result.append(outlines)
    return result


def building_outlines(mask, relief, height_prior=None, keep_outlines=False, analysis_rgb=None, local_rows=False):
    binary = mask.astype("uint8")
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    buildings = []
    painted = np.zeros_like(binary)
    proposals = []
    if analysis_rgb is not None:
        h, w = analysis_rgb.shape[:2]
        native_mask = cv2.resize(binary, (w, h), interpolation=cv2.INTER_NEAREST)
        shadow = shadow_direction(analysis_rgb, native_mask)
        if local_rows:
            # The texture retains its aspect ratio while the numerical grid is square.
            scale = np.array([w / mask.shape[1], h / mask.shape[0]])
            photo_units = roof_unit_proposals(analysis_rgb, native_mask.astype(bool))
            proposals = [Polygon((points+.5)/scale-.5) for points in photo_units]

        def detect(photo, roof):
            return valley_dividers(photo, roof, shadow) or yard_dividers(photo, roof)
    for i, contour in enumerate(contours):
        if hierarchy[0, i, 3] >= 0 or cv2.contourArea(contour) < 90:
            continue
        rect = cv2.minAreaRect(contour)
        rect_area = max(1., rect[1][0]*rect[1][1])
        outer = cv2.approxPolyDP(contour, np.clip(.005*cv2.arcLength(contour, True), 1., 2.), True)
        if cv2.contourArea(contour)/rect_area > .985:
            outer = cv2.boxPoints(rect).round().astype("int32")
        rings = [outer.reshape(-1, 2)]
        child = hierarchy[0, i, 2]
        while child >= 0:
            if cv2.contourArea(contours[child]) > 36:
                hole = cv2.approxPolyDP(contours[child], 1.5, True).reshape(-1, 2)
                if len(hole) >= 3:
                    rings.append(hole)
            child = hierarchy[0, child, 0]
        if len(rings[0]) < 3:
            continue
        parts = [rings] if analysis_rgb is None else partition_outline(rings, mask.shape, analysis_rgb, detect)
        if len(parts) == 1 and proposals:
            parts = local_unit_partition(rings, mask.shape, proposals)
        for rings in parts:
            footprint = np.zeros_like(binary)
            cv2.fillPoly(footprint, [np.rint(r).astype("int32") for r in rings], 1)
            core = cv2.erode(footprint, np.ones((5,5), "uint8")).astype(bool) & mask
            if not core.any():
                if not keep_outlines:
                    continue
                core = footprint.astype(bool) & mask
            obj = dict(rings=[r.clip([0, 0], [mask.shape[1]-1, mask.shape[0]-1]).tolist() for r in rings])
            if len(parts) > 1:
                obj["attached_group"] = i
            if height_prior is None:
                top = float(np.percentile(relief[core], 65)) if core.any() else 0.
            else:
                # Summarize over the same eroded roof used for the extrusion.
                estimate = float(np.median(height_prior[core])) if core.any() else 0.
                obj["estimated_height_m"] = estimate if np.isfinite(estimate) and estimate > .1 else None
                top = float(np.median(relief[core])) if obj["estimated_height_m"] is not None else 0.
            if top > 0:
                obj["height"] = top
                painted |= footprint
            elif keep_outlines:
                obj.update(height=None, unavailable_reason="insufficient_height_signal")
            else:
                continue
            buildings.append(obj)
    return buildings, painted


def building_at(buildings, x, y):
    for building in buildings:
        outer, *holes = building["rings"]
        def contains(ring):
            return cv2.pointPolygonTest(np.asarray(ring, dtype="float32"), (x, y), False) >= 0
        if contains(outer) and not any(contains(hole) for hole in holes):
            return building
    return None


def mapped_buildings(footprints, relief, woody=None, roof_evidence=None):
    buildings = []
    painted = np.zeros(footprints.shape, dtype="uint8")
    for identity, region in enumerate(find_objects(footprints), 1):
        if region is None:
            continue
        member = (footprints[region] == identity).astype("uint8")
        interior = cv2.erode(member, np.ones((5, 5), "uint8"), borderType=cv2.BORDER_CONSTANT, borderValue=0)
        samples = (interior if interior.any() else member).astype(bool)
        obscured = False
        if woody is not None and np.mean(woody[region][samples]) >= .5:
            evidence = roof_evidence[region] if roof_evidence is not None else True
            visible = samples & ~woody[region] & evidence
            obscured = visible.sum() < max(24, .25 * samples.sum())
            samples = visible
        height = None if obscured else float(np.median(relief[region][samples]))
        contours, hierarchy = cv2.findContours(member, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE,
                                                offset=(region[1].start, region[0].start))
        for idx, contour in enumerate(contours):
            if hierarchy[0, idx, 3] >= 0 or cv2.contourArea(contour) <= 0:
                continue
            rings = [contour]
            hole = hierarchy[0, idx, 2]
            while hole >= 0:
                rings.append(contours[hole])
                hole = hierarchy[0, hole, 0]
            buildings.append(dict(rings=[r.reshape(-1,2).tolist() for r in rings], height=height,
                                  footprint_id=identity))
            if height is not None:
                cv2.fillPoly(painted, rings, 1)
    return buildings, painted


def crown_instances(rgb, canopy, relief, shrub=False):
    # Split touching crowns at interior peaks; bound the spacing in broad stands.
    painted = np.zeros(canopy.shape, dtype="uint8")
    dist = distance_transform_edt(np.pad(canopy, 1))[1:-1, 1:-1]
    smooth = gaussian_filter(dist, 1.2)
    peak_width, min_radius, min_area = (7, 1.5, 9) if shrub else (13, 2.5, 20)
    peaks, count = label((smooth == maximum_filter(smooth, size=peak_width)) & (dist >= min_radius))
    seeds = np.zeros_like(peaks)
    for i, window in enumerate(find_objects(peaks), 1):
        local = np.where(peaks[window] == i, dist[window], -1.)
        y, x = np.unravel_index(np.argmax(local), local.shape)
        seeds[y+window[0].start, x+window[1].start] = i
    for y in range(12, canopy.shape[0], 22):
        for x in range(12, canopy.shape[1], 22):
            if dist[y,x] > 12 and not seeds[max(0,y-14):y+15, max(0,x-14):x+15].any():
                count += 1
                seeds[y,x] = count
    trees = []
    if count:
        nearest = distance_transform_edt(seeds == 0, return_distances=False, return_indices=True)
        regions = np.where(canopy, seeds[tuple(nearest)], 0)
        for i, window in enumerate(find_objects(regions), 1):
            if window is None:
                continue
            member = regions[window] == i
            yy, xx = np.nonzero(member)
            if len(xx) < min_area:
                continue
            center = np.argwhere(seeds[window] == i)
            if not len(center):
                continue
            cy, cx = center[0]
            rx, ry = [float(np.clip(np.percentile(abs(v-c), 88)+1, 2, 32)) for v,c in ((xx,cx),(yy,cy))]
            top = float(np.percentile(relief[window][member], 90))
            rgb_color = np.percentile(rgb[window][member], 65, axis=0).round().astype(int)
            trees.append(dict(x=int(cx+window[1].start), y=int(cy+window[0].start),
                              rx=rx, ry=ry, height=top, color=rgb_color.tolist()))
            painted[window][member] = 1
    return trees, painted

def scene_objects(rgb, cover, trees, relief, shrubs=None, grass=None, footprints=None,
                  roof_mask=None, height_prior=None, analysis_rgb=None, local_rows=False):
    if shrubs is None:
        shrubs = np.zeros_like(trees)
    if footprints is None:
        roofs = refine_roofs(rgb, cover, trees | shrubs, relief) if roof_mask is None else roof_mask
        buildings, ground_mask = building_outlines(roofs, relief, height_prior, keep_outlines=roof_mask is not None,
                                                  analysis_rgb=analysis_rgb if roof_mask is not None else None,
                                                  local_rows=local_rows)
    else:
        buildings, ground_mask = mapped_buildings(footprints, relief, trees | shrubs, cover[3])
        roofs = footprints > 0
    available = ~ground_mask.astype(bool) & (relief > 0)
    crowns, tree_mask = crown_instances(rgb, trees & available, relief)
    bushes, shrub_mask = crown_instances(rgb, shrubs & available, relief, shrub=True)
    ground_mask = ground_mask | tree_mask | shrub_mask
    grass_fraction = float(np.mean(grass & ~roofs)) if grass is not None else 0.
    return dict(buildings=buildings, trees=crowns, shrubs=bushes,
                grass_fraction=grass_fraction, side=relief.shape[0],
                footprint_source="mapped" if footprints is not None else "image"), ground_mask
