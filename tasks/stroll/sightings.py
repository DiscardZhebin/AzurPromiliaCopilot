"""Per-sweep minimap evidence. Only a continuous sighting can skip a push.

The HUD clamps distant icons to its rim. Their world projections are useful for
protection, but several projections can point to a single stationary target.
Grouping is advisory only: it never deletes an observation or blocks an alert.
"""
import math
from itertools import combinations

import numpy as np


# A sample is [player x,z, projected x,z, HUD dx,dy, score]. None means no fix.
def _continues(track, sample, now):
    gap = now - track['last']
    if not 0 <= gap <= 4:
        return False
    old = track['samples'][-1]
    shift = math.dist(old[4:6], sample[4:6])
    if sample[0] is None or old[0] is None:
        # Never suppress the first fix after an unlocated sighting.
        return sample[0] is old[0] and shift <= min(32, 8 + 10 * gap)
    movement = math.dist(old[:2], sample[:2])
    if movement > min(45, 12 + 14 * gap):
        return False
    if shift > 8 + 1.6 * movement:
        return False
    if math.dist(old[2:4], sample[2:4]) <= 8:
        return True
    # A clamped icon slides with the player even for a stationary target. Require
    # consistent bearing and motion; parallel rays from a sideways jump are not proof.
    if min(math.hypot(*old[4:6]), math.hypot(*sample[4:6])) < 50:
        return False
    if shift > 24:
        return False
    dx, dz = old[2] - old[0], old[3] - old[1]
    cross = abs(dx * (sample[1] - old[1]) - dz * (sample[0] - old[0]))
    return cross <= (5 + shift * 3) * math.hypot(dx, dz)


def record_frame(tracks, samples, now, active=None):
    """Match one-to-one continuations, updating the indices visible in the last positive frame."""
    previous = range(len(tracks)) if active is None else active
    matches = [[i for i in previous if _continues(tracks[i], s, now)] for s in samples]
    if active is not None:
        active.clear()
    fresh = []
    for sample, options in zip(samples, matches):
        if len(options) == 1 and sum(options[0] in other for other in matches) == 1:
            index = options[0]
            track = tracks[index]
            track['last'] = now
            track['samples'].append(sample)
        else:
            index = len(tracks)
            fresh.append(index)
            tracks.append({'first': now, 'last': now, 'samples': [sample]})
        if active is not None:
            active.append(index)
    return fresh


def _fit(tracks):
    """Require three independent views and agreement of *all* samples, not a proximity chain."""
    if any(a['last'] >= b['first'] for a, b in zip(tracks, tracks[1:])):
        return None
    samples = np.array([s for t in tracks for s in t['samples'] if s[0] is not None], dtype=float)
    # A single pass may itself supply the independent views. Stop after six;
    # testing all triples is cubic for a long hover with almost identical fixes.
    views = []
    for point in samples[:, :2]:
        if all(math.dist(point, other) >= 12 for other in views):
            views.append(point)
            if len(views) == 6:
                break
    if len(views) < 3:
        return None
    p, v = samples[:, :2], samples[:, 2:4]
    u = v - p
    lengths = np.linalg.norm(u, axis=1)
    if np.any(lengths < 1):
        return None
    u /= lengths[:, None]
    normals = np.column_stack((-u[:, 1], u[:, 0]))
    b = np.sum(p * normals, axis=1)
    target, _, _, singular = np.linalg.lstsq(normals, b, rcond=None)
    if singular[-1] < 0.22 * singular[0]:
        return None
    # Forward rays only. Inside the rim the projection itself must agree too.
    inside = np.linalg.norm(samples[:, 4:6], axis=1) < 50
    # A long flight away can contribute far more clamped rays than close-ups.
    # Prefer the directly observed position when all close-ups agree.
    tolerance = 2.
    if inside.sum() >= 3:
        target = np.median(v[inside], axis=0)
        if np.max(np.linalg.norm(v[inside] - target, axis=1)) > 5:
            return None
        tolerance = 3.
    along = np.sum((target - p) * u, axis=1)
    # A rim icon can linger after leaving scan range. Allow about 2 px
    # bearing error on the rim, but never extend a non-clamped icon like a ray.
    if np.any(np.abs(normals @ target - b) > tolerance + 0.035 * along):
        return None
    # With sparse views stay within the scan sphere (plus location error).
    # Distant lingering icons need a long baseline and an in-range observation.
    limit = 200 if len(views) >= 6 and along.min() <= 110 else 110
    if np.any(along < lengths - 6) or np.any(along > limit) or np.any(inside & (along > lengths + 5)):
        return None
    return target.tolist()


def _passes(tracks):
    """Rejoin short single-icon gaps in saved runs without changing their evidence IDs."""
    passes = []
    for i, track in enumerate(tracks):
        if track.get('arrow_only'):
            continue
        sample = track['samples'][0]
        # If either frame contains several icons, leave the one-to-one decision
        # to record_frame. Never guess which one reappeared after a gap.
        if (passes and passes[-1][-1] == i - 1 and tracks[i - 1]['last'] < track['first']
                and (i < 2 or tracks[i - 2]['last'] < tracks[i - 1]['first'])
                and (i + 1 == len(tracks) or track['last'] < tracks[i + 1]['first'])
                and _continues(tracks[i - 1], sample, track['first'])):
            passes[-1].append(i)
        else:
            passes.append([i])
    return passes


def group_reports(tracks):
    """Conservative candidate list for the dashboard and report, with original report IDs."""
    groups = []
    for batch in _passes(tracks):
        first = tracks[batch[0]]
        point = first['samples'][0][2:4]
        if point[0] is None:
            groups.append({'ids': batch, 'point': None})
            continue
        fit = _fit([tracks[k] for k in batch])
        current = {'ids': batch, 'point': fit or point, 'fitted': fit is not None}
        # A repeat pass anywhere in this sweep must agree with all earlier rays.
        near = [g for g in groups if g['point'] is not None and math.dist(point, g['point']) <= 180
                and first['first'] > tracks[g['ids'][-1]]['last']]
        singles = [g for g in near if not g.get('fitted')]
        choices = [(g,) for g in near]
        choices.extend((a, b) for a, b in combinations(singles[-12:], 2)
                       if tracks[a['ids'][-1]]['last'] < tracks[b['ids'][0]]['first'])
        fits = []
        for choice in choices:
            ids = [k for g in choice for k in g['ids']] + batch
            target = _fit([tracks[k] for k in ids])
            if target is not None:
                fits.append((choice, ids, target))
        # Several triples can describe the same crossing. Require a single joint fit,
        # never the transitive union of incompatible pairs or simultaneous icons.
        if len(fits) > 1:
            ids = sorted({k for _, indices, _ in fits for k in indices})
            target = _fit([tracks[k] for k in ids])
            if target and all(math.dist(target, p) <= 3 for _, _, p in fits):
                fits = [([g for g in near if g['ids'][0] in ids], ids, target)]
        if len(fits) == 1:
            choice, ids, target = fits[0]
            for g in choice:
                groups.remove(g)
            current = {'ids': ids, 'point': target, 'fitted': True}
        groups.append(current)
    return groups


def _points_at(samples, target):
    """Check a projected pass against a known map pin, not against another projection."""
    for px, pz, x, z, dx, dy, _ in samples:
        if math.hypot(dx, dy) < 50:
            if math.dist((x, z), target) > 6:
                return False
            continue
        # A rim icon gives a forward bearing, not a distance. Never collapse
        # nearby pins just because the flight passed through the same area.
        vx, vz = x - px, z - pz
        length = math.hypot(vx, vz)
        if length < 1:
            return False
        tx, tz = target[0] - px, target[1] - pz
        along = (tx * vx + tz * vz) / length
        lateral = abs(tx * vz - tz * vx) / length
        if not length - 6 <= along <= 110 or lateral > max(6, 3 + 0.035 * along):
            return False
    return True


def map_reports(tracks):
    """One photo per compatible pin. Never suppress alerts or change the raw census."""
    reports = [g for g in group_reports(tracks) if g['point'] is not None]
    # Prefer the most supported fit. Keep the anchor fixed to avoid chains of
    # nearby projections pulling the pin away from the actual observations.
    reports.sort(key=lambda g: (g['fitted'], sum(len(tracks[i]['samples']) for i in g['ids'])), reverse=True)
    pins = []
    for report in reports:
        matches = []
        for pin in pins:
            if not pin['fitted']:
                continue
            if report['fitted']:
                if math.dist(report['point'], pin['point']) > 6:
                    continue
            elif not all(_points_at(tracks[i]['samples'], pin['point']) for i in report['ids']):
                continue
            # Two simultaneously visible icons always get separate photos.
            if any(tracks[i]['first'] <= tracks[j]['last'] and tracks[j]['first'] <= tracks[i]['last']
                   for i in report['ids'] for j in pin['ids']):
                continue
            matches.append(pin)
        if len(matches) == 1:
            matches[0]['ids'].extend(report['ids'])
        else:
            pins.append(report)
    return pins
