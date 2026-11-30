import numpy as np

from shared.landmarks import LEFT, MOUTH, RIGHT


def _ratio(area, vertical, corners):
    width = np.linalg.norm(area[corners[0]] - area[corners[1]])
    return np.mean([np.linalg.norm(area[top] - area[bottom]) for top, bottom in vertical]) / max(width, 1e-6)


def mouth_baseline_features(points, pitch, yaw, roll):
    left, right, mouth = (points[list(indices)] for indices in (LEFT, RIGHT, MOUTH))
    left_ear = _ratio(left, [(1, 5), (2, 4)], (0, 3))
    right_ear = _ratio(right, [(1, 5), (2, 4)], (0, 3))
    mar = _ratio(mouth, [(1, 7), (2, 6), (3, 5)], (0, 4))
    left_center, right_center = left.mean(axis=0), right.mean(axis=0)
    distance = max(np.linalg.norm(left_center - right_center), 1e-6)
    center = (left_center + right_center) / 2
    coordinates = ((np.vstack((left, right, mouth)) - center) / distance).ravel()
    return np.array([mar, left_ear, right_ear, (left_ear + right_ear) / 2, pitch, yaw, roll, *coordinates])
