import numpy as np


LEFT = (33, 160, 158, 133, 153, 144)
RIGHT = (362, 385, 387, 263, 373, 380)
MOUTH = (61, 39, 0, 269, 291, 405, 17, 181)


def regions(rgb, points, task):
    crops = []
    for indices in ([LEFT, RIGHT] if task == "eye" else [MOUTH]):
        area = points[list(indices)]
        low, high = area.min(axis=0), area.max(axis=0)
        center, half = (low + high) / 2, 0.7 * max(high - low)
        width, height = rgb.shape[1], rgb.shape[0]
        left, top = np.clip(np.floor(center - half).astype(int), [0, 0], [width, height])
        right, bottom = np.clip(np.ceil(center + half).astype(int), [0, 0], [width, height])
        if half < 2 or left >= right or top >= bottom:
            return []
        crops.append(rgb[top:bottom, left:right])
    return crops


def features(points, task):
    ratios, normalized = [], []
    for indices in ([LEFT, RIGHT] if task == "eye" else [MOUTH]):
        area = points[list(indices)]
        pairs = [(1, 5), (2, 4)] if task == "eye" else [(1, 7), (2, 6), (3, 5)]
        corners = 3 if task == "eye" else 4
        width = max(np.linalg.norm(area[0] - area[corners]), 1e-6)
        ratios.append(np.mean([np.linalg.norm(area[upper] - area[lower]) for upper, lower in pairs]) / width)
        normalized.extend(((area - area.mean(axis=0)) / width).ravel())
    return np.array([np.mean(ratios), *normalized], dtype=np.float32)


class FaceLandmarks:
    def __init__(self, task_file):
        import mediapipe as mp

        self.mp = mp
        self.detector = mp.tasks.vision.FaceLandmarker.create_from_options(
            mp.tasks.vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(task_file)),
                num_faces=2,
                output_facial_transformation_matrixes=True,
            )
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detector.close()

    def detect(self, rgb):
        detection = self.detect_with_pose(rgb)
        return detection[:3] if detection is not None else None

    def detect_with_pose(self, rgb):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.detector.detect(image)
        if len(result.face_landmarks) != 1 or not result.facial_transformation_matrixes:
            return None
        height, width = rgb.shape[:2]
        points = np.asarray([(point.x * width, point.y * height) for point in result.face_landmarks[0]])
        rotation = np.asarray(result.facial_transformation_matrixes[0])[:3, :3]
        pitch = np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2]))
        yaw = np.degrees(np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2])))
        roll = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
        return points, float(pitch), float(yaw), float(roll)
