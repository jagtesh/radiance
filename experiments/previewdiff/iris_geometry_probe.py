"""Research eye-alignment measurements, not a general anatomy classifier.

Uses versioned MediaPipe FaceLandmarker estimates, then reports the horizontal
iris location in each eyelid opening. A large positive right-minus-left gap is
outward divergence for a near-frontal face. No threshold is calibrated here.
Landmarks can be inferred even when a pupil is absent: they do not prove pupils.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import mediapipe as mp
    import numpy as np
    from PIL import Image
    from mediapipe.tasks.python import BaseOptions, vision
    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(args.model), delegate=BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE, num_faces=6,
        output_facial_transformation_matrixes=True)
    manifest = json.loads(args.cases.read_text())
    receipt = {'scope': 'Geometry diagnostic: iris estimates and pupil pixels, no calibrated artifact decision threshold.',
        'mediapipe_version': mp.__version__, 'model': 'FaceLandmarker float16 version1',
        'model_sha256': hashlib.file_digest(args.model.open('rb'), 'sha256').hexdigest(),
        'iris_indexing': '33/133 around iris468; 362/263 around iris473; eyes sorted by image x', 'rows': []}
    initialization_start = time.monotonic()
    with vision.FaceLandmarker.create_from_options(options) as detector:
        receipt['detector_initialization_s'] = time.monotonic() - initialization_start
        for row in manifest['cases']:
            case_start = time.monotonic()
            path = args.cases.parent / row['image']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
            frame = np.asarray(Image.open(path).convert('RGB'))
            h, w = frame.shape[:2]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            start = time.monotonic()
            result = detector.detect(image)
            elapsed = time.monotonic() - start
            faces = []
            for index, landmarks in enumerate(result.face_landmarks):
                points = np.array([[p.x*w, p.y*h] for p in landmarks])
                eyes = []
                for c1, c2, center, ring, upper, lower in [(33, 133, 468, [469,470,471,472],159,145),
                                              (362, 263, 473, [474,475,476,477],386,374)]:
                    a, b = sorted([points[c1], points[c2]], key=lambda p: p[0])
                    vector = b-a
                    u = float(np.dot(points[center]-a, vector) / np.dot(vector, vector))
                    radius = float(np.mean(np.linalg.norm(points[ring]-points[center], axis=1)))
                    cx, cy = points[center]
                    yy, xx = np.mgrid[0:h, 0:w]
                    distance = np.sqrt((xx-cx)**2 + (yy-cy)**2)
                    gray = np.asarray(Image.fromarray(frame).convert('L'))
                    core = gray[distance <= max(.3*radius, 1)]
                    iris_ring = gray[(distance >= .55*radius) & (distance <= .85*radius)]
                    eyes.append({'center_xy': points[center].tolist(), 'corner_a_xy': a.tolist(),
                        'corner_b_xy': b.tolist(), 'horizontal_position': u, 'iris_radius_px': radius,
                        'lid_opening_over_width': float(np.linalg.norm(points[upper]-points[lower])/np.linalg.norm(vector)),
                        'pupil_core_p20': float(np.quantile(core, .2)),
                        'iris_ring_median': float(np.median(iris_ring)) if len(iris_ring) else None})
                eyes.sort(key=lambda eye: eye['center_xy'][0])
                matrix = np.asarray(result.facial_transformation_matrixes[index])
                rotation = matrix[:3,:3]
                rotation = rotation / np.linalg.norm(rotation, axis=0)
                yaw = math.degrees(math.atan2(rotation[0,2], rotation[2,2]))
                pitch = math.degrees(math.atan2(-rotation[1,2], math.hypot(rotation[0,2], rotation[2,2])))
                faces.append({'eyes_image_left_to_right': eyes,
                    'outward_divergence': eyes[1]['horizontal_position']-eyes[0]['horizontal_position'],
                    'head_yaw_deg': yaw, 'head_pitch_deg': pitch,
                    'geometry_eligible': abs(yaw)<15 and abs(pitch)<20 and all(
                        eye['iris_radius_px']>=5 and eye['lid_opening_over_width']>=.12 for eye in eyes),
                    'landmarks': points.tolist()})
            record = {**row, 'elapsed_s': elapsed,
                      'image_io_hash_and_analysis_s': time.monotonic() - case_start, 'faces': faces}
            receipt['rows'].append(record)
            (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))
            print(json.dumps({'id': row['id'], 'elapsed_s': elapsed, 'faces': [
                {k:v for k,v in face.items() if k!='landmarks'} for face in faces]}), flush=True)
    receipt['complete'] = True
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
