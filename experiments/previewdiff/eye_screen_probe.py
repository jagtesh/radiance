"""Apply fixed exploratory eye screens to an iris_geometry_probe receipt.

This is an offline research tool, not a calibrated anatomy acceptance gate.
No face or ineligible eyes mean unassessed, never a clean-image verdict.
"""
import argparse
import hashlib
import json
from pathlib import Path


def screen_face(face, spec):
    limits = spec['eligibility']
    eyes = face['eyes_image_left_to_right']
    eligible = (abs(face['head_yaw_deg']) < limits['abs_head_yaw_deg_max']
                and abs(face['head_pitch_deg']) < limits['abs_head_pitch_deg_max']
                and len(eyes) == 2
                and all(eye['iris_radius_px'] >= limits['iris_radius_px_min']
                        and eye['lid_opening_over_width'] >= limits['lid_opening_over_width_min']
                        for eye in eyes))
    if not eligible:
        return {'status': 'unassessed', 'signals': [],
                'reason': 'Head pose, eye opening or iris resolution outside the fixed screen limits.'}
    signals = []
    if face['outward_divergence'] > spec['signals']['outward_iris_position_gap_gt']:
        signals.append({'issue': 'outward_iris_misalignment', 'location': 'both eyes',
                        'measured_gap': face['outward_divergence']})
    weak = spec['signals']['weak_dark_center']
    contrast = [None if eye['iris_ring_median'] is None else
                eye['iris_ring_median'] - eye['pupil_core_p20'] for eye in eyes]
    for i, eye in enumerate(eyes):
        if (contrast[i] is not None and contrast[1-i] is not None
                and contrast[i] < weak['ring_median_minus_core_p20_lt']
                and eye['pupil_core_p20'] > weak['core_p20_gt']
                and contrast[1-i] > weak['other_eye_contrast_gt']):
            signals.append({'issue': 'bright_eye_without_clear_dark_center',
                            'location': 'image-left eye' if i == 0 else 'image-right eye',
                            'center_xy': eye['center_xy'], 'contrast': contrast[i]})
    return {'status': 'review' if signals else 'no_eye_signal', 'signals': signals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_text())
    if not receipt.get('complete'):
        raise ValueError('Incomplete measurements must not produce screen results')
    spec = json.loads(args.spec.read_text())
    rows = []
    for row in receipt['rows']:
        faces = [screen_face(face, spec) for face in row['faces']]
        status = ('review' if any(face['status'] == 'review' for face in faces)
                  else 'unassessed' if not faces or any(face['status'] == 'unassessed' for face in faces)
                  else 'no_eye_signal')
        rows.append({k: row[k] for k in ('id', 'image', 'sha256', 'expected', 'label_source') if k in row}
                    | {'status': status, 'faces': faces})
    result = {'scope': 'Localized research eye signals, not defect probabilities or image acceptance.',
              'spec_sha256': hashlib.sha256(args.spec.read_bytes()).hexdigest(),
              'receipt_sha256': hashlib.sha256(args.receipt.read_bytes()).hexdigest(),
              'rows': rows, 'complete': True}
    with args.output.open('x') as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({'rows': len(rows), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
