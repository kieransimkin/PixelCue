"""Continuous video analysis of firmly settled foot placements.

Public API: ``analyse_foot_placements``. Each event is a final stable stance
position, not initial touchdown. No model download is performed. PixelCue's
existing sparse video tagger is intentionally not used for frame timing.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image

from . import __version__
from .footprint_events import SettledPlacementDetector, SubjectTracker
from .footprint_masks import MAX_MASK_PIXELS, extract_footprint
from .footprint_pose import make_pose_backend
from .visual_sequence import _global_pair_motion

SCHEMA = 'pixelcue.foot-placements/1'
OBSERVATIONS_SCHEMA = 'pixelcue.foot-observations/1'
MAX_VIDEO_BYTES = 2 * 1024**3
MAX_OBSERVATION_BYTES = 128 * 1024**2
MAX_FRAMES = 180000
MAX_SUBJECTS = 64
MAX_FEET = 16


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be an integer in {minimum}..{maximum}')


def _number(value, name, minimum=0., maximum=1.):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not minimum <= value <= maximum):
        raise ValueError(f'{name} must be finite in {minimum}..{maximum}')


def _points(value, name, minimum=1, maximum=256):
    try:
        points = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must contain finite [x,y] pairs') from error
    if (points.ndim != 2 or points.shape[1] != 2 or
            not minimum <= len(points) <= maximum or not np.isfinite(points).all()
            or np.any(np.abs(points) > 1000000)):
        raise ValueError(f'{name} must contain {minimum}..{maximum} finite [x,y] pairs')
    return points


def _name(value, name):
    if not isinstance(value, str) or not 1 <= len(value) <= 128 or any(ord(c)<32 for c in value):
        raise ValueError(f'{name} must be a nonempty string of at most 128 characters')


def _validate_subjects(subjects, *, require_tracks=False):
    if not isinstance(subjects, list) or len(subjects) > MAX_SUBJECTS:
        raise ValueError(f'Expected a list of at most {MAX_SUBJECTS} subjects per frame')
    tracks = set()
    for subject in subjects:
        if not isinstance(subject, dict):
            raise ValueError('Each subject must be an object')
        _name(subject.get('subject_type'), 'subject_type')
        if require_tracks or 'track_id' in subject:
            _name(subject.get('track_id'), 'track_id')
            if subject['track_id'] in tracks:
                raise ValueError('Duplicate track_id in one frame')
            tracks.add(subject['track_id'])
        box = subject.get('bbox')
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError('Subject bbox must be [x1,y1,x2,y2]')
        for coordinate in box:
            _number(coordinate, 'bbox coordinate', -100000, 100000)
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError('Subject bbox must have positive width and height')
        feet = subject.get('feet')
        if not isinstance(feet, list) or len(feet) > MAX_FEET:
            raise ValueError(f'Expected at most {MAX_FEET} feet per subject')
        names = set()
        for foot in feet:
            if not isinstance(foot, dict):
                raise ValueError('Each foot must be an object')
            _name(foot.get('foot_id'), 'foot_id')
            if foot['foot_id'] in names:
                raise ValueError('Duplicate foot_id for one subject/frame')
            names.add(foot['foot_id'])
            points = _points(foot.get('points'), 'Foot points', maximum=32)
            point_names = foot.get('point_names')
            if point_names is not None:
                if not isinstance(point_names, (list, tuple)) or len(point_names) != len(points):
                    raise ValueError('point_names must match the foot points')
                for point_name in point_names:
                    _name(point_name, 'point name')
                if len(set(point_names)) != len(point_names):
                    raise ValueError('point_names must be unique within a foot')
            _number(foot.get('confidence'), 'Foot confidence')
            if 'grounded' in foot and type(foot['grounded']) is not bool:
                raise ValueError('grounded must be a boolean when supplied')
            if 'polygon' in foot:
                _points(foot['polygon'], 'Foot polygon', minimum=3, maximum=256)


def _load_observations(path, source):
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file() or path.stat().st_size > MAX_OBSERVATION_BYTES:
        raise ValueError('Observation sidecar must be one JSON file of at most 128 MiB')
    def reject_constant(value):
        raise ValueError(f'Non-finite JSON number is not allowed: {value}')
    data = json.loads(path.read_text(encoding='utf-8'), parse_constant=reject_constant)
    if not isinstance(data, dict) or data.get('schema') != OBSERVATIONS_SCHEMA:
        raise ValueError(f'Observation sidecar schema must be {OBSERVATIONS_SCHEMA}')
    declared = data.get('source', {})
    if not isinstance(declared, dict):
        raise ValueError('Observation source must be an object with sha256, width and height')
    if any(declared.get(key) != source[key] for key in ('sha256', 'width', 'height')):
        raise ValueError('Observation source hash/dimensions do not match this video')
    rows = data.get('frames')
    if not isinstance(rows, list) or len(rows) > MAX_FRAMES:
        raise ValueError(f'Observation frames must be a list of at most {MAX_FRAMES} entries')
    frames, previous = {}, -1
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Each observation frame must be an object')
        index = row.get('frame_index')
        _integer(index, 'Observation frame_index', 0, 1800000)
        if index <= previous:
            raise ValueError('Observation frame indices must be unique and strictly increasing')
        subjects = row.get('subjects')
        _validate_subjects(subjects, require_tracks=True)
        frames[index] = subjects
        previous = index
    return frames


def _prepare_subjects(subjects, bgr, diagnostics):
    """Prepare stable, named landmarks while retaining partially clipped feet."""
    import cv2
    height, width = bgr.shape[:2]
    result = []
    for subject in subjects:
        feet = []
        for original in subject['feet']:
            foot = dict(original)
            points = np.asarray(foot['points'], dtype=float)
            inside = ((points[:, 0] >= 0) & (points[:, 0] < width)
                      & (points[:, 1] >= 0) & (points[:, 1] < height))
            if not inside.any():
                diagnostics['feet_outside_frame'] += 1
                continue
            if not inside.all():
                diagnostics['partially_visible_feet'] += 1

            visible_indices = np.flatnonzero(inside)
            visible_points = points[inside]
            names = foot.get('point_names')
            if names is None:
                landmark_ids = [('index', int(index)) for index in visible_indices]
            else:
                landmark_ids = [('name', names[index]) for index in visible_indices]

            stability_points = visible_points
            stability_ids = list(landmark_ids)
            if 'polygon' in foot:
                polygon = np.asarray(foot['polygon'], dtype=float)
                stability_points = np.concatenate((visible_points, polygon), axis=0)
                stability_ids.extend(('polygon', index) for index in range(len(polygon)))

            expected_count = foot.pop('_expected_point_count', len(points))
            foot['_visible_points'] = visible_points
            foot['_stability_points'] = stability_points
            foot['_stability_ids'] = tuple(stability_ids)
            foot['landmark_visibility'] = (
                'partial' if not inside.all() or expected_count > len(visible_points) else 'full'
            )
            foot['visible_point_count'] = int(len(visible_points))
            foot['expected_point_count'] = int(expected_count)
            if names is not None:
                foot['visible_point_names'] = [names[index] for index in visible_indices]

            if 'polygon' not in foot:
                cx, cy = visible_points.mean(axis=0)
                radius = max(4, min(64, int((subject['bbox'][3]-subject['bbox'][1])*.06)))
                x1, y1 = max(0, int(cx)-radius), max(0, int(cy)-radius)
                x2, y2 = min(width, int(cx)+radius+1), min(height, int(cy)+radius+1)
                patch = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                if patch.size:
                    foot['_appearance'] = cv2.resize(
                        patch, (12, 12), interpolation=cv2.INTER_AREA
                    ).astype(np.float32)/255.
            feet.append(foot)
        result.append(dict(subject, feet=feet))
    return result


def _camera_image(bgr):
    height, width = bgr.shape[:2]
    factor = min(1., 384/max(height, width))
    image = Image.fromarray(bgr[:, :, ::-1])
    if factor < 1:
        smaller = image.resize((max(1, round(width*factor)), max(1, round(height*factor))), Image.Resampling.BILINEAR)
        image.close()
        return smaller
    return image


def _background_motion(previous, current, previous_subjects, current_subjects,
                       source_size, dt):
    width, height = source_size
    mask = np.full((previous.height, previous.width), 255, dtype=np.uint8)
    sx, sy = previous.width/width, previous.height/height
    for subject in previous_subjects+current_subjects:
        box = subject['bbox']
        pad = max(3, (box[3]-box[1])*.04)
        x1, y1 = max(0, int((box[0]-pad)*sx)), max(0, int((box[1]-pad)*sy))
        x2, y2 = min(previous.width, math.ceil((box[2]+pad)*sx)), min(previous.height, math.ceil((box[3]+pad)*sy))
        mask[y1:y2, x1:x2] = 0
    receipt = _global_pair_motion(previous, current, dt, feature_mask=mask, dense=False)
    if receipt['status'] != 'measured':
        return None, receipt.get('reason', 'camera motion unavailable')
    matrix = np.eye(3)
    matrix[:2] = receipt['affine_matrix']
    scaling = np.diag([sx, sy, 1.])
    return np.linalg.inv(scaling) @ matrix @ scaling, None


def _clock(frame):
    if frame.pts is None or frame.time_base is None:
        return None
    seconds = float(frame.pts*frame.time_base)
    return seconds if math.isfinite(seconds) else None


def _unchanged(path, before):
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError('Source video changed during foot-placement analysis')


def analyse_foot_placements(path, *, pose_backend='auto', models_dir=None,
                           model_paths=None, device='cpu', max_frames=18000,
                           start_frame=0, end_frame=None, min_contact_frames=3,
                           min_swing_frames=2, max_gap_frames=2,
                           confidence_threshold=.35, contact_speed_threshold=.025,
                           release_speed_threshold=.06, max_events=10000,
                           camera_motion=True, ground_roi=None, observations_path=None):
    """Return a chronological ``placements`` list with same-frame footprint masks.

    ``start_frame`` is inclusive and ``end_frame`` exclusive, both zero-based
    decoded source indices. Every frame in the bounded interval is inspected.
    Stance position is only confirmed after ``min_contact_frames``; the event's
    index points back to the beginning of its final stable plateau.
    """
    _integer(max_frames, 'max_frames', 1, MAX_FRAMES)
    _integer(start_frame, 'start_frame', 0, 1800000)
    if end_frame is not None:
        _integer(end_frame, 'end_frame', start_frame+1, 1800001)
    _integer(min_contact_frames, 'min_contact_frames', 2, 120)
    _integer(min_swing_frames, 'min_swing_frames', 1, 120)
    _integer(max_gap_frames, 'max_gap_frames', 0, 120)
    _integer(max_events, 'max_events', 1, 10000)
    _number(confidence_threshold, 'confidence_threshold')
    _number(contact_speed_threshold, 'contact_speed_threshold', .00001, 1.)
    _number(release_speed_threshold, 'release_speed_threshold', .00001, 1.)
    if release_speed_threshold <= contact_speed_threshold:
        raise ValueError('release_speed_threshold must exceed contact_speed_threshold')
    if type(camera_motion) is not bool:
        raise ValueError('camera_motion must be boolean')
    if pose_backend not in {'auto', 'human', 'animal', 'observations'}:
        raise ValueError('pose_backend must be auto, human, animal or observations')
    if not isinstance(device, str) or device not in {'cpu', 'cuda'}:
        raise ValueError('device must be cpu or cuda')
    if model_paths is not None and (not isinstance(model_paths, dict) or
            any(not isinstance(k, str) or not isinstance(v, str) for k,v in model_paths.items())):
        raise ValueError('model_paths must map names to local path/configuration strings')
    if observations_path is not None and pose_backend != 'observations':
        raise ValueError('observations_path requires pose_backend=observations')
    if pose_backend == 'observations' and observations_path is None:
        raise ValueError('pose_backend=observations requires observations_path')
    if pose_backend == 'observations' and model_paths:
        raise ValueError('model_paths do not apply to observation sidecars')
    if ground_roi is not None:
        ground_roi = _points(ground_roi, 'ground_roi', minimum=3).tolist()
        import cv2
        if cv2.contourArea(np.asarray(ground_roi, dtype=np.float32)) < 1:
            raise ValueError('ground_roi must enclose a positive area')

    source_path = Path(path).expanduser().resolve(strict=True)
    before = source_path.stat()
    if not source_path.is_file() or before.st_size > MAX_VIDEO_BYTES:
        raise ValueError('Expected one local video of at most 2 GiB')
    started = time.monotonic()
    with source_path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    import av
    try:
        container = av.open(str(source_path))
    except av.error.FFmpegError as error:
        raise ValueError(f'Cannot decode source video: {error}') from error
    backend = None
    previous_image = None
    diagnostics = Counter()
    issues = []
    frames = None
    detector = SettledPlacementDetector(min_contact_frames=min_contact_frames,
        min_swing_frames=min_swing_frames, max_gap_frames=max_gap_frames,
        confidence_threshold=confidence_threshold, contact_speed_threshold=contact_speed_threshold,
        release_speed_threshold=release_speed_threshold, max_events=max_events)
    tracker = SubjectTracker(max_gap_frames)
    coverage = dict(start_frame=start_frame, end_frame=end_frame, max_frames=max_frames,
                    analysed_frames=0, decoded_frames=0, frame_stride=1, exhaustive=False,
                    reached_eof=False, truncated=False, camera_motion_requested=camera_motion)
    source = dict(name=source_path.name, sha256=digest, bytes=before.st_size, kind='video')
    result = dict(schema=SCHEMA, pixelcue_version=__version__, status='completed',
                  event_definition='final_settled_position', source=source,
                  coverage=coverage, placements=[], diagnostics=diagnostics, warnings=issues,
                  backend=dict(name=pose_backend, downloads_allowed=False),
                  parameters=dict(min_contact_frames=min_contact_frames, min_swing_frames=min_swing_frames,
                    max_gap_frames=max_gap_frames, confidence_threshold=confidence_threshold,
                    contact_speed_threshold=contact_speed_threshold,
                    release_speed_threshold=release_speed_threshold, max_events=max_events,
                    ground_roi=ground_roi),
                  limits=[
                      'Ground contact and firmness are visual estimates, not force measurements.',
                      'The mask is an image-space outline; a hidden sole/contact patch cannot be recovered.',
                      'Landmark confidence is not a calibrated placement probability.',
                      'Occlusion, crossings, low frame rate, motion blur and unsupported views can miss placements.',
                      'Frame numbers refer to decoded presentation order. Coordinates use the raw decoded raster; display rotation is not applied.',
                  ])
    previous_subjects, previous_time = [], None
    world_from_frame = np.eye(3)
    finish_reason = 'end_of_video'
    try:
        if not container.streams.video:
            raise ValueError('Input has no video stream')
        stream = container.streams.video[0]
        source.update(width=stream.codec_context.width, height=stream.codec_context.height,
                      stream_index=stream.index, time_base=str(stream.time_base),
                      timestamp_origin='decoded_pts', frame_index_base=0, frame_number_base=1)
        if source['width'] <= 0 or source['height'] <= 0 or source['width']*source['height'] > MAX_MASK_PIXELS:
            raise ValueError(f'Video dimensions must be positive and at most {MAX_MASK_PIXELS} pixels')
        if ground_roi is not None and any(x<0 or x>=source['width'] or y<0 or y>=source['height'] for x,y in ground_roi):
            raise ValueError('ground_roi must lie inside the decoded source raster')
        if pose_backend == 'observations':
            frames = _load_observations(observations_path, source)
            result['backend']['contact_source'] = 'caller supplied observations bound to source hash'
        else:
            try:
                backend = make_pose_backend(pose_backend, models_dir=models_dir,
                                            model_paths=model_paths, device=device)
            except (FileNotFoundError, ImportError, RuntimeError, OSError) as error:
                result['status'] = 'unavailable'
                issues.append(str(error))
                return result
            result['backend'].update(getattr(backend, 'metadata', {}))
        try:
            for index, frame in enumerate(container.decode(stream)):
                coverage['decoded_frames'] += 1
                if index < start_frame:
                    continue
                if end_frame is not None and index >= end_frame:
                    finish_reason = 'analysis_limit'
                    coverage['exhaustive'] = True
                    break
                if coverage['analysed_frames'] >= max_frames:
                    finish_reason = 'analysis_limit'
                    coverage['truncated'] = True
                    issues.append('Frame budget reached; remaining source frames were not analysed.')
                    break
                if frame.width != source['width'] or frame.height != source['height']:
                    raise ValueError('Video changes raster dimensions; split it into constant-size clips')
                bgr = frame.to_ndarray(format='bgr24')
                seconds = _clock(frame)
                if seconds is None:
                    diagnostics['missing_timestamps'] += 1
                subjects = frames.get(index, []) if frames is not None else backend.infer(bgr)
                if frames is not None and index not in frames:
                    diagnostics['missing_observation_frames'] += 1
                _validate_subjects(subjects, require_tracks=frames is not None)
                coverage['analysed_frames'] += 1
                coverage['last_frame_index'] = index
                image = _camera_image(bgr)
                discontinuity = False
                if previous_image is not None:
                    dt = seconds-previous_time if seconds is not None and previous_time is not None else 1/30
                    if dt <= 0 or dt > .25:
                        diagnostics['clock_discontinuities'] += 1
                        discontinuity = True
                    elif camera_motion:
                        matrix, reason = _background_motion(previous_image, image, previous_subjects,
                                                           subjects, (frame.width, frame.height), dt)
                        if matrix is None:
                            diagnostics['unavailable_camera_transitions'] += 1
                            if reason not in issues and len(issues) < 12:
                                issues.append('Camera correction: '+str(reason))
                            discontinuity = True
                        else:
                            world_from_frame = world_from_frame @ np.linalg.inv(matrix)
                            diagnostics['camera_transitions'] += 1
                    else:
                        # Even with an explicitly locked camera, a hard scene cut
                        # must not connect the previous stance to a different scene.
                        delta = np.mean(np.abs(np.asarray(image, dtype=float)-np.asarray(previous_image, dtype=float)))/255
                        if delta > .45:
                            diagnostics['scene_cuts'] += 1
                            discontinuity = True
                if discontinuity:
                    detector.reset('discontinuity')
                    tracker.clear()
                    world_from_frame = np.eye(3)
                if previous_image is not None:
                    previous_image.close()
                previous_image, previous_time, previous_subjects = image, seconds, subjects
                tracked = tracker.update(subjects, index)
                tracked = _prepare_subjects(tracked, bgr, diagnostics)
                diagnostics['subject_observations'] += len(tracked)
                detector.update(index, seconds, tracked, world_from_frame=world_from_frame, ground_roi=ground_roi)
                if detector.limit_reached:
                    coverage['truncated'] = True
                    finish_reason = 'analysis_limit'
                    issues.append('Placement limit reached; remaining placements were not returned.')
                    break
            else:
                coverage['reached_eof'] = True
                coverage['exhaustive'] = True
        except av.error.FFmpegError as error:
            issues.append(f'Decode failed after {coverage["analysed_frames"]} analysed frames: {error}')
            diagnostics['decode_errors'] += 1
            finish_reason = 'analysis_limit'
            coverage['truncated'] = True
        if coverage['analysed_frames'] == 0:
            raise ValueError('No source video frame exists within the requested interval')
        events = detector.finish(finish_reason)
        if detector.limit_reached:
            coverage['truncated'] = True
            issues.append('Placement limit reached; additional placements were omitted.')
        diagnostics['ambiguous_subject_matches'] = tracker.ambiguous_matches
        if (coverage['truncated'] or any(diagnostics.get(k) for k in (
                'missing_timestamps', 'missing_observation_frames', 'unavailable_camera_transitions',
                'clock_discontinuities', 'decode_errors'))):
            result['status'] = 'partial'
        _unchanged(source_path, before)
    finally:
        container.close()
        if previous_image is not None:
            previous_image.close()
        if backend is not None:
            close = getattr(backend, 'close', None)
            if close:
                close()
        result['timing'] = dict(total_seconds=round(time.monotonic()-started, 4))

    # Re-decode original frames exactly, rather than substituting the later
    # confirmation frame or an approximate keyframe seek. Only poses are retained
    # during pass one, so memory is independent of video duration/resolution.
    by_frame = {}
    for event in events:
        by_frame.setdefault(event['frame_index'], []).append(event)
    if by_frame:
        maximum = max(by_frame)
        with av.open(str(source_path)) as mask_container:
            for index, frame in enumerate(mask_container.decode(video=0)):
                if index > maximum:
                    break
                if index not in by_frame:
                    continue
                bgr = frame.to_ndarray(format='bgr24')
                for event in by_frame.pop(index):
                    foot, bbox = event.pop('_foot'), event.pop('_subject_bbox')
                    try:
                        event['footprint'] = extract_footprint(bgr, foot, subject_bbox=bbox)
                        event['warnings'] = list(event['footprint'].get('warnings', []))
                    except (ValueError, RuntimeError) as error:
                        event['footprint'] = None
                        event['warnings'] = [f'Footprint unavailable: {error}']
                        diagnostics['unavailable_footprints'] += 1
                        result['status'] = 'partial'
                    event['pts'] = frame.pts
                    event['time_base'] = str(frame.time_base) if frame.time_base else None
                    if event['initial_contact']:
                        event['warnings'].append('Foot was already planted when its track began; landing was not observed.')
                    if event['ground_contact_is_inferred']:
                        event['warnings'].append('Floor contact is inferred from pose/scene motion; physical load is not measured.')
                    result['placements'].append(event)
        if by_frame:
            raise ValueError('A selected placement frame was missing on the mask decode pass')
    _unchanged(source_path, before)
    result['placements'].sort(key=lambda item: (item['frame_index'], item['track_id'], item['foot_id']))
    result['timing']['total_seconds'] = round(time.monotonic()-started, 4)
    return result
