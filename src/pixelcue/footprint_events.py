"""Per-foot settled-stance events, independent of pose inference and video I/O.

The selected frame is the beginning of the LAST confirmed stable position in a
stance. A heel strike, roll, slide or lift is not itself a settled placement.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

import numpy as np


def transform_points(points, matrix):
    values = np.asarray(points, dtype=float)
    return (np.column_stack((values, np.ones(len(values)))) @ matrix.T)[:, :2]


def _iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0., right-left)*max(0., bottom-top)
    return intersection / max(1., (a[2]-a[0])*(a[3]-a[1]) +
                              (b[2]-b[0])*(b[3]-b[1]) - intersection)


class SubjectTracker:
    """Bounded motion/overlap association; uncertain identities start new tracks.

    This is geometric tracking, not identity recognition. Candidate pairs must
    be mutual unambiguous matches. Crossings/long occlusions can split tracks.
    """
    def __init__(self, max_gap_frames=2):
        self.tracks = {}
        self.next_id = 1
        self.max_gap = max_gap_frames
        self.ambiguous_matches = 0

    def clear(self):
        self.tracks.clear()

    def update(self, subjects, frame_index):
        self.tracks = {k: v for k, v in self.tracks.items()
                       if frame_index-v['frame'] <= self.max_gap+1}
        if any('track_id' in subject for subject in subjects):
            if not all('track_id' in subject for subject in subjects):
                raise ValueError('All observations in a frame must have track_id')
            if len({s['track_id'] for s in subjects}) != len(subjects):
                raise ValueError('Duplicate subject track_id in one frame')
            return subjects
        candidates = []
        for key, old in self.tracks.items():
            for i, subject in enumerate(subjects):
                if subject['subject_type'] != old['subject_type']:
                    continue
                box = np.asarray(subject['bbox'], dtype=float)
                predicted = old['bbox'] + old['velocity']*(frame_index-old['frame'])
                scale = max(1., predicted[3]-predicted[1], box[3]-box[1])
                distance = np.linalg.norm((box[:2]+box[2:]-predicted[:2]-predicted[2:])/2)/scale
                overlap = _iou(predicted, box)
                if overlap >= .1 or distance <= .5:
                    candidates.append((1-overlap+distance, key, i))
        by_track, by_subject = {}, {}
        for cost, key, i in sorted(candidates):
            by_track.setdefault(key, []).append((cost, i))
            by_subject.setdefault(i, []).append((cost, key))
        matches = {}
        for key, choices in by_track.items():
            cost, i = choices[0]
            others = by_subject[i]
            if others[0][1] != key:
                continue
            if ((len(choices)>1 and choices[1][0]-cost < .08) or
                    (len(others)>1 and others[1][0]-cost < .08)):
                self.ambiguous_matches += 1
                continue
            matches[i] = key
        output = []
        for i, subject in enumerate(subjects):
            key = matches.get(i)
            if key is None:
                key = f'subject-{self.next_id:04d}'
                self.next_id += 1
            box = np.asarray(subject['bbox'], dtype=float)
            old = self.tracks.get(key)
            velocity = ((box-old['bbox'])/max(1, frame_index-old['frame'])
                        if old else np.zeros(4))
            self.tracks[key] = dict(bbox=box, frame=frame_index, velocity=velocity,
                                    subject_type=subject['subject_type'])
            output.append(dict(subject, track_id=key))
        return output


@dataclass
class _FootState:
    last: dict | None = None
    window: list = field(default_factory=list)
    candidate: dict | None = None
    anchor: dict | None = None
    moving: bool = True
    swing_count: int = 0
    seen_swing: bool = False
    initial: bool = True
    blocked: bool = False
    last_seen: int = -1
    last_grounded: int = -1


class SettledPlacementDetector:
    def __init__(self, *, min_contact_frames=3, min_swing_frames=2,
                 max_gap_frames=2, confidence_threshold=.35,
                 contact_speed_threshold=.025, release_speed_threshold=.06,
                 max_events=10000):
        self.minimum = min_contact_frames
        self.swing_minimum = min_swing_frames
        self.max_gap = max_gap_frames
        self.confidence = confidence_threshold
        self.stable_limit = contact_speed_threshold
        self.release_limit = release_speed_threshold
        self.max_events = max_events
        self.states = {}
        self.support = {}
        self.foot_support = {}
        self.events = []
        self.limit_reached = False
        self.last_index = -1

    @staticmethod
    def _distance(a, b):
        pa, pb = np.asarray(a['_points'], dtype=float), np.asarray(b['_points'], dtype=float)
        ids_a = a.get('_stability_ids')
        ids_b = b.get('_stability_ids')
        ids_a = tuple(range(len(pa))) if ids_a is None else tuple(ids_a)
        ids_b = tuple(range(len(pb))) if ids_b is None else tuple(ids_b)
        if len(ids_a) != len(pa) or len(ids_b) != len(pb):
            return math.inf
        lookup_b = {identifier: index for index, identifier in enumerate(ids_b)}
        shared = [(index, lookup_b[identifier]) for index, identifier in enumerate(ids_a)
                  if identifier in lookup_b]
        if not shared:
            return math.inf
        # Compare the same named landmarks when a toe/heel is clipped or occluded.
        # The maximum, not the centroid: toe/heel rolling must remain visible.
        distances = [np.linalg.norm(pa[index_a]-pb[index_b]) for index_a, index_b in shared]
        return float(max(distances)) / max(1., a['_scale'], b['_scale'])

    def _stable(self, sample, reference, *, velocity=False):
        limit = self.stable_limit
        if velocity and sample['timestamp_seconds'] is not None and reference['timestamp_seconds'] is not None:
            dt = sample['timestamp_seconds']-reference['timestamp_seconds']
            limit *= max(.25, min(4., dt*30.))
        if self._distance(sample, reference) > limit:
            return False
        a, b = sample.get('_appearance'), reference.get('_appearance')
        if a is not None and b is not None and np.mean(np.abs(a-b)) > .10:
            return False
        return True

    def _emit(self, state, reason):
        candidate = state.candidate
        if candidate is None:
            return
        if len(self.events) >= self.max_events:
            self.limit_reached = True
        else:
            row = {key: value for key, value in candidate.items() if not key.startswith('_')}
            row['_foot'] = candidate['_foot']
            row['_subject_bbox'] = candidate['_subject_bbox']
            row.update(event='settled_placement', initial_contact=state.initial,
                       stance_end_frame_index=state.last_grounded,
                       end_reason=reason,
                       truncated=reason != 'lift_off', stance_complete=reason == 'lift_off',
                       confidence=float(candidate['_quality']))
            self.events.append(row)
        state.candidate = state.anchor = None
        state.window.clear()
        state.moving = True

    def reset(self, reason='discontinuity'):
        for state in self.states.values():
            self._emit(state, reason)
        self.states.clear()
        self.support.clear()
        self.foot_support.clear()

    def update(self, frame_index, timestamp_seconds, subjects, *, world_from_frame=None,
               ground_roi=None):
        if frame_index <= self.last_index:
            raise ValueError('Frame indices must strictly increase')
        self.last_index = frame_index
        matrix = np.eye(3) if world_from_frame is None else world_from_frame
        visible = set()
        for subject in subjects:
            track_id = subject['track_id']
            box = subject['bbox']
            scale = max(1., float(np.linalg.norm(matrix[:2, :2] @ [0., box[3]-box[1]])))
            samples = []
            for foot in subject['feet']:
                if foot['confidence'] < self.confidence:
                    continue
                points = transform_points(foot.get('_stability_points', foot['points']), matrix)
                if len(points) == 0:
                    continue
                samples.append((foot, points))
            if not samples:
                continue
            support = self.support.setdefault(track_id, deque(maxlen=30))
            support.append((frame_index, max(float(p[:, 1].max()) for _, p in samples)))
            while support and support[0][0] < frame_index-30:
                support.popleft()
            # Different paws can rest at very different screen heights on one
            # perspective floor. Shared support is only a broad raised-limb
            # sanity check; each foot keeps its own short lower envelope.
            shared_floor_y = float(np.quantile([y for _, y in support], .8))
            for foot, points in samples:
                key = track_id, foot['foot_id']
                visible.add(key)
                state = self.states.setdefault(key, _FootState())
                foot_y = float(points[:, 1].max())
                local_support = self.foot_support.setdefault(key, deque(maxlen=30))
                while local_support and local_support[0][0] < frame_index-30:
                    local_support.popleft()
                local_support.append((frame_index, foot_y))
                floor_y = float(np.quantile([y for _, y in local_support], .8))
                sample = dict(frame_index=frame_index, frame_number=frame_index+1,
                              timestamp_seconds=timestamp_seconds, track_id=track_id,
                              subject_type=subject['subject_type'], foot_id=foot['foot_id'],
                              landmark_visibility=foot.get('landmark_visibility', 'full'),
                              visible_point_count=foot.get('visible_point_count', len(foot['points'])),
                              expected_point_count=foot.get('expected_point_count', len(foot['points'])),
                              _foot=foot, _subject_bbox=box, _points=points,
                              _stability_ids=foot.get('_stability_ids'), _scale=scale,
                              _appearance=foot.get('_appearance'), _quality=foot['confidence'])
                grounded = foot.get('grounded')
                evidence = 'provided_contact' if grounded is not None else 'pose_lower_envelope'
                if grounded is None:
                    grounded = foot_y >= floor_y-.06*scale
                    if ground_roi is None:
                        grounded = grounded and foot_y >= shared_floor_y-.35*scale
                    if state.anchor is not None:
                        # Heel/toe push-off can rise while another foot remains planted.
                        rise = float(state.anchor['_points'][:, 1].max()-points[:, 1].max())/scale
                        if rise > self.release_limit:
                            grounded = False
                if ground_roi is not None:
                    import cv2
                    centre = np.mean(
                        np.asarray(foot.get('_visible_points', foot['points'])), axis=0
                    )
                    grounded = grounded and cv2.pointPolygonTest(
                        np.asarray(ground_roi, dtype=np.float32), tuple(map(float, centre)), False) >= 0
                    evidence += '+ground_roi'
                sample['ground_evidence'] = evidence
                sample['ground_contact_is_inferred'] = foot.get('grounded') is None
                if state.last_seen >= 0 and frame_index-state.last_seen > self.max_gap+1:
                    self._emit(state, 'tracking_lost')
                    state.blocked = True
                    state.last = None
                if state.last_seen != frame_index-1:
                    state.window.clear()
                    state.last = None
                state.last_seen = frame_index
                if not grounded:
                    state.swing_count += 1
                    state.window.clear()
                    state.moving = True
                    if state.swing_count >= self.swing_minimum:
                        self._emit(state, 'lift_off')
                        state.seen_swing = True
                        state.initial = False
                        state.blocked = False
                    state.last = sample
                    continue
                state.last_grounded = frame_index
                state.swing_count = 0
                if state.blocked:
                    state.last = sample
                    continue
                # Hold one placement through a stance. Only a new stable plateau
                # after real movement may replace the selected position.
                if state.anchor is not None and not state.moving:
                    if not self._stable(sample, state.anchor):
                        state.moving = True
                        state.window = [sample]
                    state.last = sample
                    continue
                if (state.last is not None and self._stable(sample, state.last, velocity=True)
                        and (not state.window or self._stable(sample, state.window[0]))):
                    state.window.append(sample)
                else:
                    state.window = [sample]
                if len(state.window) >= self.minimum:
                    state.candidate = dict(state.window[0])
                    state.candidate.update(confirmed_frame_index=frame_index,
                                           confirmation_frames=len(state.window))
                    state.candidate['_quality'] = min(s['_quality'] for s in state.window)
                    state.anchor = state.window[0]
                    state.moving = False
                    state.window.clear()
                state.last = sample
        for key, state in list(self.states.items()):
            if key not in visible and frame_index-state.last_seen > self.max_gap:
                self._emit(state, 'tracking_lost')
                state.window.clear()
                state.last = None
                state.blocked = True
            if frame_index-state.last_seen > 600:
                del self.states[key]
                self.foot_support.pop(key, None)
        active_tracks = {key[0] for key in self.states}
        for track_id in list(self.support):
            if track_id not in active_tracks:
                del self.support[track_id]

    def finish(self, reason='end_of_video'):
        for state in self.states.values():
            self._emit(state, reason)
        return sorted(self.events, key=lambda row: (row['frame_index'], row['track_id'], row['foot_id']))
