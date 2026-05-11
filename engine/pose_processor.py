from __future__ import annotations

import math
import os
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque

import cv2
import numpy as np

from config.settings import PHYSICS, POSE

_mpl_cache = os.path.join(tempfile.gettempdir(), "robot_teleop_mpl_cache")
os.makedirs(_mpl_cache, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _mpl_cache)

import mediapipe as mp


class RobotStatus(str, Enum):
    IDLE = "IDLE"
    OPERATING = "OPERATING"
    MOVING = "MOVING"
    CRITICAL_STOP = "CRITICAL_STOP"


@dataclass
class CalibrationProfile:
    ready: bool = False
    height_units: float = 1.0
    arm_span_units: float = 1.0
    shoulder_width_units: float = 0.28
    samples: list[tuple[float, float, float]] = field(default_factory=list)

    @property
    def progress(self) -> float:
        return min(1.0, len(self.samples) / POSE.calibration_frames)


@dataclass
class RobotFrame:
    status: RobotStatus
    joints: dict[str, np.ndarray]
    angles: dict[str, float]
    velocity: float
    direction: str
    gait: str
    cadence_hz: float
    safety_charge: float
    distance_to_target: float
    calibration: CalibrationProfile
    emergency_stop: bool
    camera_name: str
    message: str = ""


class LowPassFilter:
    def __init__(self, alpha: float):
        self.alpha = alpha
        self.value: float | None = None

    def filter(self, value: float, alpha: float | None = None) -> float:
        a = self.alpha if alpha is None else alpha
        if self.value is None:
            self.value = value
        else:
            self.value = a * value + (1.0 - a) * self.value
        return self.value


class OneEuroFilter:
    """Filtro adaptativo para remover jitter mantendo resposta rápida em gestos rápidos."""

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_filter = LowPassFilter(1.0)
        self.dx_filter = LowPassFilter(1.0)
        self.last_time: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, value: float, now: float) -> float:
        if self.last_time is None:
            self.last_time = now
            return self.x_filter.filter(value, 1.0)

        dt = now - self.last_time
        self.last_time = now
        previous = self.x_filter.value if self.x_filter.value is not None else value
        derivative = (value - previous) / max(dt, 1e-4)
        edx = self.dx_filter.filter(derivative, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self.x_filter.filter(value, self._alpha(cutoff, dt))


class LandmarkFilterBank:
    def __init__(self):
        self.filters: dict[tuple[int, int], OneEuroFilter] = {}

    def filter(self, index: int, values: np.ndarray, now: float) -> np.ndarray:
        out = []
        for axis, value in enumerate(values):
            key = (index, axis)
            if key not in self.filters:
                self.filters[key] = OneEuroFilter(
                    POSE.one_euro_min_cutoff,
                    POSE.one_euro_beta,
                    POSE.one_euro_d_cutoff,
                )
            out.append(self.filters[key].filter(float(value), now))
        return np.array(out, dtype=float)


class PoseProcessor:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            model_complexity=1,
            smooth_landmarks=False,
            min_detection_confidence=POSE.min_detection_confidence,
            min_tracking_confidence=POSE.min_tracking_confidence,
        )
        self.filter_bank = LandmarkFilterBank()
        self.calibration = CalibrationProfile()
        self.status = RobotStatus.IDLE
        self.robot_joints: dict[str, np.ndarray] = {}
        self.velocity = 0.0
        self.direction = "STATIONARY"
        self.gait = "IDLE"
        self.cadence_hz = 0.0
        self.grid_distance = 0.0
        self.drop_offset = 0.0
        self.knee_events: Deque[float] = deque(maxlen=12)
        self.x_stop_frames = 0
        self.left_knee_was_up = False
        self.right_knee_was_up = False
        self.last_update = time.perf_counter()

    def reset(self) -> None:
        self.status = RobotStatus.IDLE
        self.drop_offset = 0.0
        self.velocity = 0.0
        self.direction = "STATIONARY"
        self.gait = "IDLE"
        self.cadence_hz = 0.0
        self.grid_distance = 0.0
        self.x_stop_frames = 0

    def process(self, frame: np.ndarray, camera_name: str) -> tuple[RobotFrame | None, object | None]:
        now = time.perf_counter()
        dt = max(now - self.last_update, 1.0 / 60.0)
        self.last_update = now

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)
        if not results.pose_landmarks:
            self._apply_fail_safe(dt, pose_lost=True)
            return self._frame({}, {}, camera_name, "POSE LOST"), None

        raw = results.pose_landmarks.landmark
        landmarks = self._filtered_landmarks(raw, now)
        self._update_calibration(landmarks)

        emergency = self._detect_x_stop(landmarks)
        if emergency:
            self.status = RobotStatus.CRITICAL_STOP

        target_joints = self._map_to_robot_space(landmarks)
        target_joints = self._apply_ik_constraints(target_joints)
        angles = self._joint_angles(target_joints)
        self._update_direction(landmarks)
        self._update_locomotion(landmarks, now, dt)
        self._apply_momentum(target_joints, dt)
        self._apply_fail_safe(dt, pose_lost=False)

        if self.status != RobotStatus.CRITICAL_STOP:
            self.status = RobotStatus.MOVING if self.velocity > 0.05 else RobotStatus.OPERATING

        return self._frame(self.robot_joints, angles, camera_name), results.pose_landmarks

    def _filtered_landmarks(self, raw_landmarks, now: float) -> dict[int, np.ndarray]:
        landmarks = {}
        for i, lm in enumerate(raw_landmarks):
            if lm.visibility < POSE.visibility_threshold:
                continue
            # O MediaPipe dá x/y normalizados e z relativo à anca. Guardamos z porque ele
            # representa profundidade: valores mais negativos significam pontos mais perto da câmara.
            landmarks[i] = self.filter_bank.filter(i, np.array([lm.x, lm.y, lm.z]), now)
        return landmarks

    def _update_calibration(self, lm: dict[int, np.ndarray]) -> None:
        required = [0, 15, 16, 27, 28, 11, 12]
        if self.calibration.ready or not all(i in lm for i in required):
            return

        ankle_y = max(lm[27][1], lm[28][1])
        height = max(0.2, ankle_y - lm[0][1])
        arm_span = max(0.2, abs(lm[15][0] - lm[16][0]))
        shoulder_width = max(0.05, abs(lm[11][0] - lm[12][0]))
        self.calibration.samples.append((height, arm_span, shoulder_width))

        if len(self.calibration.samples) >= POSE.calibration_frames:
            samples = np.array(self.calibration.samples)
            self.calibration.height_units = float(np.median(samples[:, 0]))
            self.calibration.arm_span_units = float(np.median(samples[:, 1]))
            self.calibration.shoulder_width_units = float(np.median(samples[:, 2]))
            self.calibration.ready = True

    def _scale_point(self, point: np.ndarray) -> np.ndarray:
        scale = 1.0 / max(self.calibration.height_units, 0.2)
        x = (point[0] - 0.5) * scale
        y = (point[1] - 0.5) * scale
        z = point[2] * scale
        return np.array([x, y, z], dtype=float)

    def _map_to_robot_space(self, lm: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
        names = {
            "head": 0,
            "left_shoulder": 11,
            "right_shoulder": 12,
            "left_elbow": 13,
            "right_elbow": 14,
            "left_wrist": 15,
            "right_wrist": 16,
            "left_hip": 23,
            "right_hip": 24,
            "left_knee": 25,
            "right_knee": 26,
            "left_ankle": 27,
            "right_ankle": 28,
        }
        joints = {name: self._scale_point(lm[idx]) for name, idx in names.items() if idx in lm}
        if "left_hip" in joints and "right_hip" in joints:
            joints["pelvis"] = (joints["left_hip"] + joints["right_hip"]) * 0.5
        if "left_shoulder" in joints and "right_shoulder" in joints:
            joints["chest"] = (joints["left_shoulder"] + joints["right_shoulder"]) * 0.5
        return joints

    def _apply_ik_constraints(self, joints: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        constrained = {k: v.copy() for k, v in joints.items()}
        for side in ("left", "right"):
            shoulder = constrained.get(f"{side}_shoulder")
            elbow = constrained.get(f"{side}_elbow")
            wrist = constrained.get(f"{side}_wrist")
            if shoulder is None or elbow is None or wrist is None:
                continue
            constrained[f"{side}_wrist"] = self._solve_two_bone_ik(
                shoulder, elbow, wrist, PHYSICS.min_elbow_degrees, PHYSICS.max_elbow_degrees
            )
        return constrained

    def _solve_two_bone_ik(
        self,
        root: np.ndarray,
        mid: np.ndarray,
        target: np.ndarray,
        min_angle: float,
        max_angle: float,
    ) -> np.ndarray:
        upper_len = np.linalg.norm(mid - root)
        lower_len = np.linalg.norm(target - mid)
        if upper_len < 1e-4 or lower_len < 1e-4:
            return target

        root_to_target = target - root
        distance = np.linalg.norm(root_to_target)
        max_reach = upper_len + lower_len * math.cos(math.radians(180.0 - max_angle))
        min_reach = abs(upper_len - lower_len) + lower_len * math.sin(math.radians(min_angle))
        safe_distance = float(np.clip(distance, min_reach, max_reach))

        # IK geométrico: mantemos a direção original, mas limitamos o comprimento final
        # pela lei dos cossenos para impedir cotovelos hiperestendidos ou dobrados ao contrário.
        direction = root_to_target / max(distance, 1e-4)
        return root + direction * safe_distance

    def _apply_momentum(self, target_joints: dict[str, np.ndarray], dt: float) -> None:
        alpha = min(1.0, PHYSICS.robot_mass_lag * dt * 60.0)
        for name, target in target_joints.items():
            current = self.robot_joints.get(name, target)
            self.robot_joints[name] = current + (target - current) * alpha

    def _apply_fail_safe(self, dt: float, pose_lost: bool) -> None:
        if self.status == RobotStatus.CRITICAL_STOP or pose_lost:
            if pose_lost:
                self.status = RobotStatus.CRITICAL_STOP
            self.velocity *= 0.85
            self.drop_offset += PHYSICS.gravity_acceleration * dt * dt * 24.0
            for key in list(self.robot_joints):
                self.robot_joints[key] = self.robot_joints[key] + np.array([0.0, self.drop_offset * 0.006, 0.0])
        else:
            self.drop_offset = 0.0

    def _update_locomotion(self, lm: dict[int, np.ndarray], now: float, dt: float) -> None:
        if not all(i in lm for i in [23, 24, 25, 26]):
            self.velocity *= 0.92
            self.gait = "IDLE"
            self.cadence_hz = 0.0
            return

        left_up = lm[25][1] < lm[23][1] + PHYSICS.knee_lift_threshold
        right_up = lm[26][1] < lm[24][1] + PHYSICS.knee_lift_threshold
        if left_up and not self.left_knee_was_up:
            self.knee_events.append(now)
        if right_up and not self.right_knee_was_up:
            self.knee_events.append(now)
        self.left_knee_was_up = left_up
        self.right_knee_was_up = right_up

        recent = [t for t in self.knee_events if now - t < 1.8]
        self.cadence_hz = len(recent) / 1.8
        is_running = self.cadence_hz >= PHYSICS.running_cadence_hz
        gain = PHYSICS.running_gain if is_running else PHYSICS.walking_gain
        max_speed = 3.2 if is_running else 1.8
        target_velocity = min(max_speed, self.cadence_hz * gain / 4.0)
        accel = 9.0 if is_running else 6.0
        self.velocity += (target_velocity - self.velocity) * min(1.0, dt * accel)
        self.gait = "RUN" if is_running and self.velocity > 0.4 else "WALK" if self.velocity > 0.08 else "IDLE"
        self.grid_distance += self.velocity * dt

    def _update_direction(self, lm: dict[int, np.ndarray]) -> None:
        if not all(i in lm for i in [11, 12, 23, 24]):
            self.direction = "UNKNOWN"
            return

        shoulder_center = (lm[11] + lm[12]) * 0.5
        hip_center = (lm[23] + lm[24]) * 0.5
        lateral_lean = shoulder_center[0] - hip_center[0]
        depth_lean = shoulder_center[2] - hip_center[2]

        if abs(lateral_lean) > 0.045:
            self.direction = "LEFT" if lateral_lean < 0 else "RIGHT"
        elif depth_lean < -0.035:
            self.direction = "FORWARD"
        elif depth_lean > 0.045:
            self.direction = "BACKWARD"
        elif self.velocity > 0.08:
            self.direction = "FORWARD"
        else:
            self.direction = "STATIONARY"

    def _detect_x_stop(self, lm: dict[int, np.ndarray]) -> bool:
        required = [11, 12, 13, 14, 15, 16, 23, 24]
        if not all(i in lm for i in required):
            self.x_stop_frames = 0
            return False
        chest_y = (lm[11][1] + lm[12][1]) * 0.5
        hip_y = (lm[23][1] + lm[24][1]) * 0.5
        chest_x = (lm[11][0] + lm[12][0]) * 0.5
        shoulder_width = max(0.08, abs(lm[11][0] - lm[12][0]))
        wrist_gap = abs(lm[15][0] - lm[16][0])

        # O X-stop exige cruzamento claro e sustentado no centro do peito.
        # Isto evita falsos positivos quando o utilizador esta sentado, toca na mesa
        # ou quando uma mao cruza ligeiramente a outra no canto da imagem.
        crossed_with_margin = lm[15][0] > chest_x + shoulder_width * 0.10 and lm[16][0] < chest_x - shoulder_width * 0.10
        wrists_at_chest = chest_y + shoulder_width * 0.10 < lm[15][1] < hip_y and chest_y + shoulder_width * 0.10 < lm[16][1] < hip_y
        elbows_outside = lm[13][0] < lm[15][0] and lm[14][0] > lm[16][0]
        wrists_close = wrist_gap < shoulder_width * 1.35
        wrists_close_depth = abs(lm[15][2] - lm[16][2]) < 0.22
        x_pose = crossed_with_margin and wrists_at_chest and elbows_outside and wrists_close and wrists_close_depth

        self.x_stop_frames = self.x_stop_frames + 1 if x_pose else 0
        return self.x_stop_frames >= 10

    def _joint_angles(self, joints: dict[str, np.ndarray]) -> dict[str, float]:
        angles = {}
        triples = {
            "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
            "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
            "left_shoulder": ("chest", "left_shoulder", "left_elbow"),
            "right_shoulder": ("chest", "right_shoulder", "right_elbow"),
            "left_knee": ("left_hip", "left_knee", "left_ankle"),
            "right_knee": ("right_hip", "right_knee", "right_ankle"),
        }
        for name, keys in triples.items():
            if all(k in joints for k in keys):
                angles[name] = self._angle(joints[keys[0]], joints[keys[1]], joints[keys[2]])
        return angles

    @staticmethod
    def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        ba = a - b
        bc = c - b
        denom = max(np.linalg.norm(ba) * np.linalg.norm(bc), 1e-6)
        cosine = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
        return math.degrees(math.acos(cosine))

    def _frame(
        self,
        joints: dict[str, np.ndarray],
        angles: dict[str, float],
        camera_name: str,
        message: str = "",
    ) -> RobotFrame:
        distance = max(0.0, PHYSICS.target_distance_m - self.grid_distance)
        return RobotFrame(
            status=self.status,
            joints=joints,
            angles=angles,
            velocity=self.velocity,
            direction=self.direction,
            gait=self.gait,
            cadence_hz=self.cadence_hz,
            safety_charge=min(1.0, self.x_stop_frames / 10.0),
            distance_to_target=distance,
            calibration=self.calibration,
            emergency_stop=self.status == RobotStatus.CRITICAL_STOP,
            camera_name=camera_name,
            message=message,
        )
