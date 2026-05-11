from dataclasses import dataclass


@dataclass(frozen=True)
class CameraSettings:
    mac_index: int = 0
    iphone_index: int = 1
    width: int = 1280
    height: int = 720


@dataclass(frozen=True)
class PoseSettings:
    min_detection_confidence: float = 0.65
    min_tracking_confidence: float = 0.65
    visibility_threshold: float = 0.45
    calibration_frames: int = 90
    one_euro_min_cutoff: float = 1.8
    one_euro_beta: float = 0.085
    one_euro_d_cutoff: float = 1.0


@dataclass(frozen=True)
class PhysicsSettings:
    max_elbow_degrees: float = 165.0
    min_elbow_degrees: float = 8.0
    max_knee_degrees: float = 170.0
    robot_mass_lag: float = 0.26
    gravity_acceleration: float = 1.35
    walking_gain: float = 2.8
    running_gain: float = 4.2
    knee_lift_threshold: float = 0.10
    running_cadence_hz: float = 2.7
    target_distance_m: float = 4.0


@dataclass(frozen=True)
class RenderSettings:
    width: int = 1280
    height: int = 820
    hud_width: int = 340
    fps: int = 30
    focal_length: float = 620.0
    camera_z_offset: float = 3.2
    avatar_scale: float = 1.55
    limb_thickness: int = 18
    joint_radius: int = 10


CAMERA = CameraSettings()
POSE = PoseSettings()
PHYSICS = PhysicsSettings()
RENDER = RenderSettings()
