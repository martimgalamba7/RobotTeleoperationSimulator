from __future__ import annotations

import cv2
import numpy as np
import pygame

from config.settings import RENDER
from engine.pose_processor import RobotFrame, RobotStatus


class Renderer:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Digital Twin Teleoperation Simulator")
        self.screen = pygame.display.set_mode((RENDER.width, RENDER.height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Menlo", 16)
        self.font_big = pygame.font.SysFont("Menlo", 28, bold=True)
        self.font_alarm = pygame.font.SysFont("Menlo", 54, bold=True)
        self.font_small = pygame.font.SysFont("Menlo", 13)
        self.grid_scroll = 0.0
        self.camera_buttons = {
            "mac": pygame.Rect(RENDER.width - RENDER.hud_width + 24, 704, 132, 36),
            "iphone": pygame.Rect(RENDER.width - RENDER.hud_width + 172, 704, 132, 36),
        }

    def tick(self) -> None:
        self.clock.tick(RENDER.fps)

    def project(self, point: np.ndarray) -> tuple[int, int, float]:
        # Projeção perspetiva 3D -> 2D:
        # x_ecra = centro + (x_mundo * distância_focal) / profundidade.
        # Ao dividir por z, pontos mais perto da câmara aparecem maiores,
        # criando uma grelha 2.5D sem precisar de OpenGL.
        x, y, z = point
        x *= RENDER.avatar_scale
        y *= RENDER.avatar_scale
        draw_w = RENDER.width - RENDER.hud_width
        cx = draw_w * 0.5
        cy = RENDER.height * 0.45
        depth = max(0.4, z + RENDER.camera_z_offset)
        factor = RENDER.focal_length / depth
        px = int(cx + x * factor)
        py = int(cy + y * factor)
        return px, py, factor

    def draw(self, robot: RobotFrame | None, camera_frame: np.ndarray | None) -> None:
        self._background(robot.velocity if robot else 0.0)
        if robot:
            self._danger_zone()
            self._robot(robot)
            self._hud(robot)
        else:
            self._empty_hud()
        if camera_frame is not None:
            self._camera_preview(camera_frame)
        pygame.display.flip()

    def _background(self, velocity: float) -> None:
        self.screen.fill((5, 8, 12))
        draw_w = RENDER.width - RENDER.hud_width
        self.grid_scroll = (self.grid_scroll + velocity * 0.08) % 1.0

        for y in range(0, RENDER.height, 18):
            shade = 10 + int(10 * y / RENDER.height)
            pygame.draw.line(self.screen, (shade, shade + 4, shade + 7), (0, y), (draw_w, y), 1)

        for i in range(-10, 11):
            x = i * 0.18
            start = np.array([x, 0.72, -1.2])
            end = np.array([x, 0.72, 5.6])
            pygame.draw.line(self.screen, (34, 68, 76), self.project(start)[:2], self.project(end)[:2], 1)

        for row in range(22):
            z = -1.1 + row * 0.32 - self.grid_scroll
            left = self.project(np.array([-1.9, 0.72, z]))[:2]
            right = self.project(np.array([1.9, 0.72, z]))[:2]
            shade = 42 + min(80, row * 3)
            pygame.draw.line(self.screen, (20, shade, shade + 18), left, right, 1)

        self._target_beacon()

        pygame.draw.rect(self.screen, (12, 17, 22), (draw_w, 0, RENDER.hud_width, RENDER.height))
        pygame.draw.line(self.screen, (65, 92, 100), (draw_w, 0), (draw_w, RENDER.height), 2)

    def _danger_zone(self) -> None:
        points = [
            self.project(np.array([0.55, 0.25, -0.2]))[:2],
            self.project(np.array([1.05, 0.25, -0.2]))[:2],
            self.project(np.array([1.05, 0.65, 0.7]))[:2],
            self.project(np.array([0.55, 0.65, 0.7]))[:2],
        ]
        pygame.draw.polygon(self.screen, (80, 38, 20), points, 1)

    def _target_beacon(self) -> None:
        p = self.project(np.array([0.0, 0.68, 3.4]))[:2]
        pygame.draw.circle(self.screen, (46, 96, 102), p, 34, 1)
        pygame.draw.circle(self.screen, (94, 205, 198), p, 5)
        self._label("TARGET", p[0] - 26, p[1] - 48, self.font_small, (120, 218, 208))

    def _robot(self, robot: RobotFrame) -> None:
        self._torso(robot)
        links = [
            ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"),
            ("pelvis", "left_hip"),
            ("pelvis", "right_hip"),
            ("left_hip", "left_knee"),
            ("left_knee", "left_ankle"),
            ("right_hip", "right_knee"),
            ("right_knee", "right_ankle"),
        ]
        color = (92, 96, 100) if robot.status == RobotStatus.CRITICAL_STOP else (180, 206, 214)
        for a, b in links:
            if a in robot.joints and b in robot.joints:
                self._draw_actuator(robot.joints[a], robot.joints[b], color)

        for name, point in robot.joints.items():
            px, py, factor = self.project(point)
            radius = max(6, int(RENDER.joint_radius * factor / 190))
            joint_color = (255, 70, 54) if "wrist" in name and robot.emergency_stop else (235, 185, 87)
            pygame.draw.circle(self.screen, joint_color, (px, py), radius)
            pygame.draw.circle(self.screen, (35, 30, 24), (px, py), radius, 2)

        if "head" in robot.joints:
            self._helmet(robot.joints["head"], robot.status)

        if robot.status == RobotStatus.CRITICAL_STOP:
            overlay = pygame.Surface((RENDER.width - RENDER.hud_width, RENDER.height), pygame.SRCALPHA)
            overlay.fill((185, 0, 0, 78))
            self.screen.blit(overlay, (0, 0))
            panel = pygame.Rect(76, 58, RENDER.width - RENDER.hud_width - 152, 118)
            pygame.draw.rect(self.screen, (70, 0, 0), panel, border_radius=14)
            pygame.draw.rect(self.screen, (255, 225, 210), panel, 3, border_radius=14)
            text = self.font_alarm.render("EMERGENCY STOP", True, (255, 238, 225))
            sub = self.font.render("TORQUE RELEASED - PRESS R TO RESET", True, (255, 205, 190))
            self.screen.blit(text, (panel.x + 34, panel.y + 22))
            self.screen.blit(sub, (panel.x + 38, panel.y + 84))

    def _draw_actuator(self, start: np.ndarray, end: np.ndarray, color: tuple[int, int, int]) -> None:
        p1 = self.project(start)
        p2 = self.project(end)
        thickness = max(10, int(RENDER.limb_thickness * (p1[2] + p2[2]) / 420))
        pygame.draw.line(self.screen, (18, 22, 24), p1[:2], p2[:2], thickness + 8)
        pygame.draw.line(self.screen, color, p1[:2], p2[:2], thickness)
        highlight = tuple(min(255, c + 38) for c in color)
        pygame.draw.line(self.screen, highlight, p1[:2], p2[:2], max(3, thickness // 4))

    def _torso(self, robot: RobotFrame) -> None:
        required = ["left_shoulder", "right_shoulder", "left_hip", "right_hip", "chest", "pelvis"]
        if not all(name in robot.joints for name in required):
            return

        shell = [
            self.project(robot.joints["left_shoulder"])[:2],
            self.project(robot.joints["right_shoulder"])[:2],
            self.project(robot.joints["right_hip"])[:2],
            self.project(robot.joints["left_hip"])[:2],
        ]
        fill = (64, 72, 78) if robot.status == RobotStatus.CRITICAL_STOP else (78, 112, 122)
        pygame.draw.polygon(self.screen, (15, 20, 22), shell)
        pygame.draw.polygon(self.screen, fill, shell)
        pygame.draw.polygon(self.screen, (210, 230, 220), shell, 2)
        self._draw_actuator(robot.joints["chest"], robot.joints["pelvis"], (150, 168, 164))

    def _helmet(self, head: np.ndarray, status: RobotStatus) -> None:
        px, py, factor = self.project(head)
        radius = max(16, int(28 * factor / 190))
        color = (100, 100, 100) if status == RobotStatus.CRITICAL_STOP else (218, 166, 82)
        pygame.draw.circle(self.screen, (18, 22, 24), (px, py), radius + 5)
        pygame.draw.circle(self.screen, color, (px, py), radius)
        pygame.draw.rect(self.screen, (28, 36, 40), (px - radius, py, radius * 2, max(5, radius // 3)), border_radius=4)

    def _hud(self, robot: RobotFrame) -> None:
        x = RENDER.width - RENDER.hud_width + 24
        self._label("DIGITAL TWIN CONTROL", x, 28, self.font_big, (235, 241, 232))
        self._status_card(robot, x, 86)
        self._safety_card(robot, x, 206)
        self._calibration(robot, x, 296)
        self._angles(robot, x, 394)
        self._camera_controls(robot, x)

    def _status_card(self, robot: RobotFrame, x: int, y: int) -> None:
        colors = {
            RobotStatus.IDLE: (180, 180, 150),
            RobotStatus.OPERATING: (90, 220, 180),
            RobotStatus.MOVING: (80, 170, 255),
            RobotStatus.CRITICAL_STOP: (255, 64, 48),
        }
        pygame.draw.rect(self.screen, (18, 26, 30), (x, y, 292, 102), border_radius=10)
        self._label(f"STATUS: {robot.status.value}", x + 14, y + 12, self.font, colors[robot.status])
        self._label(f"Velocity: {robot.velocity:0.2f} m/s", x + 14, y + 36, self.font, (190, 221, 224))
        self._label(f"Direction: {robot.direction}", x + 14, y + 58, self.font, (190, 221, 224))
        self._label(f"Target distance: {robot.distance_to_target:0.2f} m", x + 14, y + 80, self.font, (190, 221, 224))

        speed_ratio = min(1.0, robot.velocity / 3.2)
        bar = pygame.Rect(x + 164, y + 40, 102, 8)
        pygame.draw.rect(self.screen, (35, 48, 52), bar, border_radius=4)
        pygame.draw.rect(self.screen, (70, 210, 180) if robot.gait != "RUN" else (255, 160, 58), (bar.x, bar.y, int(bar.width * speed_ratio), bar.height), border_radius=4)

    def _safety_card(self, robot: RobotFrame, x: int, y: int) -> None:
        pygame.draw.rect(self.screen, (18, 26, 30), (x, y, 292, 68), border_radius=10)
        gait_color = (255, 160, 58) if robot.gait == "RUN" else (90, 220, 180)
        safety_color = (255, 64, 48) if robot.safety_charge > 0.55 else (126, 212, 185)
        self._label(f"Gait: {robot.gait}  Cadence: {robot.cadence_hz:0.1f} Hz", x + 14, y + 12, self.font_small, gait_color)
        self._label("X-stop arming", x + 14, y + 38, self.font_small, safety_color)
        charge = pygame.Rect(x + 132, y + 42, 136, 8)
        pygame.draw.rect(self.screen, (35, 48, 52), charge, border_radius=4)
        pygame.draw.rect(self.screen, safety_color, (charge.x, charge.y, int(charge.width * robot.safety_charge), charge.height), border_radius=4)

    def _calibration(self, robot: RobotFrame, x: int, y: int) -> None:
        pygame.draw.rect(self.screen, (18, 26, 30), (x, y, 292, 72), border_radius=10)
        state = "READY" if robot.calibration.ready else f"{robot.calibration.progress * 100:0.0f}%"
        self._label(f"Auto-calibration: {state}", x + 14, y + 12, self.font, (228, 210, 136))
        self._label(f"Height units: {robot.calibration.height_units:0.3f}", x + 14, y + 36, self.font_small, (180, 198, 200))
        self._label(f"Arm span units: {robot.calibration.arm_span_units:0.3f}", x + 14, y + 54, self.font_small, (180, 198, 200))

    def _angles(self, robot: RobotFrame, x: int, y: int) -> None:
        pygame.draw.rect(self.screen, (18, 26, 30), (x, y, 292, 228), border_radius=10)
        self._label("Joint Angles", x + 14, y + 14, self.font, (235, 241, 232))
        for row, (name, angle) in enumerate(sorted(robot.angles.items())):
            if row >= 6:
                break
            label = name.replace("_", " ").title()
            self._label(f"{label:<18} {angle:6.1f} deg", x + 14, y + 44 + row * 28, self.font_small, (185, 214, 218))

    def _camera_controls(self, robot: RobotFrame, x: int) -> None:
        self._label(f"Camera: {robot.camera_name}", x, 668, self.font, (235, 241, 232))
        for name, rect in self.camera_buttons.items():
            active = name.upper() in robot.camera_name.upper()
            fill = (60, 105, 112) if active else (24, 34, 38)
            pygame.draw.rect(self.screen, fill, rect, border_radius=8)
            pygame.draw.rect(self.screen, (92, 125, 130), rect, 1, border_radius=8)
            self._label("Mac" if name == "mac" else "iPhone", rect.x + 28, rect.y + 10, self.font, (230, 238, 232))

    def _empty_hud(self) -> None:
        x = RENDER.width - RENDER.hud_width + 24
        self._label("Waiting for camera", x, 40, self.font_big, (235, 241, 232))

    def _camera_preview(self, frame: np.ndarray) -> None:
        preview = cv2.resize(cv2.flip(frame, 1), (292, 164))
        preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        surface = pygame.surfarray.make_surface(np.swapaxes(preview, 0, 1))
        x = RENDER.width - RENDER.hud_width + 24
        self.screen.blit(surface, (x, RENDER.height - 202))
        pygame.draw.rect(self.screen, (92, 125, 130), (x, RENDER.height - 202, 292, 164), 1)

    def _label(self, text: str, x: int, y: int, font: pygame.font.Font, color: tuple[int, int, int]) -> None:
        self.screen.blit(font.render(text, True, color), (x, y))

    def shutdown(self) -> None:
        pygame.quit()
