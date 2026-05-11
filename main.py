from __future__ import annotations

import cv2
import pygame

from config.settings import CAMERA
from engine.pose_processor import PoseProcessor
from ui.renderer import Renderer


class CameraManager:
    def __init__(self):
        self.index = CAMERA.iphone_index
        self.capture = self._open(self.index)
        if not self.capture.isOpened():
            self.index = CAMERA.mac_index
            self.capture = self._open(self.index)

    @property
    def name(self) -> str:
        return "iPhone / Continuity" if self.index == CAMERA.iphone_index else "Mac Camera"

    def _open(self, index: int) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(index)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA.height)
        return cap

    def switch(self, index: int) -> None:
        if index == self.index:
            return
        self.capture.release()
        next_capture = self._open(index)
        if next_capture.isOpened():
            self.index = index
            self.capture = next_capture
        else:
            next_capture.release()
            self.capture = self._open(self.index)

    def read(self):
        return self.capture.read()

    def release(self) -> None:
        self.capture.release()


def main() -> None:
    camera = CameraManager()
    processor = PoseProcessor()
    renderer = Renderer()
    robot_frame = None

    running = True
    while running:
        ok, frame = camera.read()
        if ok:
            robot_frame, _ = processor.process(frame, camera.name)
        else:
            frame = None

        renderer.draw(robot_frame, frame)
        renderer.tick()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    processor.reset()
                elif event.key == pygame.K_0:
                    camera.switch(CAMERA.mac_index)
                elif event.key == pygame.K_1:
                    camera.switch(CAMERA.iphone_index)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if renderer.camera_buttons["mac"].collidepoint(event.pos):
                    camera.switch(CAMERA.mac_index)
                elif renderer.camera_buttons["iphone"].collidepoint(event.pos):
                    camera.switch(CAMERA.iphone_index)

    camera.release()
    renderer.shutdown()


if __name__ == "__main__":
    main()
