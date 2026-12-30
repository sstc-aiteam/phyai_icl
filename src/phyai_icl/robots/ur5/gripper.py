"""Robotiq 2-finger gripper, controlled over its TCP port on the UR controller.

Universal Robots runs the Robotiq driver as a small text protocol on a fixed
port of the robot controller itself (not the gripper hardware directly):
short ASCII commands get or set named registers (`POS`, `STA`, `ACT`, `GTO`,
`SPE`, `FOR`, ...). This client implements just the subset phyai_icl needs:
activate once, move to a normalized position with optional speed/force, and
read the position back. It talks to the controller over a plain socket, so
it needs no extra Python dependency beyond the standard library.
"""

from __future__ import annotations

import socket
import time

from ..base import RobotError

_ENCODING = "ascii"
_TIMEOUT_S = 2.0
_MAX_REGISTER = 255
_ACTIVATION_TIMEOUT_S = 5.0
_MOTION_TIMEOUT_S = 10.0  # well over a full stroke at the lowest speed
_OBJ_MOVING = 0  # OBJ 1/2: stopped on contact while opening/closing; 3: at the target
_POLL_S = 0.02


class RobotiqGripper:
    def __init__(self, ip: str, port: int = 63352) -> None:
        self._ip = ip
        self._port = port
        self._socket: socket.socket | None = None

    def connect(self) -> None:
        self._socket = socket.create_connection((self._ip, self._port), timeout=_TIMEOUT_S)

    def close(self) -> None:
        if self._socket is not None:
            self._socket.close()
            self._socket = None

    def activate(self, timeout_s: float = _ACTIVATION_TIMEOUT_S) -> None:
        self._set("ACT", 1)
        self._set("GTO", 1)
        started = time.monotonic()
        while self._get("STA") != 3:
            if time.monotonic() - started > timeout_s:
                raise RobotError("robotiq gripper did not finish activating in time")
            time.sleep(0.1)

    def move(self, position: float, *, speed: float | None = None, force: float | None = None) -> None:
        """Command the fingers and block until they stop, at the target or on an object.

        position/speed/force are normalized 0..1; 0 = closed, 1 = open.
        """
        if speed is not None:
            self._set("SPE", round(speed * _MAX_REGISTER))
        if force is not None:
            self._set("FOR", round(force * _MAX_REGISTER))
        register = _MAX_REGISTER - round(position * _MAX_REGISTER)
        self._set("POS", register)
        self._wait_for_stop(register)

    def _wait_for_stop(self, target: int) -> None:
        deadline = time.monotonic() + _MOTION_TIMEOUT_S
        # Until PRE echoes the new target, OBJ still describes the previous move.
        while self._get("PRE") != target or self._get("OBJ") == _OBJ_MOVING:
            if time.monotonic() > deadline:
                raise RobotError("robotiq gripper did not stop moving in time")
            time.sleep(_POLL_S)

    def position(self) -> float:
        register = self._get("POS")
        return 1.0 - register / _MAX_REGISTER

    def _set(self, register: str, value: int) -> None:
        self._send(f"SET {register} {value}")

    def _get(self, register: str) -> int:
        reply = self._send(f"GET {register}")
        # The driver echoes the register name: "GET STA" answers "STA 3".
        try:
            name, value = reply.split()
            if name != register:
                raise ValueError(name)
            return int(value)
        except ValueError:
            raise RobotError(f"unexpected robotiq reply to GET {register}: {reply!r}") from None

    def _send(self, command: str) -> str:
        if self._socket is None:
            raise RobotError("robotiq gripper socket is not connected")
        self._socket.sendall(f"{command}\n".encode(_ENCODING))
        return self._socket.recv(128).decode(_ENCODING).strip()
