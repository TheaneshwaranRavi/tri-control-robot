"""Run with: python -m tricontrol"""
from __future__ import annotations

import argparse
import csv
import os
import select
import signal
import subprocess
import sys
import termios
import time
import tty
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import qrcode

from .arbiter import Arbiter
from .contracts import Source
from .dashboard import H, W, compose
from .phone.server import PhoneServer, lan_address
from .sim.robot import REACH_HIGH, REACH_LOW, RobotSim
from .study import Study
from .tracking import Tracking
from .vision.overlay import canvas

WINDOW = "Tri-Control Robot"
RUNS = Path("runs")
MOVEMENT = RUNS / "movement.json"
KEYS = {ord("1"): Source.HAND, ord("2"): Source.EYES, ord("3"): Source.PHONE}


class TerminalKeys:
    """Accepts the same keys in the terminal, in case the robot window is not focused."""

    def __init__(self) -> None:
        self._saved = None
        try:
            self._fd = sys.stdin.fileno()
            self._saved = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        except (OSError, ValueError, termios.error):
            self._saved = None

    def read(self) -> int | None:
        if self._saved is None or not select.select([sys.stdin], [], [], 0)[0]:
            return None
        data = os.read(self._fd, 1)
        return data[0] if data else None

    def close(self) -> None:
        if self._saved is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            self._saved = None


class Recorder:
    """Writes the dashboard to MP4 at real speed, repeating frames when drawing is slow."""

    FPS = 30

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self._start, self._count = path, time.monotonic(), 0
        self._ffmpeg = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
             "-r", str(self.FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def write(self, frame) -> None:
        due = int((time.monotonic() - self._start) * self.FPS) + 1
        data = frame.tobytes()
        while self._count < due:
            self._ffmpeg.stdin.write(data)
            self._count += 1

    def close(self) -> None:
        self._ffmpeg.stdin.close()
        if self._ffmpeg.wait(30):
            raise RuntimeError("ffmpeg could not finish the video")
        print(f"Video: {self.path}")


class CountLog:
    """Saves every change the counting sensor sees as one CSV line."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self._file = path, path.open("w", newline="")
        self._csv = csv.writer(self._file)
        self._csv.writerow(["time", "event", "on_table", "in_box", "total_in_boxes", "boxes_finished", "mode_when_counted"])

    def write(self, events: list, repeating: bool) -> None:
        for event, c in events:
            self._csv.writerow([datetime.now().isoformat(timespec="seconds"), event, c.table, c.box, c.total,
                                c.boxes, "automatic" if repeating else "manual"])
        if events:
            events.clear()
            self._file.flush()

    def close(self) -> None:
        self._file.close()
        print(f"Counts: {self.path}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="tricontrol", description="Control a simulated robot by hand, eyes or phone.")
    ap.add_argument("--source", choices=[s.value for s in Source], default="hand")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--no-camera", action="store_true", help="phone control only")
    ap.add_argument("--lan", action="store_true", help="let a phone on this Wi-Fi connect (unencrypted)")
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--show-camera", action="store_true", help="show the camera picture, not just the tracking lines")
    ap.add_argument("--record", action="store_true", help="save the dashboard as MP4")
    ap.add_argument("--record-camera", action="store_true", help="allow recording with --show-camera")
    ap.add_argument("--no-window", action="store_true", help="no window; stop with Ctrl+C")
    ap.add_argument("--study", metavar="CODE", help="run the hand and joystick comparison, e.g. P01")
    args = ap.parse_args(argv)
    study = None
    if args.study:
        if args.no_camera or args.no_window:
            ap.error("the study needs the camera and the window")
        if args.record or args.show_camera:
            ap.error("the study never shows or records people")
        try:
            study = Study(args.study)
        except ValueError as exc:
            ap.error(str(exc))
    if args.record and args.show_camera and not args.record_camera:
        ap.error("recording the camera picture also needs --record-camera")

    # Also set SIGINT: programs started in the background inherit it as ignored.
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, signal.default_int_handler)
    sim = phone = tracking = recorder = keys = log = None
    try:
        sim = RobotSim()
        sim.teacher.load(MOVEMENT, REACH_LOW, REACH_HIGH)
        log = None if study else CountLog(RUNS / f"counts-{datetime.now():%Y%m%d-%H%M%S}.csv")
        phone = PhoneServer("0.0.0.0" if args.lan else "127.0.0.1", args.port)
        phone.start()
        url = f"http://{lan_address() if args.lan else '127.0.0.1'}:{phone.port}"
        print(f"Phone page: {url}   code: {phone.code}", flush=True)
        if args.lan:
            qr = qrcode.QRCode(border=1)
            qr.add_data(url)
            qr.print_ascii(invert=True)
        if not args.no_camera:
            tracking = Tracking(args.camera, args.show_camera)
            tracking.start()
        arbiter = Arbiter(Source(args.source))
        if args.record:
            recorder = Recorder(Path("runs") / f"demo-{datetime.now():%Y%m%d-%H%M%S}.mp4")
        if not args.no_window:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
            keys = TerminalKeys()
        last = time.monotonic()
        shown = None
        repeat_next = False     # a new movement waits for the next start

        def toggle_repeat():
            if arbiter.automatic:
                arbiter.stop("repeat ended")
            elif sim.start_repeat():
                arbiter.start_automatic()
            else:
                sim.status = "First put one in the box yourself"

        while True:
            now = time.monotonic()
            dt, last = min(now - last, .1), now
            snap = None
            if tracking:
                tracking.set_active(arbiter.active)
                snap = tracking.snapshot()
                status = snap.message or ("Camera running" if snap.fps else None)
                if status and status != shown:
                    print(status, flush=True)
                    shown = status
                if snap.calibrating and not arbiter.stopped:
                    arbiter.stop("calibrating")
            calibrating = bool(snap and snap.calibrating)
            intents = {Source.PHONE: phone.poll()}
            if snap and not calibrating:
                intents |= {Source.HAND: snap.hand, Source.EYES: snap.eyes}
            if intents[Source.PHONE].repeat and not calibrating and not study:
                toggle_repeat()
            was_stopped = arbiter.stopped
            command = arbiter.update(intents, time.monotonic())
            if was_stopped and not arbiter.stopped and tracking and arbiter.active is Source.HAND:
                tracking.recentre_hand()
            if repeat_next and not arbiter.stopped and not arbiter.automatic:
                repeat_next = False
                toggle_repeat()
                command = arbiter.update(intents, time.monotonic())
            if study:
                command = replace(command, confirm=False)   # people do the whole job themselves
            state = sim.step(command, dt)
            # Training comes before the first hand attempt and is not timed.
            phase = study.phase if study else None
            asked = study.tick(time.monotonic(), sim, arbiter) if study and not calibrating else None
            if study and study.phase == "ready" != phase:
                tracking.rearm_hand()
            if sim.learned and not study:
                sim.learned, repeat_next = False, True
                sim.teacher.save(MOVEMENT)
                print("Movement learned", flush=True)
            if arbiter.automatic and not sim.repeating:
                arbiter.stop(sim.status)
            if log:
                log.write(sim.sensor.events, arbiter.automatic)
            counts = sim.sensor.counts
            phone.publish(arbiter.stopped, arbiter.reason, arbiter.active, table=counts.table, box=counts.box,
                          total=counts.total, repeating=arbiter.automatic, study=bool(study))

            message = snap.message if snap else None
            if snap and not message and arbiter.stopped and arbiter.active is Source.HAND:
                message = "Learned! Open hand still: repeat" if repeat_next else "Hold an open hand still to start"
            if study:
                if snap.message and snap.message.startswith("Tracking failed"):
                    asked = snap.message
                elif study.phase == "ready" and arbiter.active is Source.PHONE and not intents[Source.PHONE].valid:
                    asked = "Connect the phone to go on"
            message = asked or message
            frame = compose(sim.render("follow", 880, 640), sim.render("gripper", 400, 240),
                            snap.picture if snap else canvas(), show(state, arbiter),
                            message, snap.fps if snap else None, sim.status,
                            sim.measure(), counts, arbiter.automatic)
            if recorder:
                recorder.write(frame)
            if args.no_window:
                time.sleep(.001)
                continue
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 0xFF:
                key = keys.read() or 0xFF
            key = ord(chr(key).lower())
            if key == ord("q") or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if study and (study.key(key) or not study.allows(key)):
                continue
            if key == ord(" "):
                arbiter.stop("keyboard stop")
            elif key == ord("r"):
                arbiter.request_resume()
            elif key == ord("c") and tracking and arbiter.active is not Source.PHONE:
                arbiter.stop("calibrating")
                tracking.calibrate(arbiter.active)
            elif key == ord("n"):
                arbiter.stop("new round")
                repeat_next = False
                sim.reset()
            elif key == ord("a") and not calibrating:
                repeat_next = False
                toggle_repeat()
            elif key == ord("s") and tracking:
                tracking.skip_training()
            elif key in (ord("+"), ord("=")) and tracking:
                tracking.adjust_sensitivity(1.25)
            elif key in (ord("-"), ord("_")) and tracking:
                tracking.adjust_sensitivity(0.8)
            elif key in KEYS:
                arbiter.set_active(KEYS[key])
    except KeyboardInterrupt:
        pass
    finally:
        for part in (study, keys, recorder, log, tracking, phone, sim):
            if part:
                try:
                    part.close()
                except Exception as exc:
                    print(f"Closing: {exc}")
        cv2.destroyAllWindows()


def show(state, arbiter: Arbiter):
    """The arbiter knows why it stopped; prefer its reason on screen."""
    return replace(state, active=arbiter.active, stopped=state.stopped or arbiter.stopped,
                   stop_reason=arbiter.reason or state.stop_reason)
