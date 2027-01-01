# Tri-Control Robot

One simulated robot arm on a fixed stand, with an electromagnet, that a person controls
with hand gestures, eye movement or a phone. Goal: pick up objects, deliver them.
It is a simulation; never describe it as a physical robot.

## Parts
| Folder | Job |
|---|---|
| `tricontrol/contracts.py` | Shared types. Do not change without asking the coordinator. |
| `tricontrol/sim/` | MuJoCo robot and room, arm IK, physics, offscreen rendering |
| `tricontrol/sim/teach.py`, `counter.py` | Learned movement; counting sensor (rays only, no true positions) |
| `tricontrol/vision/` | Camera, hand tracking, eye tracking, each to `ControlIntent` |
| `tricontrol/phone/` | Local web page and WebSocket server to `ControlIntent` |
| `tricontrol/arbiter.py`, `app.py` | Choose active source, safety, dashboard, recording |

## Controls
- Hand: palm position moves the gripper, palm size gives depth, pinch grips, fist stops,
  open palm for 0.5 s resumes.
- Eyes: gaze left/right turns, up/down changes the reach, centre is neutral. Both eyes
  closed 0.8 to 1.5 s confirms an assisted pick or place; closed longer, or face lost, stops.
  Normal blinks do nothing. Requires a short calibration.
- Phone: two touch joysticks (side and reach, height), magnet, confirm and large stop buttons.

## Safety rules (each needs a test)
1. One active source. Stop is honoured from every source.
2. Active intent older than 0.3 s, or invalid: stop the arm. Exception: while repeating a learned
   movement the arm needs no input; every source and the keyboard still stop it (a fist after 1 s more).
3. After any stop, motion needs an explicit resume. Switching source also stops first.
4. Speed, acceleration and joint limits are enforced in the simulator, not by inputs.
5. Phone server: random one-time pairing code, one client, closes on bad messages,
   1 KB message limit. Bind to localhost unless `--lan` is passed.
6. Camera frames are never saved unless `--record-camera` is passed. The project code uploads nothing; MediaPipe itself tries to send usage logs to Google.

## Constraints
- macOS arm64, 8 GB memory, Python 3.12, `.venv`. Run one simulation at a time.
- macOS windows only from the main thread. Render MuJoCo offscreen into the OpenCV dashboard.
- Vision keeps only the newest frame. Tests need no camera, phone or window.
