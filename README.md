# Tri-Control Robot

A simulated robot arm on a fixed stand that you control with your hand, your eyes or your phone. It has four joints and an electromagnet that holds a canister while switched on. Left and right turn the arm, closer and further change its reach. The screen shows the magnet position and the distance to the nearest canister in millimetres. Small movements give fine, slow motion. Tracking runs on this computer, and this project's code does not upload camera pictures. Google's MediaPipe library tries to send its own usage logs to Google; their contents have not been checked. There is no physical robot.

![The arm repeating a movement, with the live counts](docs/media/arm.png)

[Demo video](docs/media/demo.mp4) (48 seconds, sped up)

Status: hand control, learning and repeating have been tried with a real hand by one person. Eye control and a real phone have only been tested with synthetic input.

## Install
Needs Python 3.12, and FFmpeg for recording.
```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```
Put MediaPipe's `hand_landmarker.task` and `face_landmarker.task` in `models/` ([hand](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), [face](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)).

## Run
```sh
.venv/bin/python -m tricontrol
```
Press `+` or `-` while running to change hand and eye sensitivity.

Useful options: `--source hand|eyes|phone`, `--lan` (allow a phone), `--no-camera`, `--record`, `--show-camera`. macOS asks for camera access the first time.

| Control | How |
|---|---|
| Hand | Move your palm to move the arm, closer or further for reach. Pinch switches the magnet on; open your fingers for 0.3 seconds to release. Fist stops. Open palm for half a second resumes. |
| Eyes | Look left or right to turn the arm, up or down to change its reach. Close both eyes for about one second to pick, place or resume. |
| Phone | Two joysticks, magnet, pick/place, repeat, resume and stop. Enter the code printed in the terminal. |

## Learn once, then repeat
Carry one canister into the box yourself. The arm records the route, removes pauses, loops and shaking, and then repeats it for every canister by itself. It adjusts the start and end of the route to each canister and each free place, and keeps high enough to pass over the others. When the table is empty, the simulation brings a new box and three new canisters, and the arm goes on until you stop it. If you had already stopped, the next start begins the repeat. The last movement is kept in `runs/movement.json`, so `A` also works after a restart.

One simulated depth sensor on a post counts the canisters on the table and in the box. It measures distances with rays and is not given the canisters' positions. While the arm hides an area, that count waits. The counts are on the screen and the phone, and every change is saved in `runs/counts-<date>.csv`.

Keys: `A` start or stop repeating, `1` `2` `3` choose the control, `R` resume, `Space` stop, `C` train the hand or calibrate the eyes again, `S` skip hand training, `N` put the canisters back, `Q` quit.

## User study
A guided comparison of hand and joystick control for new users, with its own analysis and chart: see [docs/STUDY.md](docs/STUDY.md). No results exist yet.

## Safety
The robot starts stopped, obeys one control at a time, and accepts a stop from any active device. Hand control starts with about 25 seconds of training that learns your centre, reach, pinch and fist. Sit far enough back that your open hand fills about a third to half of the picture height. Each start also takes your hand's present position as the new centre. A fist halts the arm at once and becomes a stop after 0.12 seconds. Motion halts as soon as tracking is lost; if a hand stays out of view for 0.5 seconds (a face for 0.2), or no new data arrives for 0.3, the robot stops. It never restarts by itself. While the arm repeats, it needs no hand or phone: `Space`, the phone's stop button or a fist held for about a second stops it, and a lost hand does not. Eyes are only tracked in eye mode. With `--lan`, phone traffic is unencrypted, so use it only on a network you trust.

## Tests
```sh
.venv/bin/python -m pytest -q
```
Tests use synthetic hands and eyes. Accuracy with a real person has to be checked separately.
