# Study: teaching the arm by hand or by joystick

**Question:** how long does a new user need to put a canister in the box with hand tracking, compared with a joystick?
Main result: average time over three attempts, for each person with each control. An unfinished attempt counts as 120 seconds.
Extra results: success, pick-ups, stops, distance moved and a rating from 1 to 7.

Decide before the first person: how many people will take part, and that time is the main result. Do not change this after
seeing results. Ten people is a small study. It can show a large difference, but finding none does not prove that both are equal.

## Before you start
- Ask your university supervisor whether you need ethics approval, and get each person's consent.
- Use new users. People who already practised with this robot, including you, should only use `P00`, which is never analysed.
- Use the same computer, chair distance and lighting for everyone.
- Use the joystick on a phone: add `--lan`, and use a Wi-Fi network you trust because the link is not encrypted. Connect it
  before the person starts. Use the same phone for everyone.

## One session, about 15 minutes
1. Tell everyone the same thing: "Move the arm to the named canister, switch the magnet on, and put it in the box. Be quick but
   careful. You can stop at any time without giving a reason."
2. Use `P01` for the first person, `P02` for the second, and so on:
   ```sh
   .venv/bin/python -m tricontrol --study P01 --lan
   ```
   Odd numbers start with the hand and even numbers with the joystick. Use an even number of people.
3. Follow the screen. Each control has one practice, three timed attempts and a rating (keys `1` to `7`).
   Hand training comes before the first hand attempt and is not timed.
4. Do not help during timed attempts. Write down anything unusual. Hand training (`C`) and sensitivity (`+` `-`) can only be
   changed between attempts. Use the same rule for everyone, and note it if you change something.

The timer starts when the arm starts, and ends when the named canister rests in the box. Stops count towards the time.
The automatic pick and repeat buttons are switched off, so people do the whole job themselves.

If a session is broken off, close the app with `Q`. The results list it as not finished. After a technical problem, use a new
number with the same odd or even order. If someone chooses to stop, report it, and do not quietly replace that person.

## Results
```sh
.venv/bin/python -m tricontrol.study
.venv/bin/python -m tricontrol.study_chart
```
Results are in `runs/study/results.csv`, which Git ignores. Only codes are stored: no names, dates or camera pictures, and the study refuses to record. If you keep a
list of names and codes, store it somewhere else.

Averages are always shown. From six people on, each row also has a 95% bootstrap interval and a paired sign-flip test. Report the
difference and its interval, not only the p value. With so few people the interval is approximate, and the test assumes that
differences are spread evenly around their centre. If the order is unbalanced, no test is shown. If many attempts fail, report
success first, because 120 seconds is then only a minimum.

## Limits to mention
The arm is simulated. Hand tracking and the joystick share the same arm speeds, but this is one joystick design and one laptop
camera. Results may differ for a real arm, other tasks or trained users. The time does not include hand training (about 25
seconds), so mention it.
