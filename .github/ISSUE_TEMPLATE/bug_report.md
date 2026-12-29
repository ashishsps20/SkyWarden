---
name: Bug report
about: Report a reproducible problem with SkyWarden
title: "[Bug] "
labels: bug
---

## What happened?

Describe what you expected and what you observed. For security concerns, use the private reporting process in SECURITY.md.

## Reproduction

Include the command or hosted URL, the steps to reproduce the problem and the affected view. For local runs, mention whether you used `python app.py` or a custom Streamlit command.

- For the local or hosted app, name the public sample, **Minimum score**, predicted type, displayed category and whether **SAM masks ready** appeared.
- For training or evaluation, give the stage, split counts and failing command with private paths removed. For a model update, include the displayed detector ID and whether you set `YOLO_MODEL_PATH`.
- For a download, specify the file and affected row or pixel count.
- For video playback, specify the README, Streamlit player or offline player. Include the timestamp and what happened when you played or sought to that point.

## Environment

Include the OS and browser. For the app, add Python, Streamlit, PyTorch and Ultralytics versions, SAM variant and device. Remove secrets and private information from logs and screenshots.
