# Privacy notice

DriveSense `v0.1.0` is an experimental, local-first Android app.

## Data processed

- Front-camera frames are analyzed for face and eye signals.
- Optional rear-camera frames are analyzed for coarse object categories on supported concurrent-camera devices.
- Optional Activity Recognition events indicate entry to or exit from the `IN_VEHICLE` state.
- Local preferences store feature-toggle choices.

## Retention and sharing

DriveSense does not record camera frames, persist detection results, create user accounts, or upload frames/results. Alerts and overlays are produced locally. Preference backup and device transfer are disabled.

DriveSense uses Google ML Kit, MediaPipe, and Google Play services. Those SDKs may use network access for metrics, configuration, or updates under Google's applicable terms. DriveSense does not add a frame-upload path or its own internet permission.

## Your choices

Camera permission is required for alertness estimation. Activity Recognition and road-object detection are optional. You can deny permissions, disable optional features, or stop using the app. Removing app data or uninstalling the app deletes its local preferences according to Android behavior.

For a privacy bug, follow [SECURITY.md](SECURITY.md) instead of posting sensitive details publicly.
