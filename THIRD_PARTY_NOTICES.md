# Third-party notices

DriveSense depends on third-party software and services. This file is informational and does not replace the terms supplied by each provider.

## Apache-2.0 software

The following libraries are distributed under the Apache License 2.0. Their copyright notices and source are available from their respective projects:

- [AndroidX](https://github.com/androidx/androidx), including AppCompat, CameraX, ConstraintLayout, Lifecycle, Activity, and Test components.
- [Material Components for Android](https://github.com/material-components/material-components-android).
- [MediaPipe](https://github.com/google-ai-edge/mediapipe), including MediaPipe Tasks Vision.

The Apache License 2.0 text is included in this repository as `LICENSE`.

## Google SDKs and model asset

- [ML Kit Face Detection](https://developers.google.com/ml-kit/terms) is provided under the Google APIs Terms of Service and applicable ML Kit terms.
- [Google Play services Activity Recognition](https://developers.google.com/android/guides/terms) is provided under the Google APIs Terms of Service.
- The MediaPipe Face Landmarker task model is not redistributed in this repository. The explicit `prepareModels` task downloads version `float16/1` from Google storage and verifies SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`. Use of the downloaded asset is subject to its provider's applicable terms.

## Build tools

The Gradle wrapper downloads Gradle 8.7, which is distributed under the Apache License 2.0. The Android Gradle Plugin and Android SDK tools are subject to their respective licenses and are not redistributed by this repository.
