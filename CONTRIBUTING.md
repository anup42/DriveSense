# Contributing to DriveSense

Thank you for helping improve DriveSense. Contributions should preserve its experimental scope, local-first privacy posture, and source-only release policy.

## Before opening a change

1. Search existing issues and discussions.
2. For behavior changes, open an issue describing the use case, device, Android version, and safety/privacy impact.
3. Keep changes focused. Do not combine dependency upgrades, refactors, and feature work unless they are inseparable.

## Local setup

Use JDK 17 and Android SDK Platform 34. Prepare the pinned model explicitly:

```bash
./gradlew prepareModels
./gradlew verifyModels
```

Before submitting, run:

```bash
./gradlew testDebugUnitTest lintDebug assembleDebug
```

Add deterministic JVM tests for pure state changes. Camera, alerts, lifecycle, and concurrent-camera changes also need a physical-device test report.

## Pull requests

- Explain what changed, why, user impact, and validation performed.
- Preserve the application ID `io.github.anup42.drivesense` and the 1.5-second behavior unless an approved issue explicitly changes them.
- Never commit models, APK/AAB files, signing material, credentials, `local.properties`, IDE state, machine-local paths, or build outputs.
- Do not make safety, medical, driver-assistance, accuracy, or privacy claims without evidence.
- Update privacy, safety, third-party, and changelog documentation when relevant.
- Keep public releases source-only unless maintainers establish a reviewed signing process.

By contributing, you agree that your contribution is licensed under Apache-2.0.
