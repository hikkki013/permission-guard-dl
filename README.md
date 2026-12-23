# Permission Guard DL

**One thesis project, two repositories.** [Permission Guard](https://github.com/hikkki013/permission-guard) is the private source repository for the working Android application and its explainable scoring baseline. Permission Guard DL is the research continuation of that same project. The planned experiment compares a trained model with the existing score.

Permission Guard DL is the machine-learning research track of **Permission Guard**, my bachelor's thesis project on explainable Android permission auditing at Astana IT University. It explores whether a model trained on Android permission profiles can help prioritize apps for review while keeping its reasoning understandable.

## Android application and baseline

I developed the Permission Guard Android application, including its Flutter interface, Kotlin integration with Android's package manager, and scoring logic. The app audits installed apps on the device. It distinguishes requested permissions from granted permissions and shows which factors contributed to each review-priority score.

I ran **618 functional checks** covering controlled permission profiles, category–permission combinations, and boundary conditions. On a Huawei P30 Pro running Android 10, I changed Telegram's local audit category from Messenger to Online store. Its score went from **66 to 92** and returned to **66** when I restored the original category. The installed app and its permission grants stayed the same. This experiment checked how the score responds to the category input.

## Planned Android experiment

| Step | Approach |
| --- | --- |
| Build an Android dataset | Record requested and granted permissions separately, retain app-category context when available, and document what each review label represents. |
| Split by app package | Keep versions of the same app in one split, check for duplicate permission profiles, and fit preprocessing on the training split. |
| Compare with the app's current score | Evaluate both approaches on the same held-out apps. Report precision and recall when independent review labels are available, and examine false alerts by category. |
| Review explanations | Check whether the permissions and contextual factors surfaced by the model are specific enough for a user to review. |

The Android model is planned. The current application uses an explainable scoring baseline, and the functional checks measure the behavior of that baseline.

## Reproducible coursework

[Assignment 1, Part A](assignment-1/part-a/README.md) documents data auditing, preparation, and verification on the CIC-IDS2017 network-flow dataset. It includes setup instructions, split statistics, and leakage checks. The coursework uses network traffic. Evaluating Android permission risk requires an Android dataset and a separate evaluation.

## Author

Ilona Bogash · B.Sc. Cybersecurity, Astana IT University
