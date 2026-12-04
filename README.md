# Fruit Detector

Hackathon project: an app that finds fruits in photographs, shows where they are and how many there are, and keeps a history of results.

## Goals

- **Detect fruits** in an uploaded photo and draw their positions (bounding boxes) on the image.
- **Count** the fruits found, per fruit type and in total.
- **Save results** (image reference, detections, counts, timestamp) to a database.
- **History view**: browse previously saved results.
- **Export**: select records from the history and download them.
- **Model training / adaptation**: train or fine-tune the detector on the original provided photographs.
- **Validation**: evaluate the model on new, unseen photos and report metrics (e.g. precision, recall, mAP, count error).

## Status

Repository initialized. Stack and app architecture are being decided; code will follow.
