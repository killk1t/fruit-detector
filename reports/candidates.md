# Final candidates on own val (threshold swept per row, IoU 0.50)

| run | head | TTA | conf | mAP50 | mAP50:95 | macro F1 | count MAE | banana R | pear P | ms/img |
|---|---|---|---|---|---|---|---|---|---|---|
| y11s_640 | - | off | 0.40 | 0.835 | 0.554 | 0.800 | 0.257 | 0.52 | 0.67 | 70.5 |
| y11s_640 | - | on | 0.50 | 0.867 | 0.592 | 0.810 | 0.247 | 0.54 | 0.70 | 97.0 |
| y11m_640 | - | off | 0.35 | 0.840 | 0.529 | 0.806 | 0.199 | 0.59 | 0.84 | 76.4 |
| y11m_640 | - | on | 0.50 | 0.862 | 0.561 | 0.831 | 0.203 | 0.64 | 0.81 | 104.9 |
| y11l_640 | - | off | 0.50 | 0.866 | 0.559 | 0.828 | 0.206 | 0.62 | 0.92 | 80.5 |
| y11l_640 | - | on | 0.50 | 0.892 | 0.589 | 0.842 | 0.189 | 0.68 | 0.88 | 128.7 |
| y11s_640_oi | - | off | 0.35 | 0.835 | 0.549 | 0.811 | 0.223 | 0.64 | 0.79 | 70.8 |
| y11s_640_oi | - | on | 0.35 | 0.852 | 0.624 | 0.821 | 0.226 | 0.75 | 0.77 | 97.4 |
| y11m_640_oi | - | off | 0.20 | 0.847 | 0.530 | 0.818 | 0.189 | 0.68 | 0.78 | 73.5 |
| y11m_640_oi | - | on | 0.55 | 0.892 | 0.576 | 0.842 | 0.203 | 0.62 | 0.83 | 104.8 |
| y11l_640_oi | - | off | 0.45 | 0.859 | 0.554 | 0.810 | 0.233 | 0.61 | 0.82 | 81.4 |
| y11l_640_oi | - | on | 0.55 | 0.855 | 0.560 | 0.811 | 0.223 | 0.64 | 0.81 | 126.2 |
| y26l_640_oi | NMS-free | off | 0.40 | 0.825 | 0.556 | 0.774 | 0.267 | 0.52 | 0.76 | 79.6 |
| y26l_640_oi | NMS | off | 0.40 | 0.861 | 0.573 | 0.800 | 0.243 | 0.62 | 0.77 | 82.0 |
| y26l_640_oi | NMS | on | 0.50 | 0.860 | 0.574 | 0.802 | 0.247 | 0.64 | 0.73 | 123.5 |

All rows above: own val **before** Nikita's banana label fixes (`dataset` `af832b1`; 1 val frame changed, banana 56 → 57).
On the corrected val (threshold 0.55, TTA on):

| run | labels trained on | mAP50 | mAP50:95 | macro F1 | count MAE |
|---|---|---|---|---|---|
| y11m_640_oi (final, frozen) | `dataset` 31660c8 | 0.891 | 0.575 | 0.840 | 0.206 |
| y11m_640_oi_fix (not adopted) | `dataset` af832b1 | 0.881 | 0.576 | 0.828 | 0.203 |

Rules fixed before the results: YOLO26 replaces the final model only if better on both macro F1 and mAP50:95;
the label-fix retrain replaces it unless more than 0.01 worse on either. Reports: `own_val_metrics.md`,
`cand_y11m_640_oi_fix_tta_metrics.md`.
