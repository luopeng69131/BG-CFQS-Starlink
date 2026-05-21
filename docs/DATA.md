# Data Format

This repository does not redistribute the StarNet datasets. Please obtain the original measurements from the StarNet project:

https://github.com/ConnectedSystemsLab/StarNet

BG-CFQS expects a processed pandas pickle (`.pkl`) containing one row per measurement timestamp. The default loader follows the feature schema used in our paper experiments.

## Required Columns

| Column | Type | Description |
| --- | --- | --- |
| `timestamp` | datetime-like | Measurement timestamp. Used to derive cyclic time features. |
| `throughput` | numeric | Target throughput series. Also used as historical throughput input. |
| `latency` | numeric | Preserved for compatibility; excluded from default auxiliary features. |
| `alt` | numeric | Satellite altitude/elevation-related feature from StarNet preprocessing. |
| `az` | numeric | Satellite azimuth feature. |
| `distance` | numeric | User-to-satellite distance feature. |
| `sat_name` | string/category | Satellite identifier; label-encoded by the loader. |
| `n_candidates` | numeric | Number of candidate satellites. |
| `clouds` | numeric | Weather/cloud feature. |
| `pressure` | numeric | Weather/pressure feature. |
| `humidity` | numeric | Weather/humidity feature. |
| `hour` | numeric | Hour feature used to construct `t_hour`. |

The loader derives `t_s`, `t_minute`, `t_hour`, and `t_d_of_w` from the timestamp and `hour` fields. If your local StarNet preprocessing uses different column names, either rename the columns to this schema or adapt `bg_cfqs/data.py`.

## Default Forecasting Setup

| Setting | Default |
| --- | --- |
| Historical window | `L=75` |
| Prediction horizon | `H=15` |
| Split protocol | First 80% for training/calibration, last 20% for testing/evaluation |
| Default excluded auxiliary columns | `timestamp`, `latency`, `throughput` |

`throughput` is excluded only from auxiliary covariates. The historical throughput sequence is still always included as the main autoregressive input.
