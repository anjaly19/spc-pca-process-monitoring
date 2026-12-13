# Process monitoring with SPC and PCA
Fault detection on the Tennessee Eastman process, a public benchmark of **simulated** chemical plant data (52 variables, one sample every 3 minutes).

## Method
1. Individuals (I-MR) control limits for each variable, from normal training data (d00).
2. PCA on standardised training data, keeping 85% of variance (27 components).
3. Hotelling T² (unusual movement inside the model) and Q (broken relationships between variables).
4. Test on normal data and 21 faults. Faults begin after sample 160.

## Results
| Check on normal data | False alarm rate |
|---|---|
| Any of 52 individual I-charts | 99.7% |
| PCA, textbook 99% limits | 18.9% |
| PCA, limits calibrated on first half of d00_te, measured on second half | 5.0% |

With calibrated limits, 9 of 21 faults are detected in at least 95% of faulty samples. Faults 3, 9 and 15 stay below 8%, barely separable from normal. Full table: results/detection.csv.

For fault 4, the largest contributors to Q are XMV10 (reactor cooling water flow) and XMEAS9 (reactor temperature), which fits a cooling water disturbance.

![PCA charts](figures/pca_charts.png)
![I charts](figures/i_charts_fault4.png)
![Contributions](figures/contributions_fault4.png)

## Limits
- Simulated data.
- False alarms are still above the intended level. Likely causes are autocorrelation and differences between the normal datasets; this was not tested.
- Calibration uses only 480 samples, and fault results share the same simulator run conditions.
- Contributions point to affected variables, not proven root causes.

## Run
    pip install -r requirements.txt
    python spc_pca.py
    python -m pytest

Data: https://github.com/camaramm/tennessee-eastman-profBraatz (licence in data/LICENSE). Original process: Downs and Vogel (1993). Built with AI assistance.
