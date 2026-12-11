# Engine Remaining Useful Life Prediction

Predicts how many cycles a turbofan engine has left before failure, using NASA's simulated C-MAPSS FD001 sensor data.

## Results (100 unseen test engines)
| Metric | Value |
|---|---|
| RMSE (true RUL capped at 125) | 15.45 cycles |
| RMSE (uncapped) | 16.44 cycles |
| MAE (capped) | 11.69 cycles |
| Engines due within 30 cycles that were flagged | 23 of 25 (2 false alarms) |

Cross-validation RMSE: Gradient Boosting 13.29, Random Forest 13.69, Ridge 17.90.

![Sensor trends](images/sensor_trends.png)
![Predicted vs true](images/predicted_vs_true.png)

## Method
1. Dropped 7 near-constant sensors, kept 14.
2. Built 20-cycle rolling mean, standard deviation and change since start, per engine, using past data only.
3. Capped the training target at 125 cycles.
4. Compared three models with 5-fold cross-validation grouped by engine.
5. Scored the chosen model once on the test engines.

## Run
    pip install -r requirements.txt
    jupyter notebook engine_rul.ipynb        # Run All
    python predict.py data/test_FD001.txt    # run the notebook first

## Limitations
- Simulated turbofan data with one operating condition and one fault mode; not diesel engine data.
- The 30-cycle alert threshold is an assumption.

## Data
A. Saxena and K. Goebel (2008), Turbofan Engine Degradation Simulation Data Set, NASA Prognostics Data Repository.
