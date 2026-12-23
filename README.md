# COMP0212 – Amazon Basin Modelling

Group 008 | Modelling and Simulation

## Project Overview

This project investigates the extent to which ENSO (El Niño–Southern Oscillation) and AMO (Atlantic Multidecadal Oscillation) influence river discharge in the Amazon basin at Óbidos, after accounting for seasonal variability.

A three-tank hydrological model, statistical tests and Monte Carlo simulations are used to investigate these effects.

## Group Members

- Jasmine Chen – Baseline model
- Maahi Patil – ENSO analysis
- Celine Wang – AMO analysis

## Repository Structure

- `Baseline/` – Development, calibration and evaluation of the baseline hydrological model.
- `ENSO/` – ENSO modelling, statistical analysis, uncertainty analysis and visualisation.
- `AMO/` – AMO modelling, statistical analysis, uncertainty analysis and visualisation.

Each folder contains its own code and input data so that the models can be run separately.

## Python Requirements

The following Python libraries are required:

- NumPy
- pandas
- SciPy
- Matplotlib (version 3.7 or above)
- Numba
- Jupyter Notebook

Install these libraries using the following command:

```bash
python -m pip install numpy pandas scipy "matplotlib>=3.7" numba notebook
```

## Running the Code

Download or clone this repository. Open a terminal in the relevant model folder before running the following commands.

### 1. Baseline

```bash
jupyter notebook 06_ode_three_reservoir.ipynb
```

Run the notebook cells in order. The calibrated model parameters are also provided in `tank_params_seeds.csv`.

### 2. ENSO

```bash
python run_enso.py
```

This runs the ENSO analysis and generates the corresponding results and figures.

The `ENSO_Climate_Analysis.ipynb` notebook can also be opened directly in Jupyter Notebook.

### 3. AMO

```bash
python amo_three_tank_v4.py --reuse
python amo_analysis.py
python amo_seasonal.py
python amo_figures_ieee.py
```

The `--reuse` option uses the supplied calibrated parameters. To repeat the full calibration, run the first command without `--reuse`.

Additional checks and exploratory analyses can be run using:

```bash
python rk4_check.py
python confounder_check.py
python anomaly_skill.py
python amo_improve.py
```

## Data Sources

- ERA5-Land – Precipitation
- GLEAM – Potential and actual evapotranspiration
- ANA – Observed river discharge
- NOAA – ENSO data
- Colorado State University – AMO data

Further details on the methodology, data sources and results are provided in the project report.
