# SA-CSA-TS for Groundwater Source Identification

This repository contains the source code for the paper:
**"A Multi-chain Surrogate-assisted Hybrid Optimization Framework for Joint Identification of Groundwater Contaminant Sources and Hydrogeological Parameters"**
Submitted to *Hydrology and Earth System Sciences (HESS)*.

## Requirement
Flopy
UQPyL


## Structure
- `algorithms/`: Implementation of SA-CSA-TS, SA-CSA (GA and CSA are built-in of UQPyL)
- `cases/`: Modelling scripts and files for Case 1, 2, and 3.
- `obs/`: Observation data of Case 1, 2 and 3.
- `experiments/`: Python scripts for running experiments.
- `bin/`: Execution of mf6.

## How to run

`python -m experiments\run_case1.py`
`python -m experiments\run_case1.py`
`python -m experiments\run_case1.py`