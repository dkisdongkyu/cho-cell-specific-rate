# Event-aware IEKS for cell-specific rate estimation

This code estimates cell-specific kinetic rates and state trajectories in fed-batch mammalian cell cultures with an event-aware iterated extended Kalman smoother (IEKS).
Sampling and bolus feeding enter the state-space model as closed-form transitions, and the smoother uses the measurements of the whole batch.
The back-calculation method (BM), the event-aware extended Kalman filter (EA-EKF) and the single-pass smoother (EKS) are included as baselines, together with the simulated dataset of the paper.

## Install

Python 3.9 or newer. The tests pass with numpy 1.24 to 2.0, pandas 2.0 to 2.2 and matplotlib 3.7 to 3.9 (the paper's runs used Python 3.8).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start

```bash
python run_estimation.py data/simulated_9batches
```

This runs BM, EA-EKF, EKS and IEKS on every batch and writes `results/simulated_9batches/`: one CSV per method with the state and rate trajectories of all batches (with SD columns for the Kalman methods), `estimates.pkl`, and a figure per batch.

From Python:

```python
from ieks import load_dataset, run_pipeline

ds = load_dataset("data/simulated_9batches")
res = run_pipeline(ds, q_theta=[1e-2, 1e-1, 1e-1, 1e-1, 1e-1, 1.0])
res[5]["ieks"]        # time, step type, states and specific rates of batch 5
```

`q_theta` is the diagonal of the specific-rate process noise covariance $\mathbf{Q}^{\theta}_{\mathrm{c}}$, with one value per measured variable. It is the main tuning parameter, and larger values let the rates change faster.
The paper used `1e-2 1e-1 1e-1 1e-1 1e-1 1` for the simulated data and `5e-3 1e-1 2e-1 1e-4 1e-3 1e-3 1` for the experimental data ($X_\mathrm{v}$, Glc, Lac, Gln, Glu, Amm, $P$), passed as `--q-theta` to `run_estimation.py`.
All other settings default to those of the paper.

### Your own data

A dataset is a folder with `measurements.csv`, `feed_bolus.csv`, `feed_cont.csv` and `variable_info.json`.
[data/README.md](data/README.md) gives the columns, units and rules of each file with examples, and `data/simulated_9batches` can serve as a template.

## Reproducing the paper

```bash
python reproduce_paper.py
```

This runs the estimation on `data/simulated_9batches` with the paper's settings and writes to `results/paper/`:

- `table4_reconstruction_r2.csv`: reconstruction $R^2$ at the sampling times for EKS and IEKS.
- `convergence_timing.csv`: IEKS iterations and wall-clock time per batch.
- `fig3_convergence.pdf`, `fig4_estimates_batch5.pdf`, `fig5_reconstruction_batch5.pdf`: raw panels of Figures 3 to 5.

`pip install pytest` and then `python -m pytest tests` check the estimates and Table 4 against the runs behind the paper. The estimates agree to about 1e-12 (relative), which is the size of floating-point differences between platforms.

## Data availability

`data/simulated_9batches` holds the daily measurements and feeding records of the nine simulated batches.
The experimental NIST CHO dataset of the paper is confidential and is not included.

## Citation

```bibtex
@article{Kim2027ChoSpecificRates,
  title   = {Event-aware iterated extended Kalman smoothing for cell-specific kinetic rate estimation in fed-batch mammalian cell cultures},
  author  = {Kim, Dongkyu and Kim, Han Bit and Cho, Young Hyun and Pyo, Young Wook and Lee, Janghan and Kim, Seo-Yeon and Kim, Jihoon and Hong, Moo Sun},
  journal = {Computers \& Chemical Engineering},
  year    = {2027},
  volume  = {},
  pages   = {},
  doi     = {}
}
```

## License

MIT, see [LICENSE](LICENSE).
