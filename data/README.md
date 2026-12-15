# Preparing your own data

A dataset is a folder with four files. The easiest start is to copy `simulated_9batches` and replace the values with your own.

```
my_data/
  measurements.csv    one row per sample
  feed_bolus.csv      one row per bolus feed
  feed_cont.csv       one row per continuous feed period (may be header only)
  variable_info.json  units and plot labels of the measured variables
```

## Units

- Time is in days, volumes in L and viable cell density (VCD) in 10^9 cells/L.
- Each concentration may have any unit, but measurements and feeds must use the same unit for the same component.
- The unit of a specific rate follows from these. A concentration in mM gives a rate in mmol/10^9 cells/day, and mg/L gives mg/10^9 cells/day. The growth rate is in 1/day.

## measurements.csv

| Column | Content | Empty cells |
|---|---|---|
| `Batch id` | Batch label (number or text), the same in all files | no |
| `Time (day)` | Sampling time | no |
| `Sampling volume (L)` | Volume removed at this sample, 0 if nothing was removed | no |
| `VCD (10^9 cells/L)` | Viable cell density | allowed |
| one column per component, e.g. `Glucose (mM)` | Concentration, with the product as the last component | allowed |
| `Volume (L)` | Working volume right after this sample was taken | no |

Example, rounded from batch 1 of the simulated data, with one glutamine value removed to show a missing measurement:

```
Batch id,Time (day),Sampling volume (L),VCD (10^9 cells/L),Glucose (mM),Lactate (mM),Glutamine (mM),Ammonium (mM),Product (mg/L),Volume (L)
1,0,0,0.381,46.72,1.028,11.20,0.210,0,0.998
1,1,0.01,0.687,33.38,4.802,,2.034,1.609,1.005
1,2,0.01,1.001,32.31,8.731,7.271,3.651,6.374,0.999
```

- Keep the column order: `Batch id`, `Time (day)`, `Sampling volume (L)`, VCD, the components, and `Volume (L)` last. The component names are free, but the feed files must use the same names.
- Within a batch, the rows must be sorted by time with no repeated time. Batches may follow one another in the same file.
- The first row of a batch is the initial state, and the estimates start at its time.
- `Volume (L)` is the measured or logged volume. A volume change that the samples and feeds do not explain, such as base addition or evaporation, is treated as a constant flow between the two samples that carries no components.
- Leave a cell empty when a value was not measured. Do not write 0, because 0 is read as a measured value. BM fills missing values by mass balance, and the Kalman methods skip them. Every variable needs at least two measured values in each batch.
- The default measurement noise treats the last component as the product (see `--r-ratio` below). If the last column is not a product, give `--r-ratio` yourself.

## feed_bolus.csv

| Column | Content |
|---|---|
| `Batch id` | Batch label |
| `Time (day)` | Time of the addition |
| `Feed volume (L)` | Added volume |
| one column per component of `measurements.csv` | Concentration in the feed, 0 if the feed does not contain it |

```
Batch id,Time (day),Feed volume (L),Glucose (mM),Lactate (mM),Glutamine (mM),Ammonium (mM),Product (mg/L)
1,3,0.01,555.07,0,0,0,0
1,3,0.005,0,0,136.85,0,0
1,5,0.01,555.07,0,0,0,0
```

- Feeds given at the same time may stay as separate rows, such as the glucose and glutamine feeds on day 3 above. They are merged, with the volumes added and the concentrations weighted by volume.
- When a feed and a sample share a time, the sample is taken first and the feed is added right after. The day-3 measurement is therefore the culture before the day-3 feed.
- A feed must not come before the first sample of its batch. A feed at the first sample time also needs nonzero initial values. If an initial value is 0, such as the product at inoculation, record the feed slightly later, e.g. 0.001 day after the sample.
- No cell may be empty. Write 0 for a component the feed does not contain.
- Every component of `measurements.csv` needs a column, while VCD has none. The order of the columns does not matter.
- Without bolus feeds, keep only the header row.

## feed_cont.csv

| Column | Content |
|---|---|
| `Batch id` | Batch label |
| `Feed start (day)`, `Feed end (day)` | Period of the continuous feed |
| `Flow rate (L/day)` | Constant flow rate over the period |
| one column per component of `measurements.csv` | Concentration in the feed |

- Overlapping periods add up. A period with zero flow has no effect, as in the simulated data.
- No cell may be empty.
- Without continuous feeds, keep only the header row.

## variable_info.json

One entry per measured variable, in the column order of `measurements.csv`: VCD first, then the components, without volume. The strings are LaTeX and are used only for plot labels.

```json
{
    "VCD": {
        "unit": "\\mathrm{10^9 \\ cells/L}",
        "specific_rate_unit": "\\mathrm{1/day}",
        "abbreviation": "X_\\mathrm{v}"
    },
    "Glucose": {
        "unit": "\\mathrm{mM}",
        "specific_rate_unit": "\\mathrm{mmol/10^9 \\ cells/day}",
        "abbreviation": "\\mathrm{Glc}"
    }
}
```

## Running

```bash
python run_estimation.py data/my_data --q-theta 5e-3 1e-1 2e-1 1e-4 1e-3 1e-3 1
```

The files are checked before the estimation starts. A file that breaks one of the rules above stops the run with a message naming the file and column, for example `sampling times of batch 1 must increase from row to row`.

- `--q-theta` takes one value per measured variable in the column order: the growth rate first (for VCD), then one rate per component. Larger values let a rate change faster. The values above are those of the paper for its experimental data with seven variables, and a dataset with other variables needs its own.
- `--r-ratio` takes the relative measurement standard deviation of each variable and then of the volume. The default is 0.05 for VCD, 0.08 for each metabolite, 0.05 for the product and 0.01 for the volume.

The results go to `results/my_data/`. See the main README for the output files.
