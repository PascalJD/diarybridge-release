# DiaryBridge

**Generate household travel diaries and complete missing trips with one model.**

DiaryBridge uses masked discrete diffusion to model a whole household-day: its
household attributes, vehicles, people, and each person's ordered trips. It can
generate a new diary or fill in hidden fields using any observed part of the record.

This repository accompanies [*Masked Diffusion for Travel Diaries Synthesis*](manuscript.pdf)
by Pascal Jutras-Dubé, Raziq Zaman, Fabian Bastin, Cinzia Cirillo, and Ruqi Zhang.

[Get started](#get-started) · [Data](#data) · [Travel experiments](#travel-experiments) · [Citation](#citation)

<p align="center">
  <img src="assets/count_first_sampling.png" width="850" alt="Count-first sampling: generate roster and trip counts, write the implied padding, then fill the remaining household, vehicle, person, and trip fields.">
</p>

*Count-first sampling fixes the diary's structure before filling its fields.
The diagram uses reduced capacities for illustration; the released encoding has
558 positions, with room for 8 people, 6 vehicles, and 12 trips per person.*

## Get started

Use Python 3.11 and run commands from the repository root. The pinned environment
includes the dependencies for DiaryBridge, AR, and BN.

```bash
git clone https://github.com/PascalJD/diarybridge-release.git
cd diarybridge-release
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -e .
```

For an NVIDIA GPU on Linux, use CPU PyTorch for BN and CUDA 12 JAX
for DiaryBridge and AR. This avoids conflicting cuDNN requirements:

```bash
python -m pip install 'torch==2.7.1+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c requirements.txt -e '.[gpu]'
```

Full training and diffusion sampling benefit from a GPU. Configuration uses
Hydra: append overrides such as `seed=1` or `sampling.num_samples=256` to a command.

## Data

The paper uses the **BMC extract of the 2017/2018 Regional Travel Survey (RTS)**.
Visit the [official RTS page](https://www.mwcog.org/transportation/data-and-tools/household-travel-survey/)
and use the [MWCOG data request form](https://www.mwcog.org/transportation/data-and-tools/modeling/data-requests/)
to request the BMC household, person, vehicle, and trip files and their data dictionary.
The microdata are obtained separately from this repository.

Create a local directory and place the five supplied spreadsheets in it:

```bash
mkdir -p data/raw
```

Package them with their original names at the top level of `data/rts_bmc.zip`,
then encode the data:

```bash
python -m zipfile -c data/rts_bmc.zip \
  data/raw/household_bmc.xlsx \
  data/raw/person_bmc.xlsx \
  data/raw/vehicle_bmc.xlsx \
  data/raw/trip_bmc.xlsx \
  data/raw/RTS_Public_File_data_dictionary.xlsx
python -m diarybridge.data.encode seed=0
```

The encoder writes tokens, vocabularies, legality masks, and the fixed household
split to `data/processed/bmc_drop_t30/`. The default representation uses 30-minute
departure bins and retains 8,201 households: 6,561 for training, 820 for validation,
and 820 for held-out evaluation. Encode once with `seed=0` and reuse that split
for every model seed.

## Train, generate, and inspect

Train DiaryBridge, sample from its best validation checkpoint, and inspect a
generated household:

```bash
python -m diarybridge.train
python -m diarybridge.sample sampling.checkpoint_dir=outputs/train/best
python scripts/render_household.py \
  --samples outputs/samples/md4_count_first --pick typical --timeline
```

Training allows up to 40,000 steps with validation-based early stopping. Sampling
uses the count-first protocol with 512 content steps, 64 count steps, and temperature 1.
Count-first sampling enforces count/padding consistency and excludes references
to nonexistent household members; reciprocal shared travel is learned.

Generated tokens and metadata are saved in `outputs/samples/md4_count_first/`,
alongside JSON and Parquet views. The renderer writes Markdown and LaTeX
household cards and a PDF timeline to
`outputs/household_cards/`.

## Travel experiments

Evaluate household travel generation with three experiments:

| Experiment | What it measures |
| --- | --- |
| `context` | Travel conditioned on household resources and person attributes, with observed trip counts. |
| `members` | Completion of one traveling member's diary, with and without the other members' observed trips. |
| `demand` | Generated travel volume and trip counts across modes, purposes, and departure periods for a fixed population. |

After the training command above, run all three for DiaryBridge with one seed:

```bash
python -m diarybridge.travel generate --experiment all \
  --seeds 0 --methods md4_count_first --diarybridge-root outputs/train
python -m diarybridge.travel score --experiment all \
  --seeds 0 --methods md4_count_first
```

Use `--experiment context`, `members`, or `demand` to run one application.
Generated diaries go to `outputs/travel/`. Scoring writes per-seed and summary
CSVs and a missing-member recovery figure to `outputs/travel/results/`.
This single-seed run is a starting point; the paper reports means and sample
standard deviations over seeds 0–4.

<p align="center">
  <img src="assets/member_evidence.png" width="850" alt="Missing-member recovery improves when peer trips are observed, especially for DiaryBridge; the plot compares diary donor, BN, AR, and DiaryBridge against real diary replay.">
</p>

*Missing-member results from the manuscript. Recovery is the percentage of 892 real
incoming peer references matched by a compatible generated target trip. Attributes and trip
counts are observed in both conditions; bars show five-run means and error bars
show sample standard deviations. Real diary replay provides a reference benchmark.*

To run the full comparison, train DiaryBridge, the autoregressive transformer (AR),
and the Bayesian network (BN) for each seed using the default checkpoint layout:

```bash
for run_seed in 0 1 2 3 4; do
  python -m diarybridge.train seed="$run_seed" \
    training.workdir="outputs/finals/seed$run_seed"
  python -m diarybridge.train model=ar seed="$run_seed" \
    training.workdir="outputs/finals_ar/seed$run_seed"
  python -m diarybridge.baselines.run baseline=bn action=fit seed="$run_seed" \
    output_dir="outputs/baseline_finals/seed$run_seed"
done
python -m diarybridge.travel generate --experiment all
python -m diarybridge.travel score --experiment all
```

The default comparison includes a diary donor, BN, AR, and DiaryBridge's count-first
and joint samplers. The missing-member experiment uses count-first for DiaryBridge.
The donor fits to the training split. The travel evaluations describe the unweighted
retained survey sample; they do not produce a survey-weighted regional forecast.

The selected model and experiment settings live in `configs/`; add `--help` to
any entry point to inspect its options.

## Citation

```bibtex
@misc{jutrasdube2026diarybridge,
  title  = {Masked Diffusion for Travel Diaries Synthesis},
  author = {Jutras-Dubé, Pascal and Zaman, Raziq and Bastin, Fabian and Cirillo, Cinzia and Zhang, Ruqi},
  year   = {2026},
  note   = {Manuscript},
  url    = {https://github.com/PascalJD/diarybridge-release}
}
```

See [LICENSE](LICENSE) for the code license and attribution for the adapted MD4 components.
