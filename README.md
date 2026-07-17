# DiaryBridge

Household travel diaries are highly structured: each household-day pairs household-level
attributes with a variable number of persons and vehicles and with every person's ordered
chain of trips, all subject to hard consistency constraints. DiaryBridge generates these
diaries with masked discrete diffusion over a fixed-length 558-position canonical encoding
that uses position-factorized vocabularies and explicit count tokens, and it enforces a
legality mask in both the training loss and the sampler so that only admissible tokens
receive probability mass. A two-phase count-first sampler first fixes household composition
and then fills the implied person, vehicle, and trip slots, which guarantees zero
count–padding and phantom-co-traveler inconsistencies by construction; a single-phase joint
sampler is provided as an alternative. The model is trained and evaluated on the BMC extract
of the RTS household travel survey and compared against empirical resampling, IPF, IPU, a
hierarchical Bayesian network, a VAE, CTGAN, and a capacity-matched autoregressive
transformer across marginal and cross-panel fidelity, structural feasibility, joint-travel
consistency, novelty and privacy, downstream utility, and a diary-completion protocol. This
repository accompanies the paper "DiaryBridge: Masked Discrete Diffusion for Structured
Household Travel Diaries".

## Environment

Python 3.11.

```sh
pip install -r requirements.txt
pip install -e .
```

## Data

The raw travel-survey microdata are not redistributed in this repository. Obtain the
Regional Travel Survey (RTS) public-use file from its source (<INSERT SOURCE URL>) and
place the five files — `household_bmc.xlsx`, `person_bmc.xlsx`, `vehicle_bmc.xlsx`,
`trip_bmc.xlsx`, and `RTS_Public_File_data_dictionary.xlsx` — into a single archive at
`data/rts_bmc.zip` (the encoder unpacks it to `data/raw/` automatically). Encoding then
writes the encoded dataset, vocabulary, legality mask, and the 80/10/10 household-level
split to `data/processed/bmc_drop_t30/`:

```sh
python -m diarybridge.data.encode
```

## Training

```sh
python -m diarybridge.train  # DiaryBridge
python -m diarybridge.train model=ar training.workdir=outputs/ar_train  # AR baseline
```

The seed is a config argument (`seed=N`); the paper reports five seeds (0-4).

## Sampling

```sh
python -m diarybridge.sample  # count-first (paper protocol: 512 steps, T=1)
python -m diarybridge.sample sampling.mode=joint  # joint sampler ([PAD] as ordinary token)
python -m diarybridge.sample model=ar sampling.checkpoint_dir=outputs/ar_train/best
```

Samples are written to `outputs/samples/<method>/` as `samples.npy` + `meta.json`.
`scripts/render_household.py --samples outputs/samples/md4_count_first` pretty-prints a
sampled household.

## Evaluation

```sh
python -m diarybridge.evaluate  # marginal TVD, feasibility, joint travel, diversity
python -m diarybridge.baselines.run baseline=resample  # also: ipf ipu bn vae ctgan ar
python -m diarybridge.eval.compare  # cross-method leaderboard over outputs/samples/*
python -m diarybridge.eval.compare compare.downstream.enabled=true  # downstream utility (TSTR)
python scripts/eval_srmse_k.py --glob 'outputs/samples/*' --ref-split test --out outputs/srmse_k
python scripts/eval_srmse_cross.py --glob 'outputs/samples/*' --ref-split test --out outputs/srmse_cross
python -m diarybridge.eval.completion --ckpt outputs/train  # five masking patterns, exact match + NLL
```

## Citation

```bibtex
@article{diarybridge2026,
  title   = {DiaryBridge: Masked Discrete Diffusion for Structured Household Travel Diaries},
  author  = {},
  journal = {},
  year    = {2026}
}
```
