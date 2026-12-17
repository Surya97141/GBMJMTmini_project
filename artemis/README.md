# ARTEMIS: the research pipeline

This is the step-by-step guide to training everything from scratch. For what the project
is and why, see the [main README](../README.md).

Install the dependencies from the repository root (`pip install -r requirements.txt`),
then run every command below from inside this `artemis/` folder.

## Run order

```bash
# 1. Download and cache NIFTY 50, Sensex and gold data (skipped if the CSVs are cached)
python -m data.fetcher

# 2. Train a base PPO agent on one period
python -m agent.train --regime bull

# 3. Generate labelled episodes for the LSTM from the broken-reward environments
python -m diagnostics.gen_data --regime bull

# 4. Train the attention-LSTM
python -m diagnostics.train_lstm

# 5. Train the SAC meta-policy (slow, see below)
python -m meta.meta_train

# 6. Run the ablation, one period at a time (the slowest step by far)
python -m experiments.ablation --regime bull

# 7. Cross-market test on Sensex and gold
python -m experiments.cross_market

# 8. Summarise the ablation with Wilcoxon signed-rank tests
python -m experiments.stats

# 9. Open the dashboard
streamlit run dashboard/app.py
```

The trained meta-policy is applied by `run_meta_inference` in `meta/meta_train.py`, which
the experiments and the dashboard call. It isn't a separate command.

## How long things take

This is research-scale, not a quick demo.

- **`meta.meta_train`**: every meta-step fine-tunes the PPO agent for `finetune_steps`
  timesteps, then evaluates and diagnoses it. To check that everything runs, use
  `meta_timesteps=200, finetune_steps=5000`. A proper run is more like
  `meta_timesteps=2000, finetune_steps=20000`.
- **`experiments.ablation`**: the full grid is 4 conditions × 3 periods × 5 seeds, and
  each run starts with a 200,000-step PPO training. A single 200k-step training took
  about 12 minutes on my machine, so do one period at a time with `--regime`.

## The ablation

| Condition | What it does |
|---|---|
| A. PPO only | No diagnosis, no reward changes |
| B. Hand-written fixes | The LSTM's most common diagnosis picks a fixed rule (`reward/fix_applicators.py`) |
| C. Random fixes | Same as B, but the fix is picked at random. This is the important control: if D doesn't beat C, the diagnosis isn't what's helping |
| D. ARTEMIS | The LSTM diagnosis feeds the SAC meta-policy |

`experiments/stats.py` reports mean ± std per condition and period, and Wilcoxon
signed-rank tests of D against each of the others. I used Wilcoxon rather than a t-test
because five seeds is too few to assume normality.

## Results

No results yet. The ablation hasn't been completed, and the earlier exploratory numbers
were produced before the fixes described in the [main README](../README.md#fixes-made-in-december-2026),
so they aren't valid. This section will get the table once the runs are redone.

## Tech stack

| Part | Library |
|---|---|
| Trading agent | stable-baselines3 (PPO) |
| Meta-policy | stable-baselines3 (SAC) |
| Environment | gymnasium |
| Diagnosis | PyTorch (LSTM + multi-head self-attention) |
| Data | yfinance, pandas, ta |
| Statistics | scipy (Wilcoxon), scikit-learn |
| Dashboard | Streamlit, Plotly |
