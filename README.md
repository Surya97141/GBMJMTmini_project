# ARTEMIS

*Autonomous Reinforcement Trading with Episode-Mapped Intelligent Self-improvement*

Anyone who has trained an RL trading agent knows the reward function is where most of the
time goes. The agent panic-sells, or overtrades, or sits on a losing position, and you go
back and tweak a penalty weight by hand, retrain, and look again. ARTEMIS is my attempt to
automate that loop: one model looks at how an episode went wrong, and another learns how
to adjust the reward weights in response.

**Live dashboard:** <https://gbmjmtminiproject-38y377sxqyjzii6dkofbiu.streamlit.app/>

> This is a research and backtesting project on historical data. It is not financial
> advice and not a live trading system.

## How it works

1. **Trade.** A PPO agent (stable-baselines3) trades the NIFTY 50 index, long or flat,
   on daily data with technical indicators (RSI, MACD, Bollinger bands, EMA distance,
   volume ratio). The data is split into three periods: bull (2020–21), bear (2022) and
   sideways (2023 to mid-2024).
2. **Diagnose.** An LSTM with multi-head self-attention reads a whole episode and labels
   it as profitable or as one of five failure modes: panic selling, holding too long,
   overtrading, missing a rally, or a deep drawdown. The attention weights show which days
   drove the decision. It's trained on episodes from deliberately "broken" reward
   functions, where each kind of breakage produces a known failure.
3. **Adjust.** A SAC meta-policy looks at the diagnosis, the current reward weights and
   the agent's metrics, and proposes changes to the six reward weights.
4. **Retrain and check.** The agent is fine-tuned on the new reward. The change is kept
   only if the Sharpe ratio improves on the same evaluation windows; otherwise it's
   rolled back.

On top of that there's an ablation setup (PPO alone, hand-written fixes, random fixes and
the full loop, over three periods and five seeds), a cross-market test on BSE Sensex and
gold futures, and a Streamlit dashboard with eight tabs to look at all of it.

## Running it

```bash
git clone https://github.com/Surya97141/GBMJMTmini_project
cd GBMJMTmini_project
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd artemis
python -m data.fetcher             # uses the cached CSVs, or downloads with yfinance
streamlit run dashboard/app.py
```

All scripts are run from inside `artemis/`. The saved models were made with Python 3.13;
on a different Python version, fine-tuning them can crash because SB3 pickles the
learning-rate schedule. Pass `custom_objects={"lr_schedule": lambda _: 3e-4,
"clip_range": lambda _: 0.2}` to `PPO.load`, or retrain. The full training pipeline, step by step, is
in [artemis/README.md](artemis/README.md). Be warned that meta-training and the full
ablation take hours on a CPU.

## Results so far

Honestly: not much yet that I'd stand behind.

- The saved models and the files in `artemis/results/` and `artemis/logs/` come from
  short exploratory runs, made **before** the fixes listed below. Their Sharpe ratios are
  not valid and need re-running.
- The full ablation (`experiments/ablation.py`) hasn't been completed. The one attempt
  stopped after the first seed, so there is no ablation table yet.

Once the pipeline has been re-run with the fixed code, the numbers will go in
[artemis/README.md](artemis/README.md#results).

## Fixes made in December 2026

While reviewing the code I found these problems. Most of them made the earlier numbers
look better than they were:

1. **The meta-policy could make trading free.** The reward weight for transaction costs
   was also used as the actual cost charged on each trade, and it was allowed to go to
   zero. The meta-policy learned to do exactly that. The real cost is now a fixed 0.1% per
   trade (`MARKET_COST_RATE` in `env/trading_env.py`); the reward weight only changes how
   much trading is penalised.
2. **Rejected changes weren't rolled back.** `finetune()` trains the model in place, so
   after a rejected step the agent kept the weights it had learned with the rejected
   reward. The candidate is now trained on a copy (`meta/meta_train.py`).
3. **Look-ahead in the features.** Each period was min-max scaled using its own full
   date range, so every day "knew" the future high and low. Scaling now uses only the
   data up to each day (`data/fetcher.py`).
4. **The 10 evaluation episodes were identical.** The policy is deterministic and every
   episode started on day 0 of the same data. Evaluation now uses ten six-month windows
   with different, seeded start days (`agent/evaluate.py`).

5. **Selling while flat counted as a trade.** A SELL with no open position did nothing,
   but it was logged as a trade and penalised as one. Only real buys and sells count now.
6. **The profit-taking bonus never fired.** It checked for a profitable sale after the
   sale had already closed the position, so it always saw zero profit. The check now
   happens before the position is closed.

I also fixed the meta-inference log, which recorded every failure mode with a count of 1.

## Known limitations

- One asset, long or flat only. No shorting, position sizing or portfolio.
- The bull/bear/sideways periods are chosen by date, not detected.
- The diagnostic LSTM learns from synthetic labels (which reward was broken), not from
  real failures labelled by a person, so it may not recognise failures that look
  different.
- The Sharpe ratio comes from a few hundred trading days, which is a small sample.
- Cross-market results compare buy-and-hold over the whole period with the agent's
  six-month windows, so they aren't directly comparable.

## Project structure

```
artemis/
├── data/          yfinance download, indicators, causal scaling, cached CSVs
├── env/           trading environment and the deliberately broken reward variants
├── agent/         PPO training, evaluation and episode collection
├── diagnostics/   attention-LSTM failure diagnosis
├── reward/        hand-written fixes (ablation baseline) and reward <-> vector helpers
├── meta/          the meta-environment (RL over RL) and the SAC meta-policy
├── experiments/   ablation, cross-market, multi-seed runs, statistics
├── dashboard/     Streamlit app (8 tabs)
├── models/        saved PPO, LSTM and SAC weights
├── logs/          meta-training and meta-inference logs
└── results/       experiment outputs
```

## License

MIT. See [LICENSE](LICENSE).
