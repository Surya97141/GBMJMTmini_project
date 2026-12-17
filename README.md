# ARTEMIS: Autonomous RL Trading Research Dashboard

ARTEMIS is a research prototype for automated reward engineering in reinforcement-learning trading. It combines a PPO trading agent, an attention-augmented LSTM that diagnoses trajectory failure modes, and a SAC meta-policy that proposes reward adjustments for another training/evaluation loop.

The project uses historical NIFTY 50 data, with code for cross-market evaluation on BSE Sensex and Gold futures. It includes a Streamlit dashboard for inspecting performance, regime robustness, episode diagnostics, ablation results, meta-policy training, cross-market evaluation, and reward configurations.

**Live dashboard:** <https://gbmjmtminiproject-38y377sxqyjzii6dkofbiu.streamlit.app/>

> **Research disclaimer:** This is an experimental backtesting project, not financial advice or a live trading system. Historical results do not imply future performance.

## Run the dashboard

From the repository root:

```bash
cd artemis
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Fetch/cache the historical market data used by the dashboard
python -m data.fetcher

# Launch the dashboard
streamlit run dashboard/app.py
```

The dashboard uses yfinance to fetch data when it is not already cached. Trained PPO, LSTM, and SAC model artifacts are included under `artemis/models/`; the app displays an informational message for a missing model. The Streamlit app runs locally by default.

## Research pipeline

The full training and experiment sequence is documented in [`artemis/README.md`](artemis/README.md). It covers base PPO training, failure-mode data generation, LSTM and SAC training, ablation studies, cross-market evaluation, and statistical summaries. Meta-policy training and the full ablation grid can be compute-intensive.

## Results and limitations

The repository includes a regime-grid Sharpe-ratio artifact at `artemis/results/regime_grid.json` and meta-training logs. These are exploratory backtest outputs, not a substitute for repeated-seed statistical evaluation. The full ablation and cross-market result tables have not yet been published in the README; report performance claims only after regenerating and documenting those results, including the data period, baselines, seeds, and evaluation procedure.

## Project structure

- `artemis/agent/` — PPO training and evaluation
- `artemis/diagnostics/` — attention-LSTM failure diagnosis
- `artemis/meta/` — SAC meta-policy and reward adjustment loop
- `artemis/experiments/` — ablation, regime, and cross-market experiments
- `artemis/dashboard/` — Streamlit research dashboard
- `artemis/models/`, `artemis/logs/`, `artemis/results/` — saved artifacts and outputs

## License

MIT. See [LICENSE](LICENSE).
