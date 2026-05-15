# Statistical Arbitrage in Cryptocurrency Markets

This project implements the Avellaneda–Lee (2010) statistical arbitrage framework on a universe of large-cap cryptocurrencies using hourly FTX data. The pipeline:

- Builds PCA-based eigenportfolios from normalized returns.
- Regresses token returns on the first two factors to obtain residuals.
- Fits Ornstein–Uhlenbeck (OU) processes to cumulative residuals.
- Computes standardized s-scores and generates long/short signals.
- Backtests an equal-weighted market-neutral strategy over 2021-09-26 to 2022-09-25.

---

## Data

Place the following CSV files in the project root:

- `coin_all_prices_full.csv` – hourly prices for 120+ tokens.
- `coin_universe_150K_40.csv` – top-40-by-market-cap universe at each hour.

The code dynamically selects the current universe and applies forward-fill for sporadic missing prices, enforcing an 80% data-availability rule within each 240-hour window.

---

## Project Structure

```text
.
├── config.py              # Global configuration (paths, window size, thresholds, dates)
├── data_loader.py         # Data loading, cleaning, universe construction
├── models.py              # PCA factor model + OU parameter estimation
├── strategy.py            # s-score calculation and trading rules
├── analytics.py           # Performance metrics and plotting utilities
├── main.py                # End-to-end backtest driver
├── data/coin_all_prices_full.csv
├── data/coin_universe_150K_40.csv
└── output/(generated outputs...)
