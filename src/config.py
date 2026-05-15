# config.py

# File Paths
PRICES_FILE = "data/coin_all_prices_full.csv"
UNIVERSE_FILE = "data/coin_universe_150K_40.csv"

# Time Parameters
WINDOW_SIZE = 240  # M = 240 hours (as per project specification)
TEST_START = "2021-09-26 00:00:00"
TEST_END = "2022-09-25 23:00:00"

# Data Cleaning
MIN_VALID_PCT = 0.80  # Token must have 80% valid data in window (as per paper)

# Trading Thresholds (Avellaneda & Lee 2010, Equation 16)
S_BO = 1.25   # Buy to Open threshold (long entry when s < -1.25)
S_SO = 1.25   # Sell to Open threshold (short entry when s > 1.25)
S_BC = 0.75   # Buy to Close threshold (close short when s < 0.75)
S_SC = 0.5    # Sell to Close threshold (close long when s > -0.5)

# OU Process Parameters
DT = 1 / 8760.0  # Hourly time step in years (Appendix A)