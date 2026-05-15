# data_loader.py
import pandas as pd
import numpy as np
import src.config as config

class DataLoader:
    def __init__(self, prices_path, universe_path):
        self.prices = self._load_csv(prices_path)
        self.universe = self._load_csv(universe_path)
        
        # Ensure UTC
        self.prices.index = self.prices.index.tz_convert('UTC')
        self.universe.index = self.universe.index.tz_convert('UTC')
        
    def _load_csv(self, path):
        print(f"Loading {path}...")
        df = pd.read_csv(path, parse_dates=['startTime'])
        df.set_index('startTime', inplace=True)
        if 'time' in df.columns:
            df.drop(columns=['time'], inplace=True)
        
        if path == config.PRICES_FILE:
            price_cols = df.columns  # all remaining columns are prices
            df[price_cols] = df[price_cols].replace(0, np.nan)
            
        return df.sort_index()

    def get_universe_at(self, timestamp):
        """Returns the list of top 40 tokens for a specific hour."""
        if timestamp not in self.universe.index:
            return []
        return self.universe.loc[timestamp].values.tolist()

    def get_history_window(self, timestamp, window_size, tokens):
        """
        Retrieves price data for [t - window, t].
        Forward fills missing data within the window.
        """
        # Get location
        try:
            loc = self.prices.index.get_loc(timestamp)
        except KeyError:
            return None
            
        if loc < window_size:
            return None
            
        # Slicing: We need t-M to t (inclusive)
        start_idx = loc - window_size
        end_idx = loc + 1
        
        subset = self.prices.iloc[start_idx:end_idx][tokens]
        subset.ffill(inplace=True)
        return subset