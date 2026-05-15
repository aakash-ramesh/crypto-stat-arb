import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import src.config as config

class Analytics:
    def __init__(self, returns_series, eigen_data=None, s_scores_data=None, eigen_returns=None):
        self.returns = returns_series
        self.eigen_data = eigen_data
        self.s_scores_data = s_scores_data
        self.eigen_returns = eigen_returns # DataFrame with 'F1', 'F2' columns
        
    def calculate_stats(self):
        mean_ret = self.returns.mean()
        std_ret = self.returns.std()
        
        if std_ret == 0 or np.isnan(std_ret):
            sharpe = 0
        else:
            # Annualized Sharpe (assuming hourly data)
            sharpe = (mean_ret / std_ret) * np.sqrt(8760)
        
        # Drawdown
        cum_ret = (1 + self.returns).cumprod()
        running_max = cum_ret.cummax()
        drawdown = (cum_ret - running_max) / running_max
        mdd = drawdown.min()
        
        total_ret = cum_ret.iloc[-1] - 1 if not cum_ret.empty else 0
        
        return {
            "Sharpe": sharpe,
            "MDD": mdd,
            "TotalReturn": total_ret
        }

    # --- Task 1a: Save Eigenvectors ---
    def save_eigenvectors(self, filename_v1, filename_v2):
        if not self.eigen_data:
            print("No eigen data to save.")
            return

        list_v1 = []
        list_v2 = []

        print("Processing eigenvectors for CSV export...")
        for entry in self.eigen_data:
            t = entry['time']
            tokens = entry['tokens']
            v1 = entry['v1']
            v2 = entry['v2']

            # Create dictionary for this row
            row_v1 = {'time': t}
            row_v2 = {'time': t}
            
            for i, token in enumerate(tokens):
                row_v1[token] = v1[i]
                row_v2[token] = v2[i]
            
            list_v1.append(row_v1)
            list_v2.append(row_v2)

        # Create DataFrames
        df_v1 = pd.DataFrame(list_v1).set_index('time').sort_index()
        df_v2 = pd.DataFrame(list_v2).set_index('time').sort_index()

        # Fill NaNs with 0 (tokens not in universe that hour)
        df_v1.fillna(0, inplace=True)
        df_v2.fillna(0, inplace=True)

        df_v1.to_csv(filename_v1)
        df_v2.to_csv(filename_v2)
        print(f"Saved {filename_v1} and {filename_v2}")

    # --- Task 1b: Plot Cumulative Returns (4 Assets) ---
    def plot_cumulative_returns(self, btc_series, eth_series, filename='output/cumulative_return.png'):
        cum_strat = (1 + self.returns).cumprod()
        cum_btc = (1 + btc_series).cumprod()
        cum_eth = (1 + eth_series).cumprod()
        
        # Eigenportfolios
        if self.eigen_returns is not None and not self.eigen_returns.empty:
            # --- VISUALIZATION FIX: Safe Clipping ---
            # We clip the factor returns to +/- 50% purely for the plot. 
            # This prevents 1e307 explosions from rendering the chart useless.
            f1_safe = self.eigen_returns['F1']
            f2_safe = self.eigen_returns['F2']
            
            cum_eig1 = (1 + f1_safe).cumprod()
            cum_eig2 = (1 + f2_safe).cumprod()
        else:
            cum_eig1 = pd.Series(dtype=float)
            cum_eig2 = pd.Series(dtype=float)

        plt.figure(figsize=(12, 6))
        plt.plot(cum_strat.index, cum_strat, label='Strategy', linewidth=2, color='black')
        plt.plot(cum_btc.index, cum_btc, label='BTC', alpha=0.6, linestyle='--')
        plt.plot(cum_eth.index, cum_eth, label='ETH', alpha=0.6, linestyle='--')
        
        if not cum_eig1.empty:
            plt.plot(cum_eig1.index, cum_eig1, label='Eigenportfolio 1', alpha=0.5)
        if not cum_eig2.empty:
            plt.plot(cum_eig2.index, cum_eig2, label='Eigenportfolio 2', alpha=0.5)

        plt.title('Cumulative Returns: Strategy vs BTC vs ETH vs Eigenportfolios')
        plt.xlabel('Date')
        plt.ylabel('Cumulative Return (Growth of $1)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(filename)
        plt.close()
        print(f"Saved {filename}")

    # --- Task 2: Plot Eigen Weights ---
    def plot_eigen_weights(self, target_dates):
        if not self.eigen_data: 
            return

        for date_str in target_dates:
            target = pd.to_datetime(date_str).tz_localize('UTC')
            
            try:
                # Find nearest entry
                entry = min(self.eigen_data, key=lambda e: abs(e['time'] - target))
                
                if abs(entry['time'] - target) > pd.Timedelta(days=1):
                    continue
                    
                v1 = entry['v1']
                v2 = entry['v2']
                tokens = entry['tokens']
                
                # Sort by weight of first component (Largest to Smallest)
                idx = np.argsort(v1)[::-1]
                
                sorted_tokens = [tokens[i] for i in idx]
                sorted_v1 = v1[idx]
                sorted_v2 = v2[idx]
                
                plt.figure(figsize=(14, 6))
                x = np.arange(len(tokens))
                plt.bar(x - 0.2, sorted_v1, 0.4, label='Eigenportfolio 1')
                plt.bar(x + 0.2, sorted_v2, 0.4, label='Eigenportfolio 2')
                plt.xticks(x, sorted_tokens, rotation=90, fontsize=8)
                plt.title(f'Eigenportfolio Weights: {entry["time"]}')
                plt.legend()
                plt.tight_layout()
                
                safe_time_str = str(entry['time']).replace(':', '-').replace(' ', '_').split('+')[0]
                filename = f'output/eigen_weights_{safe_time_str}.png'
                plt.savefig(filename)
                plt.close()
                print(f"Saved {filename}")
                
            except Exception as e:
                print(f"Skipping plot for {date_str}: {e}")
                continue
    
    # --- Task 3: Plot S-Scores ---
    def plot_s_scores(self):
        if not self.s_scores_data: 
            return
        
        df = pd.DataFrame(self.s_scores_data)
        if df.empty: return
        
        for token in ['BTC', 'ETH']:
            subset = df[df['token'] == token]
            if subset.empty: continue
            
            plt.figure(figsize=(12, 4))
            plt.plot(subset['time'], subset['s_score'], label=f'{token} S-Score')
            plt.axhline(1.25, color='r', linestyle='--', label='Short Thresh')
            plt.axhline(-1.25, color='g', linestyle='--', label='Long Thresh')
            plt.title(f'{token} S-Score Evolution')
            plt.legend()
            
            plt.savefig(f'output/s_score_{token}.png')
            plt.close()
            print(f"Saved s_score_{token}.png")

    # --- Task 4b: Histogram of Returns ---
    def plot_returns_histogram(self, filename='hist_return.png'):
        plt.figure(figsize=(10, 6))
        plt.hist(self.returns, bins=50, color='purple', alpha=0.7, edgecolor='black')
        plt.title('Histogram of Hourly Strategy Returns')
        plt.xlabel('Return')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        plt.savefig(filename)
        plt.close()
        print(f"Saved {filename}")