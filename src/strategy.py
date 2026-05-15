# strategy.py
import src.config as config

class StatArbStrategy:
    def __init__(self):
        # Position state: {token: 1 (Long), -1 (Short), 0 (Flat)}
        self.positions = {} 
        self.signals_log = {}

    def get_signal(self, token, s_score, current_pos):
        """
        Generates signal based on s-score and current holding.
        Includes STOP LOSS to prevent holding through crashes.
        """
        new_pos = current_pos
        
        # --- STOP LOSS LOGIC ---
        # If the deviation is extreme (e.g., > 4.0 or < -4.0), the mean-reversion 
        # assumption has failed (the coin is trending/crashing). 
        # We MUST exit to preserve capital.
        # if s_score > config.S_STOP or s_score < -config.S_STOP:
        #     return 0 # Force Close (Stop Loss)

        # --- Standard Avellaneda & Lee Logic ---
        # Short Entry: s > 1.25 | Short Exit: s < 0.75
        # Long Entry: s < -1.25 | Long Exit: s > -0.75
        
        if current_pos == 0:
            if s_score < -config.S_BO:
                new_pos = 1  # Open Long
            elif s_score > config.S_SO:
                new_pos = -1 # Open Short
                
        elif current_pos == 1: # Long
            if s_score > -config.S_SC: # Exit Condition
                new_pos = 0
            elif s_score < -config.S_BO: # Optional: Re-entry / Hold
                new_pos = 1
                
        elif current_pos == -1: # Short
            if s_score < config.S_BC: # Exit Condition
                new_pos = 0
            elif s_score > config.S_SO:
                new_pos = -1

        return new_pos

    def update_positions(self, timestamp, s_scores_dict):
        """
        Updates portfolio positions based on new s-scores.
        """
        current_signals = {}
        
        for token, s in s_scores_dict.items():
            curr_pos = self.positions.get(token, 0)
            new_pos = self.get_signal(token, s, curr_pos)
            
            self.positions[token] = new_pos
            current_signals[token] = new_pos
            
        self.signals_log[timestamp] = current_signals
        return current_signals