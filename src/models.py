# models.py - 100% COMPLETE VERSION WITH MEAN CENTERING
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
import src.config as config

class PCAFactorModel:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.pca = PCA(n_components=n_components)
        self.weights = None
        self.eigenvalues = None
        self.Q = None 
        self.valid_tokens = None

    def fit(self, returns_df):
        """
        Fits PCA on standardized returns.
        Includes safety clamps to prevent 1e307 explosions.
        
        METHODOLOGY:
        1. Normalize returns: Y = (R - mean) / std
        2. Fit PCA on normalized returns (NOT correlation matrix directly)
        3. Calculate eigenportfolio weights: Q = v / sigma
        """
        # 1. Sanitize Data
        clean_df = returns_df.replace([np.inf, -np.inf], np.nan).fillna(0)

        # 2. Normalize
        self.mean = clean_df.mean()
        self.std = clean_df.std()
        
        # --- FIX: ROBUST VOLATILITY HANDLING ---
        valid_vol_mask = self.std > 0.0005
        self.valid_tokens = self.std[valid_vol_mask].index.tolist()
        
        if len(self.valid_tokens) < self.n_components:
            # Fallback for insufficient tokens
            self.components = np.zeros((self.n_components, len(clean_df.columns)))
            self.Q = np.zeros_like(self.components)
            return self
        
        # Only use valid tokens
        clean_df = clean_df[self.valid_tokens]
        means_valid = self.mean[self.valid_tokens]
        stds_valid = self.std[self.valid_tokens]
        
        # Standardize: Y = (R - mean) / std
        Y = (clean_df - means_valid) / stds_valid
        Y = Y.fillna(0)
        
        # Drop rows with all zeros
        Y = Y.loc[(Y != 0).any(axis=1)]
        
        if len(Y) < self.n_components + 1:
            self.components = np.zeros((self.n_components, len(self.valid_tokens)))
            self.Q = np.zeros_like(self.components)
            return self
        
        # 3. FIT PCA ON NORMALIZED RETURNS (not correlation matrix)
        try:
            self.pca.fit(Y)
            self.components = self.pca.components_
            self.eigenvalues = self.pca.explained_variance_
        except:
            self.components = np.zeros((self.n_components, len(self.valid_tokens)))
            self.Q = np.zeros_like(self.components)
            return self

        # 4. Calculate Eigenportfolios: Q = v / sigma
        sigma_array = stds_valid.values.reshape(1, -1)
        raw_Q = self.components / sigma_array
        
        # --- OPTIONAL: L1 NORMALIZATION ---
        # Normalize so sum(|weights|) = 1 for each eigenportfolio
        gross_leverage = np.sum(np.abs(raw_Q), axis=1, keepdims=True)
        gross_leverage[gross_leverage == 0] = 1.0
        self.Q = raw_Q / gross_leverage
        
        return self

    def get_factor_returns(self, returns_vector):
        """
        Calculates Factor Returns: F_j = Sum(Q_i * R_i)
        
        Args:
            returns_vector: Can be 1D (single time period) or 2D (multiple periods)
        
        Returns:
            Factor returns (n_components,) or (n_periods, n_components)
        """
        if self.Q is None: 
            return np.zeros(self.n_components)
        
        r_clean = np.nan_to_num(returns_vector, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Handle both 1D and 2D inputs
        if r_clean.ndim == 1:
            return np.dot(r_clean, self.Q.T)
        else:
            return np.dot(r_clean, self.Q.T)


class OUProcess:
    """
    Ornstein-Uhlenbeck Process Estimator
    
    100% COMPLETE: Includes mean centering as per Appendix A
    """
    def __init__(self):
        self.kappa = 0      # Mean reversion speed
        self.m = 0          # Long-term mean (raw)
        self.m_centered = 0 # Centered mean (for s-score calculation)
        self.sigma = 0      # Volatility
        self.sigma_eq = 0   # Equilibrium std deviation
        self.a = 0          # AR(1) intercept
        self.b = 0          # AR(1) coefficient

    def fit(self, cum_residuals):
        """
        Fit OU process to cumulative residuals using Appendix A method.
        
        Steps:
        1. AR(1) regression: X_{l+1} = a + b*X_l + eta
        2. Convert to OU parameters using delta_t = 1/8760
        
        Args:
            cum_residuals: Cumulative sum of residuals
        """
        cum_residuals = np.nan_to_num(cum_residuals, nan=0.0, posinf=0.0, neginf=0.0)
        
        if len(cum_residuals) < 6:
            return self
        
        X_l = cum_residuals[:-1]
        X_next = cum_residuals[1:]
        
        if len(X_l) < 5 or np.std(cum_residuals) < 1e-10:
            return self
            
        try:
            # AR(1) regression
            model = LinearRegression().fit(X_l.reshape(-1, 1), X_next)
            self.b = model.coef_[0]
            self.a = model.intercept_
            
            # Validate mean reversion (0 < b < 1)
            if self.b <= 0.01 or self.b >= 0.999:
                self.sigma_eq = 0
                return self
            
            # Residuals of AR(1)
            eta = X_next - model.predict(X_l.reshape(-1, 1))
            sigma_eta_sq = np.var(eta, ddof=1)
            
            if sigma_eta_sq <= 0:
                self.sigma_eq = 0
                return self
            
            # Calculate KAPPA (Appendix A, Equation A1)
            self.kappa = -np.log(self.b) / config.DT
            
            # Long-term mean (RAW - not yet centered)
            self.m = self.a / (1 - self.b)
            
            # Volatility sigma
            denominator = 1 - self.b**2
            if abs(denominator) < 1e-10:
                self.sigma_eq = 0
                return self
                
            sigma_sq = sigma_eta_sq * 2 * self.kappa / denominator
            
            if sigma_sq <= 0:
                self.sigma_eq = 0
                return self
                
            self.sigma = np.sqrt(sigma_sq)
            
            # Equilibrium std deviation
            self.sigma_eq = np.sqrt(sigma_eta_sq / (1 - self.b**2))
            
        except Exception as e:
            self.sigma_eq = 0
            
        return self

    def apply_mean_centering(self, all_means):
        """
        Apply mean centering as per Appendix A.
        
        "We found that centred means work better, so we set
         m' = m - <m>, where angle brackets denote averaging
         over different stocks."
        
        Args:
            all_means: List or array of m values from all tokens
        
        Returns:
            self (for method chaining)
        """
        if len(all_means) > 0:
            mean_of_means = np.mean(all_means)
            self.m_centered = self.m - mean_of_means
        else:
            self.m_centered = self.m
            
        return self

    def calculate_s_score(self, X_current, use_centered=True):
        """
        Calculate s-score from current cumulative residual.
        
        Formula (with centering):
            s = (X - m_centered) / sigma_eq
            where m_centered = m - <m>
        
        Formula (without centering):
            s = (X - m) / sigma_eq
        
        Args:
            X_current: Current cumulative residual value X(t)
            use_centered: Whether to use centered mean (default True)
        
        Returns:
            S-score (clipped to [-5, 5])
        """
        if self.sigma_eq <= 1e-6:
            return 0.0
        
        # Choose centered or raw mean
        mean_to_use = self.m_centered if use_centered else self.m
        
        s = (X_current - mean_to_use) / self.sigma_eq
        
        # Clip to prevent extreme values
        return np.clip(s, -5, 5)