import os
import joblib
import numpy as np
import polars as pl
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

class RegimeHMM:
    def __init__(self, n_states: int = 5, covariance_type: str = "full", random_state: int = 42):
        self.n_states = n_states
        self.model = GaussianHMM(
            n_components=n_states, 
            covariance_type=covariance_type, 
            n_iter=1000, 
            random_state=random_state,
            tol=1e-4
        )
        self.scaler = StandardScaler()
        self.feature_cols = [
            "Kalman_Drift", "IHR", "Dealer_Stress_OTM", 
            "Straddle_Cost_Pct", "Order_Imbalance", "Basis_Velocity"
        ]

    def fit_predict(self, df: pl.DataFrame) -> pl.DataFrame:
        # 1. Extract and scale features
        X_raw = df.select(self.feature_cols).to_numpy()
        X_scaled = self.scaler.fit_transform(X_raw)
        
        # 2. Train the HMM
        print("Training 5-State Gaussian HMM (this may take a moment)...")
        self.model.fit(X_scaled)
        if not self.model.monitor_.converged:
            print("Warning: HMM did not converge within the iteration limit.")
            
        # 3. Predict states
        hidden_states = self.model.predict(X_scaled)
        state_probs = self.model.predict_proba(X_scaled)
        
        # 4. Resolve Label Switching
        state_risk_scores = []
        for i in range(self.n_states):
            state_mask = (hidden_states == i)
            # Use mean of scaled IHR (index 1) and Dealer Stress (index 2)
            mean_stress = np.mean(X_scaled[state_mask, 1]) + np.mean(X_scaled[state_mask, 2])
            state_risk_scores.append((i, mean_stress))
            
        state_risk_scores.sort(key=lambda x: x[1])
        
        # Mapping dict: old_label -> new_label
        label_mapping = {old: new for new, (old, score) in enumerate(state_risk_scores)}
        ordered_states = np.vectorize(label_mapping.get)(hidden_states)
        
        # CRITICAL FIX: Find which original column index actually corresponds to the new Crash State (4)
        original_crash_index = [old for old, new in label_mapping.items() if new == 4][0]
        raw_prob_crash = state_probs[:, original_crash_index]
        
        # 5. Append to Polars and apply EWMA smoothing to remove 1-minute jitter
        df_out = df.with_columns([
            pl.Series("Regime", ordered_states),
            pl.Series("Prob_Crash_Raw", raw_prob_crash)
        ]).with_columns([
            # Apply EWMA (alpha=0.2 gives a smooth decay over ~5 minutes)
            pl.col("Prob_Crash_Raw").ewm_mean(alpha=0.2, adjust=False).alias("Prob_Crash")
        ])
        
        return df_out

    def save_model(self, model_dir: str = "data/models/"):
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(self.model, os.path.join(model_dir, "hmm_model_5_state.pkl"))
        joblib.dump(self.scaler, os.path.join(model_dir, "hmm_scaler.pkl"))
        print(f"Model and Scaler saved to {model_dir}")

if __name__ == "__main__":
    input_path = "data/processed/final_hmm_inputs.parquet"
    output_path = "data/processed/strategy_inputs.parquet"
    
    try:
        df_obs = pl.read_parquet(input_path)
    except FileNotFoundError:
        print(f"Error: {input_path} not found.")
        exit(1)
        
    hmm_engine = RegimeHMM(n_states=5)
    df_regimes = hmm_engine.fit_predict(df_obs)
    hmm_engine.save_model()
    df_regimes.write_parquet(output_path)