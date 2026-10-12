import os
import joblib
import numpy as np
import polars as pl
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

class RegimeHMM:
    def __init__(self, n_states: int = 5, covariance_type: str = "full", random_state: int = 42):
        """
        Initializes the Gaussian HMM engine.
        covariance_type="full" allows features to be correlated (e.g., IHR and Dealer Stress).
        """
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
            "Kalman_Drift", 
            "IHR", 
            "Dealer_Stress_OTM", 
            "Straddle_Cost_Pct", 
            "Order_Imbalance", 
            "Basis_Velocity"
        ]

    def fit_predict(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Scales the observation matrix, trains the HMM, predicts the Viterbi path, 
        and re-maps state labels logically by risk profile.
        """
        # 1. Extract and scale features
        # HMMs are distance-based; scaling is mandatory to prevent IHR from dominating Kalman_Drift
        X_raw = df.select(self.feature_cols).to_numpy()
        X_scaled = self.scaler.fit_transform(X_raw)
        
        # 2. Train the HMM using the Baum-Welch algorithm
        print("Training 5-State Gaussian HMM (this may take a moment)...")
        self.model.fit(X_scaled)
        
        if not self.model.monitor_.converged:
            print("Warning: HMM did not converge within the iteration limit.")
            
        # 3. Predict the most likely sequence of hidden states (Viterbi Algorithm)
        hidden_states = self.model.predict(X_scaled)
        
        # 4. Resolve Label Switching (Order states by risk/volatility)
        # We calculate the mean Dealer Stress and IHR for each discovered state
        state_risk_scores = []
        for i in range(self.n_states):
            state_mask = (hidden_states == i)
            # Use the mean of scaled IHR and Dealer Stress as a composite risk score
            mean_stress = np.mean(X_scaled[state_mask, 1]) + np.mean(X_scaled[state_mask, 2])
            state_risk_scores.append((i, mean_stress))
            
        # Sort states from lowest stress (0) to highest stress (4)
        state_risk_scores.sort(key=lambda x: x[1])
        
        # Create a mapping dictionary: old_label -> new_ordered_label
        label_mapping = {old_label: new_label for new_label, (old_label, score) in enumerate(state_risk_scores)}
        
        # Apply the mapping to the predictions
        ordered_states = np.vectorize(label_mapping.get)(hidden_states)
        
        # 5. Append the ordered regime labels and probability matrix back to the dataframe
        state_probs = self.model.predict_proba(X_scaled)
        
        df_out = df.with_columns([
            pl.Series("Regime", ordered_states),
            pl.Series("Prob_Crash", state_probs[:, 4]), # Probability of State 4 specifically
        ])
        
        return df_out

    def save_model(self, model_dir: str = "data/models/"):
        """Saves the trained HMM and the feature scaler for live inference."""
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(self.model, os.path.join(model_dir, "hmm_model_5_state.pkl"))
        joblib.dump(self.scaler, os.path.join(model_dir, "hmm_scaler.pkl"))
        print(f"Model and Scaler saved to {model_dir}")

if __name__ == "__main__":
    # Load the output from the Kalman Filter step
    input_path = "data/processed/final_hmm_inputs.parquet"
    output_path = "data/processed/strategy_inputs.parquet"
    
    try:
        df_obs = pl.read_parquet(input_path)
    except FileNotFoundError:
        print(f"Error: {input_path} not found. Please run kalman_filter.py first.")
        exit(1)
        
    hmm_engine = RegimeHMM(n_states=5)
    
    # Fit the model and get the regime classifications
    df_regimes = hmm_engine.fit_predict(df_obs)
    
    # Save for the execution/backtesting phase
    hmm_engine.save_model()
    df_regimes.write_parquet(output_path)
    
    print("Regime classification complete. Sample output:")
    print(df_regimes.select(["Datetime_1m", "Spot_Close", "Regime", "Prob_Crash"]).tail(10))