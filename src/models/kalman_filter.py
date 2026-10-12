import numpy as np
import polars as pl
from filterpy.kalman import KalmanFilter    

class MicrostructureKalmanFilter:
    def __init__(self, process_noise=1e-5, measurement_noise=1e-2, obi_impact=0.05):
        """
        Initializes the 1D Kalman Filter with Order Imbalance as a control variable.
        
        Args:
            process_noise (Q): Variance of the true drift (should be very small).
            measurement_noise (R): Variance of the observed returns (should be high to filter noise).
            obi_impact (B): Initial estimate of how OBI drives subsequent spot returns.
        """
        # 1-Dimensional State (Drift) and 1-Dimensional Observation (Spot Return)
        self.kf = KalmanFilter(dim_x=1, dim_z=1, dim_u=1)
        
        # Initial State (Start assuming 0 drift)
        self.kf.x = np.array([[0.0]])
        
        # State Transition Matrix (F = 1, Random Walk)
        self.kf.F = np.array([[1.0]])
        
        # Observation Matrix (H = 1, We observe the noisy drift)
        self.kf.H = np.array([[1.0]])
        
        # Control Input Matrix (B = How much OBI affects drift)
        self.kf.B = np.array([[obi_impact]])
        
        # Covariance Matrices
        self.kf.P *= 1.0                # Initial estimation error covariance
        self.kf.Q = np.array([[process_noise]])     # Q: Trust in the model
        self.kf.R = np.array([[measurement_noise]]) # R: Trust in the measurements

    def extract_drift(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Passes the Spot Returns and Order Imbalance through the filter 
        to extract the latent drift (mu_hat).
        """
        returns = df["Spot_Return"].to_numpy()
        obi = df["Order_Imbalance"].to_numpy()
        
        n = len(returns)
        drift_estimates = np.zeros(n)
        
        for t in range(n):
            z = returns[t]
            u = obi[t]
            
            # 1. Predict the next state using the transition equation and OBI
            self.kf.predict(u=u)
            
            # 2. Update the state using the observed spot return
            # (Skip update on the first row if return is NaN)
            if not np.isnan(z):
                self.kf.update(z)
                
            # Store the smoothed latent state
            drift_estimates[t] = self.kf.x[0, 0]
            
        # Append the de-noised drift back to the dataframe
        return df.with_columns(
            pl.Series("Kalman_Drift", drift_estimates)
        )

if __name__ == "__main__":
    # Load the synchronized observation matrix from Phase 2
    df_obs = pl.read_parquet("data/processed/hmm_observation_matrix.parquet")
    
    # Initialize and run the filter
    kf_model = MicrostructureKalmanFilter(
        process_noise=1e-5, 
        measurement_noise=1e-2, 
        obi_impact=0.01
    )
    
    print("Filtering high-frequency execution noise...")
    df_filtered = kf_model.extract_drift(df_obs)
    
    print("Latent drift extraction complete.")
    print(df_filtered.select(["Datetime_1m", "Spot_Return", "Kalman_Drift", "Order_Imbalance"]).head(10))
    
    # Save the final matrix ready for HMM clustering
    df_filtered.write_parquet("data/processed/final_hmm_inputs.parquet")