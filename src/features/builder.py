import polars as pl
import sys
import os

# Ensure the src module can be found if running from root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.features.options_proxies import calculate_option_proxies
from src.features.futures_metrics import calculate_futures_basis

def build_final_feature_matrix(options_path: str, futures_path: str, spot_path: str) -> pl.DataFrame:
    """
    Synchronizes datasets and orchestrates feature engineering.
    """
    # 1. Load datasets and enforce unified datetime precision (microseconds)
    df_options = (
        pl.read_parquet(options_path)
        .with_columns(pl.col("Datetime_1m").cast(pl.Datetime("us")))
        .unique(subset=["Datetime_1m"], keep="last")
    )
    
    df_futures = (
        pl.read_parquet(futures_path)
        .with_columns(pl.col("Datetime_1m").cast(pl.Datetime("us")))
        .unique(subset=["Datetime_1m"], keep="last")
    )
    
    df_spot = (
        pl.read_parquet(spot_path)
        .with_columns(pl.col("Datetime_1m").cast(pl.Datetime("us")))
        .unique(subset=["Datetime_1m"], keep="last")
    )

    # 2. Inner join across all three datasets on Datetime_1m
    merged_df = (
        df_spot
        .join(df_futures, on="Datetime_1m", how="inner")
        .join(df_options, on="Datetime_1m", how="inner")
        .sort("Datetime_1m")
    )

    # 3. Calculate basic Spot Returns (needed for Kalman Filter)
    merged_df = merged_df.with_columns([
        (pl.col("Spot_Close") / pl.col("Spot_Close").shift(1) - 1.0).alias("Spot_Return")
    ])

    # 4. Apply Modular Feature Engineering
    features_df = calculate_option_proxies(merged_df)
    features_df = calculate_futures_basis(features_df)

    # 5. Clean up and select final columns for the State-Space Models
    observation_matrix = (
        features_df
        .drop_nulls() # Drops the first row which contains NaN from .diff() and .shift()
        .select([
            "Datetime_1m", 
            "Spot_Close", 
            "Spot_Return", 
            "IHR", 
            "Dealer_Stress_OTM", 
            "Straddle_Cost_Pct", 
            "Order_Imbalance", 
            "Basis_Velocity"
        ])
    )
    
    return observation_matrix

if __name__ == "__main__":
    options_file = "data/processed/options_1m.parquet"
    futures_file = "data/processed/futures_1m.parquet"
    spot_file = "data/processed/spot_1m.parquet"
    output_file = "data/processed/hmm_observation_matrix.parquet"

    print("Orchestrating feature engineering pipeline...")
    df_final = build_final_feature_matrix(options_file, futures_file, spot_file)
    
    print(f"Matrix built successfully. Shape: {df_final.shape}")
    print(df_final.head())
    
    df_final.write_parquet(output_file)