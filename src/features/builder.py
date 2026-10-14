import polars as pl
import sys
import os

# Ensure the src module can be found if running from root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.features.options_proxies import calculate_option_proxies
from src.features.futures_metrics import calculate_futures_basis

def build_final_feature_matrix(options_path: str, futures_path: str, spot_path: str) -> pl.DataFrame:
    """
    Synchronizes datasets and orchestrates feature engineering using Lazy Evaluation 
    to prevent memory allocation (OOM) crashes.
    """
    # 1. Load datasets using scan_parquet (LAZY EVALUATION) instead of read_parquet
    df_options = (
        pl.scan_parquet(options_path)
        .with_columns(pl.col("Datetime_1m").cast(pl.Datetime("us")))
        .unique(subset=["Datetime_1m"], keep="last")
    )
    
    df_futures = (
        pl.scan_parquet(futures_path)
        .with_columns(pl.col("Datetime_1m").cast(pl.Datetime("us")))
        .unique(subset=["Datetime_1m"], keep="last")
    )
    
    df_spot = (
        pl.scan_parquet(spot_path)
        .with_columns(pl.col("Datetime_1m").cast(pl.Datetime("us")))
        .unique(subset=["Datetime_1m"], keep="last")
    )

    # 2. Lazy inner join across all three datasets on Datetime_1m
    # Polars will optimize this out-of-core and not flood your RAM.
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

    # 5. Clean up, select final columns, and execute the computation graph
    observation_matrix_lazy = (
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
    
    # CRITICAL FIX: Trigger the execution using the streaming engine. 
    # This processes the data in batches, completely eliminating memory allocation errors.
    return observation_matrix_lazy.collect(streaming=True)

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