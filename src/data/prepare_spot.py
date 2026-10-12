import polars as pl

def prepare_spot_index(parquet_path: str) -> pl.DataFrame:
    """
    Lazily loads 1-minute Spot Parquet data, standardizes the 'timestamp' column, 
    and filters for active Indian trading hours (09:15 to 15:30 IST).
    """
    lazy_spot = pl.scan_parquet(parquet_path)
    
    # Handle timestamp whether stored as string or native Datetime
    prepared_df = (
        lazy_spot
        .with_columns([
            # If timestamp is already a Datetime, dt.truncate ensures 1m alignment.
            # If stored as string/int, cast appropriately:
            pl.col("timestamp")
            .cast(pl.Datetime)
            .dt.truncate("1m")
            .alias("Datetime_1m")
        ])
        # Filter strictly for NSE active trading hours
        .filter(
            (pl.col("Datetime_1m").dt.time() >= pl.time(9, 15)) &
            (pl.col("Datetime_1m").dt.time() <= pl.time(15, 30))
        )
        # Standardize column naming for the builder join
        .select([
            "Datetime_1m", 
            pl.col("Close").alias("Spot_Close")
        ])
        .sort("Datetime_1m")
    )
    
    return prepared_df.collect()

if __name__ == "__main__":
    spot_input_path = "data\\raw\\spot\\NIFTY50_Spot_1min_20240101_20260912.parquet"
    spot_output_path = "data\\processed\\spot_1m.parquet"
    
    df_spot = prepare_spot_index(spot_input_path)
    print(f"Processed Spot Data Shape: {df_spot.shape}")
    print(df_spot.head())
    
    df_spot.write_parquet(spot_output_path)