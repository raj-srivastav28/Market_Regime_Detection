import polars as pl

def prepare_spot_index(input_path: str) -> pl.DataFrame:
    """
    Cleans and standardizes the 1-minute Spot Index dataset using lazy evaluation 
    to match the pipeline's exact joining requirements.
    """
    # 1. Start the lazy computation graph
    lazy_df = pl.scan_parquet(input_path)
    
    # 2. Standardize columns
    prepared_df = (
        lazy_df
        .with_columns(
            pl.col("Datetime").cast(pl.Datetime("us")).alias("Datetime_1m")
        )
        # Rename the 'Close' column to 'Spot_Close' so builder.py can find it
        .rename({"Close": "Spot_Close"})
        .select(["Datetime_1m", "Spot_Close"]) # Keep only what builder.py needs to save RAM
        .sort("Datetime_1m")
        .unique(subset=["Datetime_1m"], keep="last")
    )
    
    # 3. Stream the execution to avoid RAM overload
    return prepared_df.collect(streaming=True)