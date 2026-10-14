import polars as pl

def resample_futures(input_path: str) -> pl.DataFrame:
    """
    Reads raw futures data and ensures it is properly resampled to 1-minute intervals,
    using lazy evaluation and streaming to prevent memory crashes.
    """
    # 1. Start the lazy computation graph
    lazy_df = pl.scan_parquet(input_path)
    
    # 2. Standardize Datetime
    lazy_df = lazy_df.with_columns(
        pl.col("Datetime").cast(pl.Datetime("us")).alias("Datetime_1m")
    )
    
    # 3. Resample to 1-minute bars
    # Adjust "Close" or "Volume" if your raw column names are slightly different
    resampled_df = (
        lazy_df
        .sort("Datetime_1m")
        .group_by_dynamic("Datetime_1m", every="1m")
        .agg([
            pl.col("Close").last().alias("Futures_Close"),
            # Uncomment or add other required futures columns here:
            # pl.col("Volume").sum().alias("Futures_Volume"),
            # pl.col("Open_Interest").last().alias("Futures_OI")
        ])
    )
    
    # 4. Stream the execution to avoid RAM overload
    return resampled_df.collect(streaming=True)