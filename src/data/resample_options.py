import polars as pl

def resample_options(input_path: str) -> pl.DataFrame:
    # 1. Start the lazy computation graph
    lazy_df = pl.scan_parquet(input_path)
    
    # 2. Type-cast and explicitly tell Polars the data is already sorted
    lazy_df = lazy_df.with_columns(
        pl.col("Datetime").cast(pl.Datetime("us")).alias("Datetime_1m").set_sorted()
    )
    
    # 3. Resample without forcing a full RAM sort
    resampled_df = (
        lazy_df
        .group_by_dynamic("Datetime_1m", every="1m")
        .agg(
            pl.all().exclude("Datetime").last()
        )
    )
    
    # 4. Stream the execution
    return resampled_df.collect(streaming=True)