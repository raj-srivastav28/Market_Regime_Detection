import polars as pl
import polars.selectors as cs

def resample_options(parquet_path: str) -> pl.DataFrame:
    """
    Downsamples 1-sec wide-format options to 1-minute closing quotes.
    """
    lazy_df = pl.scan_parquet(parquet_path)
    
    resampled_df = (
        lazy_df
        # Truncate to 1-minute grid
        .with_columns([
            pl.col("Datetime").cast(pl.Datetime("us")).dt.truncate("1m").alias("Datetime_1m")
        ])
        # Group by the 1-minute anchor
        .group_by("Datetime_1m")
        .agg([
            pl.col("ATM_Strike").last().alias("ATM_Strike"),
            # Dynamically grab all Call and Put columns and take the last quote of the minute
            cs.contains("CE_").last(),
            cs.contains("PE_").last()
        ])
        .sort("Datetime_1m")
    )
    
    return resampled_df.collect()

if __name__ == "__main__":
    df_options = resample_options("data\\raw\\options\\nifty_monthly_atm_1sec_2024_2026.parquet")
    df_options.write_parquet("data\\processed\\options_1m.parquet")