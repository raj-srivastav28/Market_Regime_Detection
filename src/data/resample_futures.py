import polars as pl

def resample_futures(parquet_path: str) -> pl.DataFrame:
    """
    Downsamples nanosecond futures to 1-minute bars and calculates Order Imbalance.
    """
    lazy_df = pl.scan_parquet(parquet_path)
    
    resampled_df = (
        lazy_df
        .with_columns([
            pl.col("Datetime").cast(pl.Datetime("ns")).dt.truncate("1m").alias("Datetime_1m"),
            ((pl.col("BuyPrice") + pl.col("SellPrice")) / 2.0).alias("MidPrice")
        ])
        .group_by("Datetime_1m")
        .agg([
            pl.col("MidPrice").last().alias("Futures_Close"),
            pl.col("BuyQty").sum().alias("Total_BuyQty"),
            pl.col("SellQty").sum().alias("Total_SellQty")
        ])
        # Calculate Order Imbalance for the minute
        .with_columns([
            ((pl.col("Total_BuyQty") - pl.col("Total_SellQty")) / 
             (pl.col("Total_BuyQty") + pl.col("Total_SellQty") + 1e-9)).alias("Order_Imbalance")
        ])
        .sort("Datetime_1m")
    )
    
    return resampled_df.collect()

if __name__ == "__main__":
    df_futures = resample_futures("data\\raw\\futures\\nifty_Futures_2024-2026.parquet")
    df_futures.write_parquet("data\\processed\\futures_1m.parquet")