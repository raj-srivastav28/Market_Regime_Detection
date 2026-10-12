import polars as pl

def calculate_option_proxies(df: pl.DataFrame) -> pl.DataFrame:
    """
    Computes empirical derivatives proxies from synchronized Bid/Ask data.
    Assumes df already contains Spot_Close and relevant PE/CE columns.
    """
    # Cast necessary columns to Float64 to prevent integer division errors
    cols_to_cast = [
        "Spot_Close", "PE_Bid_M500", "PE_Ask_M500", 
        "CE_Bid_P500", "CE_Ask_P500", "CE_Ask_ATM", "PE_Ask_ATM"
    ]
    df = df.with_columns([pl.col(c).cast(pl.Float64) for c in cols_to_cast])

    return df.with_columns([
        # 1. Institutional Hedging Ratio (IHR)
        (
            ((pl.col("PE_Bid_M500") + pl.col("PE_Ask_M500")) / 2.0) / 
            ((pl.col("CE_Bid_P500") + pl.col("CE_Ask_P500")) / 2.0 + 1e-6) # 1e-6 prevents div by 0
        ).alias("IHR"),
        
        # 2. Dealer Stress Index (OTM Put Bid-Ask Spread)
        (
            (pl.col("PE_Ask_M500") - pl.col("PE_Bid_M500")) / 
            (pl.col("PE_Ask_M500") + 1e-6)
        ).alias("Dealer_Stress_OTM"),
        
        # 3. Straddle % Cost (VRP Proxy)
        (
            (pl.col("CE_Ask_ATM") + pl.col("PE_Ask_ATM")) / pl.col("Spot_Close")
        ).alias("Straddle_Cost_Pct")
    ])