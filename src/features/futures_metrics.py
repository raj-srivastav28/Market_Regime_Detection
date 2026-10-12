import polars as pl

def calculate_futures_basis(df: pl.DataFrame) -> pl.DataFrame:
    """
    Computes the Cash-Futures Basis and its minute-over-minute velocity.
    Assumes df contains Spot_Close and Futures_Close.
    """
    df = df.with_columns([
        pl.col("Futures_Close").cast(pl.Float64),
        pl.col("Spot_Close").cast(pl.Float64)
    ])

    return df.with_columns([
        # Calculate raw absolute basis
        (pl.col("Futures_Close") - pl.col("Spot_Close")).alias("Basis")
    ]).with_columns([
        # Calculate the momentum/velocity of the basis
        pl.col("Basis").diff().alias("Basis_Velocity")
    ])