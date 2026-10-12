import polars as pl

class RegimeRiskManager:
    def __init__(self, crash_prob_threshold: float = 0.65):
        """
        Initializes the execution gates.
        Args:
            crash_prob_threshold: The probability limit of entering State 4 before 
                                  triggering an emergency intraday kill-switch.
        """
        self.crash_threshold = crash_prob_threshold

    def apply_execution_weights(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Maps the 5 HMM regimes to capital allocation weights for different trading horizons.
        Weight = 1.0 (Full Size), Weight = 0.5 (Half Size), Weight = 0.0 (Kill-Switch).
        """
        return df.with_columns([
            
            # 1. Intraday Multiplier (Focuses on flash-crash prevention)
            pl.when(pl.col("Prob_Crash") >= self.crash_threshold).then(0.0)  # Emergency Kill-Switch
            .when(pl.col("Regime") == 3).then(0.5)                           # High-Vol Chop: Cut size 50%
            .when(pl.col("Regime") == 2).then(1.0)                           # Bear Trend: Full size (Shorts enabled)
            .otherwise(1.0)
            .alias("Intraday_Weight"),

            # 2. Swing Multiplier (2-3 Weeks, focuses on trend stability)
            pl.when(pl.col("Regime") == 4).then(0.0)                         # Panic Crash: No overnight holds
            .when(pl.col("Regime") == 3).then(0.0)                           # High-Vol Chop: No multi-day breakouts
            .when(pl.col("Regime") == 0).then(0.5)                           # Low-Vol Sideways: Half-size mean reversion
            .otherwise(1.0)                                                  # Bull/Bear Trends: Full allocation
            .alias("Swing_Weight"),

            # 3. Factor Multiplier (3-6 Months, focuses on macro regimes)
            pl.when(pl.col("Regime") == 4).then(0.0)                         # Panic Crash: Move factor books to cash/bonds
            .otherwise(1.0)                                                  # Otherwise maintain quarterly allocations
            .alias("Factor_Weight"),
            
            # 4. Directional Bias Flag (1 = Long Only, -1 = Short Only, 0 = Bi-Directional)
            pl.when(pl.col("Regime") == 1).then(1)                           # Bull Trend
            .when(pl.col("Regime") == 2).then(-1)                            # Orderly Bear Trend
            .when(pl.col("Regime") == 4).then(-1)                            # Panic Crash
            .otherwise(0)                                                    # Chop / Sideways
            .alias("Directional_Bias")
        ])

if __name__ == "__main__":
    # Load the regime classifications from the HMM output
    input_path = "data/processed/strategy_inputs.parquet"
    output_path = "data/processed/execution_signals.parquet"
    
    try:
        df_regimes = pl.read_parquet(input_path)
    except FileNotFoundError:
        print(f"Error: {input_path} not found. Run hmm_engine.py first.")
        exit(1)

    risk_manager = RegimeRiskManager(crash_prob_threshold=0.65)
    
    print("Applying Regime-Aware Risk Gates...")
    df_signals = risk_manager.apply_execution_weights(df_regimes)
    
    print("Risk mapping complete. Sample outputs:")
    print(df_signals.select([
        "Datetime_1m", "Regime", "Prob_Crash", 
        "Intraday_Weight", "Swing_Weight", "Directional_Bias"
    ]).tail(10))
    
    # Save the final execution matrix for the backtester
    df_signals.write_parquet(output_path)