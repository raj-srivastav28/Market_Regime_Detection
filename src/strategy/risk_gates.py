import polars as pl

class RegimeRiskManager:
    def __init__(self, lower_prob_bound: float = 0.45, upper_prob_bound: float = 0.95, persistence_mins: int = 3):
        """
        Initializes the execution gates with continuous decay and hysteresis.
        """
        self.lower_bound = lower_prob_bound
        self.upper_bound = upper_prob_bound
        self.persistence_mins = persistence_mins

    def apply_execution_weights(self, df: pl.DataFrame) -> pl.DataFrame:
        
        # Calculate continuous decay weight using Polars expressions
        # Formula: 1.0 - (Prob - Lower) / (Upper - Lower). Clipped between 0.0 and 1.0.
        decay_expression = (
            1.0 - (pl.col("Prob_Crash") - self.lower_bound) / (self.upper_bound - self.lower_bound)
        ).clip(lower_bound=0.0, upper_bound=1.0)

        return (
            df.with_columns([
                # Step A: Identify if we are in the Warning Zone
                (pl.col("Prob_Crash") >= self.lower_bound).cast(pl.Int32).alias("Is_Warning_Zone")
            ])
            .with_columns([
                # Step B: Persistence Check - Has it been in the warning zone for N consecutive minutes?
                pl.col("Is_Warning_Zone").rolling_sum(
                    window_size=self.persistence_mins, min_periods=1
                ).alias("Danger_Persistence")
            ])
            .with_columns([
                
                # 1. Intraday Multiplier (Continuous Scale)
                pl.when(pl.col("Danger_Persistence") == self.persistence_mins)
                .then(decay_expression)                                          # Smooth decay to Kill Switch
                .when(pl.col("Regime") == 3).then(0.5)                           # High-Vol Chop
                .otherwise(1.0)
                .alias("Intraday_Weight"),

                # 2. Swing Multiplier 
                pl.when(pl.col("Regime") == 4).then(0.0)                         
                .when(pl.col("Regime") == 3).then(0.0)                           
                .when(pl.col("Regime") == 0).then(0.5)                           
                .otherwise(1.0)                                                  
                .alias("Swing_Weight"),

                # 3. Factor Multiplier 
                pl.when(pl.col("Regime") == 4).then(0.0)                         
                .otherwise(1.0)                                                  
                .alias("Factor_Weight"),
                
                # 4. Directional Bias Flag 
                pl.when(pl.col("Regime") == 1).then(1)                           
                .when(pl.col("Regime") == 2).then(-1)                            
                .when(pl.col("Danger_Persistence") == self.persistence_mins).then(-1) # Block Longs during Crash phase 
                .otherwise(0)                                                    
                .alias("Directional_Bias")
            ])
            .drop(["Is_Warning_Zone", "Danger_Persistence", "Prob_Crash_Raw"]) # Cleanup temp columns
        )

if __name__ == "__main__":
    input_path = "data/processed/strategy_inputs.parquet"
    output_path = "data/processed/execution_signals.parquet"
    
    try:
        df_regimes = pl.read_parquet(input_path)
    except FileNotFoundError:
        print(f"Error: {input_path} not found.")
        exit(1)

    risk_manager = RegimeRiskManager(lower_prob_bound=0.45, upper_prob_bound=0.95, persistence_mins=3)
    
    print("Applying Continuous Regime-Aware Risk Gates...")
    df_signals = risk_manager.apply_execution_weights(df_regimes)
    
    print("Risk mapping complete. Sample outputs:")
    print(df_signals.select([
        "Datetime_1m", "Regime", "Prob_Crash", 
        "Intraday_Weight", "Swing_Weight", "Directional_Bias"
    ]).tail(10))
    
    df_signals.write_parquet(output_path)