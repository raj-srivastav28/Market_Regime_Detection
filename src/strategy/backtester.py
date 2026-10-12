import polars as pl
import numpy as np
import scipy.stats as stats
import pandas as pd

class PerformanceMetricsEngine:
    def __init__(self, initial_capital: float = 150000.0, risk_free_rate: float = 0.0):
        self.capital = initial_capital
        self.rf = risk_free_rate
        self.mins_per_day = 375
        self.days_per_year = 252
        
    def generate_tearsheet(self, df: pl.DataFrame, return_col: str, signal_col: str) -> dict:
        """
        Calculates all performance metrics shown in the reference tear sheet.
        Expects a Polars DataFrame with a Datetime column, a returns column, and a position signal column.
        """
        # Convert to numpy for faster vectorized math
        returns = df[return_col].fill_null(0).to_numpy()
        signals = df[signal_col].fill_null(0).to_numpy()
        datetimes = df["Datetime_1m"].to_numpy()
        
        # 1. Equity & Absolute PnL
        equity_curve = self.capital * np.cumprod(1 + returns)
        total_pnl = equity_curve[-1] - self.capital
        total_return_pct = (equity_curve[-1] / self.capital) - 1.0
        
        # 2. Drawdown Math
        running_max = np.maximum.accumulate(equity_curve)
        drawdowns = (equity_curve - running_max) / running_max
        max_dd = np.min(drawdowns)
        
        # Isolate active drawdown periods for Avg/Median DD
        active_dds = drawdowns[drawdowns < 0]
        avg_dd = np.mean(active_dds) if len(active_dds) > 0 else 0
        median_dd = np.median(active_dds) if len(active_dds) > 0 else 0
        
        # Ulcer Index: sqrt(mean(drawdown^2))
        ulcer_index = np.sqrt(np.mean(drawdowns**2)) * 100 
        
        # 3. Trade-Level Metrics (Vectorized Trade Extraction)
        # A trade occurs when the signal changes.
        signal_shifts = np.diff(signals, prepend=0)
        trade_indices = np.where(signal_shifts != 0)[0]
        
        trade_pnls_abs = []
        if len(trade_indices) > 1:
            for i in range(len(trade_indices) - 1):
                start_idx = trade_indices[i]
                end_idx = trade_indices[i+1]
                # PnL of this specific trade in absolute currency
                trade_ret = np.prod(1 + returns[start_idx:end_idx]) - 1
                trade_pnls_abs.append(equity_curve[start_idx] * trade_ret)
                
        trade_pnls = np.array(trade_pnls_abs)
        winning_trades = trade_pnls[trade_pnls > 0]
        losing_trades = trade_pnls[trade_pnls <= 0]
        
        total_trades = len(trade_pnls)
        wins = len(winning_trades)
        losses = len(losing_trades)
        win_rate = wins / total_trades if total_trades > 0 else 0
        
        avg_win = np.mean(winning_trades) if wins > 0 else 0
        avg_loss = np.mean(losing_trades) if losses > 0 else 0
        med_win = np.median(winning_trades) if wins > 0 else 0
        med_loss = np.median(losing_trades) if losses > 0 else 0
        
        max_win = np.max(winning_trades) if wins > 0 else 0
        max_loss = np.min(losing_trades) if losses > 0 else 0
        
        gross_profit = np.sum(winning_trades)
        gross_loss = np.abs(np.sum(losing_trades))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.inf
        expectancy = np.mean(trade_pnls) if total_trades > 0 else 0
        payoff_ratio = np.abs(avg_win / avg_loss) if avg_loss != 0 else np.inf

        # 4. Time-Aggregated Returns (Daily & Monthly)
        # Temporarily use pandas for rapid time-based resampling
        df_pd = pd.DataFrame({'ret': returns}, index=datetimes)
        daily_returns = df_pd['ret'].resample('D').apply(lambda x: np.prod(1+x)-1).dropna()
        daily_returns = daily_returns[daily_returns != 0] # Filter non-trading days
        
        # Fixed: Changed 'M' to 'ME' for compatibility with Pandas 2.2+
        monthly_returns = df_pd['ret'].resample('ME').apply(lambda x: np.prod(1+x)-1).dropna()
        
        avg_daily_ret = daily_returns.mean()
        med_daily_ret = daily_returns.median()
        avg_monthly_ret = monthly_returns.mean()
        med_monthly_ret = monthly_returns.median()
        
        # 5. Annualized Metrics & Risk-Adjusted Returns
        total_days = len(daily_returns)
        years = total_days / self.days_per_year if total_days > 0 else 1
        cagr = (equity_curve[-1] / self.capital) ** (1 / years) - 1
        
        ann_vol = daily_returns.std() * np.sqrt(self.days_per_year)
        sharpe = (cagr - self.rf) / ann_vol if ann_vol > 0 else 0
        
        downside_returns = daily_returns[daily_returns < 0]
        downside_dev = downside_returns.std() * np.sqrt(self.days_per_year)
        sortino = (cagr - self.rf) / downside_dev if downside_dev > 0 else 0
        calmar = cagr / np.abs(max_dd) if max_dd != 0 else 0
        
        # 6. Advanced Statistical Risk
        skewness = stats.skew(daily_returns)
        kurt = stats.kurtosis(daily_returns)
        
        var_95_pct = np.percentile(daily_returns, 5)
        var_95_abs = self.capital * var_95_pct
        cvar_95_pct = daily_returns[daily_returns <= var_95_pct].mean()
        cvar_95_abs = self.capital * cvar_95_pct
        
        # Omega Ratio (Threshold = 0)
        omega_gains = daily_returns[daily_returns > 0].sum()
        omega_losses = np.abs(daily_returns[daily_returns < 0].sum())
        omega_ratio = omega_gains / omega_losses if omega_losses > 0 else np.inf
        
        # Equity R^2 (Fitness to an ideal straight line)
        log_equity = np.log(equity_curve)
        x = np.arange(len(log_equity))
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, log_equity)
        equity_r2 = r_value ** 2

        # Format exactly as requested
        return {
            "Total P&L": f"₹{total_pnl:,.2f}",
            "Total Return": f"{total_return_pct*100:.2f}%",
            "CAGR": f"{cagr*100:.2f}%",
            "Ann. Vol": f"{ann_vol*100:.2f}%",
            "Sharpe": f"{sharpe:.2f}",
            "Sortino": f"{sortino:.2f}",
            "Calmar": f"{calmar:.2f}",
            "Total Trades": f"{total_trades}",
            "Winning Trades": f"{wins}",
            "Losing Trades": f"{losses}",
            "Average Win": f"₹{avg_win:,.2f}",
            "Average Loss": f"₹{avg_loss:,.2f}",
            "Median Profit": f"₹{med_win:,.2f}",
            "Median Loss": f"₹{med_loss:,.2f}",
            "Win Rate": f"{win_rate*100:.1f}%",
            "Avg Daily Ret": f"{avg_daily_ret*100:.3f}%",
            "Median Daily Ret": f"{med_daily_ret*100:.3f}%",
            "Avg Monthly Ret": f"{avg_monthly_ret*100:.2f}%",
            "Median Monthly Ret": f"{med_monthly_ret*100:.2f}%",
            "Skew": f"{skewness:.2f}",
            "Kurtosis": f"{kurt:.2f}",
            "VaR 95% (₹)": f"₹{var_95_abs:,.2f}",
            "CVaR 95% (₹)": f"₹{cvar_95_abs:,.2f}",
            "Omega Ratio": f"{omega_ratio:.2f}",
            "Max DD": f"{max_dd*100:.2f}%",
            "Avg DD": f"{avg_dd*100:.2f}%",
            "Median DD": f"{median_dd*100:.2f}%",
            "Ulcer Index": f"{ulcer_index:.2f}",
            "Profit Factor": f"{profit_factor:.2f}",
            "Expectancy": f"₹{expectancy:,.2f}",
            "Payoff Ratio": f"{payoff_ratio:.2f}",
            "Max Win": f"₹{max_win:,.2f}",
            "Max Loss": f"₹{max_loss:,.2f}",
            "Equity R^2": f"{equity_r2:.3f}",
            "Peak Margin": f"₹{self.capital:,.0f}"
        }

    def print_tearsheet(self, metrics: dict, title: str = "PERFORMANCE METRICS"):
        print("\n" + "="*45)
        print(f"{title:^45}")
        print("="*45)
        for key, value in metrics.items():
            print(f"{key:<22}: {value}")
        print("="*45 + "\n")


class RegimeBacktester:
    def __init__(self):
        self.metrics_engine = PerformanceMetricsEngine(initial_capital=150000)

    def run_backtest(self, df: pl.DataFrame) -> pl.DataFrame:
        
        df = df.with_columns([
            pl.when(pl.col("Spot_Return") > 0).then(1)
            .when(pl.col("Spot_Return") < 0).then(-1)
            .otherwise(0)
            .alias("Naive_Signal")
        ])

        df = df.with_columns([
            pl.col("Naive_Signal").shift(1).alias("Executable_Signal"),
            pl.col("Directional_Bias").shift(1).alias("Executable_Bias"),
            pl.col("Intraday_Weight").shift(1).alias("Executable_Weight")
        ]).drop_nulls()

        df = df.with_columns([
            (pl.col("Executable_Signal") * pl.col("Spot_Return")).alias("Baseline_Return"),
            (
                pl.col("Executable_Signal") * 
                pl.col("Executable_Weight") * 
                pl.col("Spot_Return")
            ).alias("Regime_Gated_Return")
        ])
        return df

if __name__ == "__main__":
    try:
        df_signals = pl.read_parquet("data/processed/execution_signals.parquet")
    except FileNotFoundError:
        print("Error: execution_signals.parquet not found.")
        exit(1)

    backtester = RegimeBacktester()
    results_df = backtester.run_backtest(df_signals)
    
    engine = backtester.metrics_engine
    
    # Generate and print reports exactly matching the requested format
    baseline_metrics = engine.generate_tearsheet(results_df, "Baseline_Return", "Executable_Signal")
    regime_metrics = engine.generate_tearsheet(results_df, "Regime_Gated_Return", "Executable_Signal")
    
    engine.print_tearsheet(baseline_metrics, title="BASELINE STRATEGY")
    engine.print_tearsheet(regime_metrics, title="HMM GATED STRATEGY")
    
    results_df.write_parquet("data/processed/backtest_results.parquet")