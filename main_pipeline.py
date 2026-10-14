import os
import sys
import time

# Ensure src modules can be imported
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.data.resample_options import resample_options
from src.data.resample_futures import resample_futures
from src.data.prepare_spot import prepare_spot_index
from src.features.builder import build_final_feature_matrix
from src.models.kalman_filter import MicrostructureKalmanFilter
from src.models.hmm_engine import RegimeHMM
from src.strategy.risk_gates import RegimeRiskManager
from src.strategy.backtester import RegimeBacktester, PerformanceMetricsEngine

def run_pipeline():
    start_time = time.time()
    print("\n" + "="*50)
    print(" NIFTY 50 MARKET REGIME DETECTION PIPELINE ")
    print("="*50 + "\n")

    # 1. Ensure Directories Exist
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("data/models", exist_ok=True)

    # File Paths
    raw_options = "D:\\Market_Regime_Detection\\data\\raw\\options\\nifty_monthly_atm_1sec_2024_2026.parquet"
    raw_futures = "D:\\Market_Regime_Detection\\data\\raw\\futures\\nifty_Futures_2024-2026.parquet"
    raw_spot = "D:\\Market_Regime_Detection\\data\\raw\\spot\\NIFTY50_Spot_1min_20240101_20260912.parquet"

    proc_options = "data/processed/options_1m.parquet"
    proc_futures = "data/processed/futures_1m.parquet"
    proc_spot = "data/processed/spot_1m.parquet"

    obs_matrix_path = "data/processed/hmm_observation_matrix.parquet"
    kalman_path = "data/processed/final_hmm_inputs.parquet"
    regime_path = "data/processed/strategy_inputs.parquet"
    signals_path = "data/processed/execution_signals.parquet"
    backtest_path = "data/processed/backtest_results.parquet"

    # Step 1: Data Resampling & Synchronization
    print("[1/6] Processing and resampling raw datasets...")
    df_opt = resample_options(raw_options)
    df_opt.write_parquet(proc_options)

    df_fut = resample_futures(raw_futures)
    df_fut.write_parquet(proc_futures)

    df_spot = prepare_spot_index(raw_spot)
    df_spot.write_parquet(proc_spot)

    # Step 2: Feature Engineering
    print("[2/6] Building synchronized observation matrix (IHR, Stress, Basis)...")
    df_obs = build_final_feature_matrix(proc_options, proc_futures, proc_spot)
    df_obs.write_parquet(obs_matrix_path)

    # Step 3: Kalman Filtering
    print("[3/6] Extracting de-noised price drift via Kalman Filter...")
    kf = MicrostructureKalmanFilter(process_noise=1e-5, measurement_noise=1e-2, obi_impact=0.01)
    df_kalman = kf.extract_drift(df_obs)
    df_kalman.write_parquet(kalman_path)

    # Step 4: HMM Regime Classification
    print("[4/6] Training 5-State Gaussian HMM and predicting Viterbi path...")
    hmm = RegimeHMM(n_states=5)
    df_regimes = hmm.fit_predict(df_kalman)
    hmm.save_model("data/models/")
    df_regimes.write_parquet(regime_path)

    # Step 5: Regime-Aware Risk Management
    print("[5/6] Applying execution risk gates and kill-switches...")
    risk_mgr = RegimeRiskManager(crash_prob_threshold=0.65)
    df_signals = risk_mgr.apply_execution_weights(df_regimes)
    df_signals.write_parquet(signals_path)

    # Step 6: Backtesting & Tear Sheet Generation
    print("[6/6] Running vectorized backtest & generating performance report...\n")
    backtester = RegimeBacktester()
    results_df = backtester.run_backtest(df_signals)
    results_df.write_parquet(backtest_path)

    # Print Report
    metrics_engine = backtester.metrics_engine
    baseline_metrics = metrics_engine.generate_tearsheet(results_df, "Baseline_Return", "Executable_Signal")
    regime_metrics = metrics_engine.generate_tearsheet(results_df, "Regime_Gated_Return", "Executable_Signal")

    metrics_engine.print_tearsheet(baseline_metrics, title="BASELINE STRATEGY (UNFILTERED)")
    metrics_engine.print_tearsheet(regime_metrics, title="HMM REGIME-GATED STRATEGY")

    elapsed = time.time() - start_time
    print(f"Pipeline executed successfully in {elapsed:.2f} seconds.\n")

if __name__ == "__main__":
    run_pipeline()