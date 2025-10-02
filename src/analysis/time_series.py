import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging

from ..error_handling.exceptions import AnalysisError
from ..utils.logging import PerformanceLogger
from ..error_handling.exceptions import handle_analysis_exception

logger = logging.getLogger(__name__)


class TimeSeriesAnalyzer:
    """Comprehensive time series analysis and forecasting."""

    def __init__(self):
        self.time_series_models = {}
        self.analysis_history = []

    @handle_analysis_exception
    def prepare_time_series(
            self,
            df: pd.DataFrame,
            date_column: str,
            value_column: str,
            freq: str = 'D'
    ) -> pd.Series:
        """
        Prepare time series data for analysis.

        Args:
            df: Input DataFrame
            date_column: Name of date column
            value_column: Name of value column
            freq: Time series frequency

        Returns:
            Prepared time series
        """
        with PerformanceLogger("time series preparation", logger):
            # Create copy and ensure datetime
            ts_data = df[[date_column, value_column]].copy()
            ts_data[date_column] = pd.to_datetime(ts_data[date_column])

            # Set date as index and sort
            ts_data = ts_data.set_index(date_column).sort_index()

            # Resample to specified frequency
            ts_series = ts_data[value_column].resample(freq).mean()

            # Handle missing values
            ts_clean = ts_series.interpolate(method='linear').ffill().bfill()

            logger.info(f"Time series prepared: {len(ts_clean)} points, frequency {freq}")

            return ts_clean

    @handle_analysis_exception
    def decompose_time_series(
            self,
            ts: pd.Series,
            model: str = 'additive',
            period: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Decompose time series into trend, seasonal, and residual components.

        Args:
            ts: Time series data
            model: Decomposition model ('additive', 'multiplicative')
            period: Seasonal period (auto-detected if None)

        Returns:
            Dictionary with decomposition results
        """
        with PerformanceLogger("time series decomposition", logger):
            # Auto-detect period if not provided
            if period is None:
                if len(ts) > 365:
                    period = 365  # Yearly seasonality
                elif len(ts) > 30:
                    period = min(30, len(ts) // 2)  # Monthly seasonality
                else:
                    period = min(7, len(ts) // 2)  # Weekly seasonality

            # Perform decomposition
            decomposition = seasonal_decompose(ts, model=model, period=period)

            # Calculate decomposition metrics
            trend_strength = 1 - (np.var(decomposition.resid) / np.var(ts))
            seasonal_strength = 1 - (np.var(decomposition.resid) / np.var(decomposition.seasonal + decomposition.resid))

            results = {
                'observed': decomposition.observed,
                'trend': decomposition.trend,
                'seasonal': decomposition.seasonal,
                'residual': decomposition.resid,
                'model': model,
                'period': period,
                'metrics': {
                    'trend_strength': trend_strength,
                    'seasonal_strength': seasonal_strength,
                    'residual_variance': np.var(decomposition.resid)
                }
            }

            logger.info(f"Time series decomposition completed: period={period}, model={model}")

            return results

    @handle_analysis_exception
    def stationarity_tests(
            self,
            ts: pd.Series,
            max_lag: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Perform stationarity tests on time series.

        Args:
            ts: Time series data
            max_lag: Maximum lag for ADF test (None for automatic)

        Returns:
            Dictionary with stationarity test results
        """
        with PerformanceLogger("stationarity tests", logger):
            # Augmented Dickey-Fuller test
            adf_result = adfuller(ts, maxlag=max_lag)

            # KPSS test
            try:
                kpss_result = kpss(ts, nlags='auto')
            except:
                kpss_result = (np.nan, np.nan, np.nan, {'10%': np.nan, '5%': np.nan, '2.5%': np.nan, '1%': np.nan})

            # Summary
            is_stationary_adf = adf_result[1] <= 0.05
            is_stationary_kpss = kpss_result[1] > 0.05

            results = {
                'adf_test': {
                    'statistic': adf_result[0],
                    'p_value': adf_result[1],
                    'critical_values': adf_result[4],
                    'is_stationary': is_stationary_adf
                },
                'kpss_test': {
                    'statistic': kpss_result[0],
                    'p_value': kpss_result[1],
                    'critical_values': kpss_result[3],
                    'is_stationary': is_stationary_kpss
                },
                'overall_stationarity': is_stationary_adf and is_stationary_kpss,
                'recommendation': 'Stationary' if (is_stationary_adf and is_stationary_kpss) else 'Non-stationary'
            }

            logger.info(f"Stationarity tests: ADF p={adf_result[1]:.3f}, KPSS p={kpss_result[1]:.3f}")

            return results

    @handle_analysis_exception
    def autocorrelation_analysis(
            self,
            ts: pd.Series,
            nlags: int = 40
    ) -> Dict[str, Any]:
        """
        Analyze autocorrelation and partial autocorrelation.

        Args:
            ts: Time series data
            nlags: Number of lags to compute

        Returns:
            Dictionary with ACF and PACF results
        """
        with PerformanceLogger("autocorrelation analysis", logger):
            # Calculate ACF and PACF
            acf_values, acf_confint = acf(ts, nlags=nlags, alpha=0.05, fft=True)
            pacf_values, pacf_confint = pacf(ts, nlags=nlags, alpha=0.05)

            # Identify significant lags
            significant_acf_lags = [i for i in range(1, nlags + 1) if abs(acf_values[i]) > 1.96 / np.sqrt(len(ts))]
            significant_pacf_lags = [i for i in range(1, nlags + 1) if abs(pacf_values[i]) > 1.96 / np.sqrt(len(ts))]

            results = {
                'acf': {
                    'values': acf_values,
                    'confidence_intervals': acf_confint,
                    'significant_lags': significant_acf_lags
                },
                'pacf': {
                    'values': pacf_values,
                    'confidence_intervals': pacf_confint,
                    'significant_lags': significant_pacf_lags
                },
                'nlags': nlags,
                'interpretation': self._interpret_acf_pacf(significant_acf_lags, significant_pacf_lags)
            }

            logger.info(f"Autocorrelation analysis: {len(significant_acf_lags)} significant ACF lags")

            return results

    def _interpret_acf_pacf(
            self,
            significant_acf_lags: List[int],
            significant_pacf_lags: List[int]
    ) -> str:
        """Interpret ACF and PACF patterns for ARIMA model identification."""
        if not significant_acf_lags and not significant_pacf_lags:
            return "No significant autocorrelation - may be white noise"

        # Check for seasonal patterns
        seasonal_lags = [lag for lag in significant_acf_lags if lag in [7, 12, 24, 365]]

        if seasonal_lags:
            return f"Seasonal pattern detected at lags {seasonal_lags}"

        # AR signature: PACF cuts off, ACF tails off
        if len(significant_pacf_lags) <= 2 and len(significant_acf_lags) > 2:
            return "AR signature: Consider AR model"

        # MA signature: ACF cuts off, PACF tails off
        if len(significant_acf_lags) <= 2 and len(significant_pacf_lags) > 2:
            return "MA signature: Consider MA model"

        # ARMA signature: Both tail off
        if significant_acf_lags and significant_pacf_lags:
            return "ARMA signature: Consider ARMA model"

        return "Mixed patterns - further analysis needed"

    @handle_analysis_exception
    def arima_forecasting(
            self,
            ts: pd.Series,
            order: Tuple[int, int, int] = (1, 0, 0),
            forecast_steps: int = 10,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Perform ARIMA forecasting.

        Args:
            ts: Time series data
            order: ARIMA order (p, d, q)
            forecast_steps: Number of steps to forecast
            **kwargs: Additional ARIMA parameters

        Returns:
            Dictionary with ARIMA results
        """
        with PerformanceLogger("ARIMA forecasting", logger):
            # Fit ARIMA model
            model = ARIMA(ts, order=order, **kwargs)
            fitted_model = model.fit()

            # Generate forecasts
            forecast = fitted_model.get_forecast(steps=forecast_steps)
            forecast_mean = forecast.predicted_mean
            forecast_conf_int = forecast.conf_int()

            # Model diagnostics
            residuals = fitted_model.resid
            aic = fitted_model.aic
            bic = fitted_model.bic

            # Calculate forecast metrics on training data
            fitted_values = fitted_model.fittedvalues
            train_rmse = np.sqrt(mean_squared_error(ts.iloc[len(fitted_values):], fitted_values))
            train_mae = mean_absolute_error(ts.iloc[len(fitted_values):], fitted_values)

            results = {
                'model': 'ARIMA',
                'order': order,
                'fitted_model': fitted_model,
                'forecast': forecast_mean,
                'confidence_intervals': forecast_conf_int,
                'residuals': residuals,
                'fitted_values': fitted_values,
                'metrics': {
                    'aic': aic,
                    'bic': bic,
                    'train_rmse': train_rmse,
                    'train_mae': train_mae
                },
                'summary': fitted_model.summary()
            }

            # Store model
            model_key = f"ARIMA{order}_forecast"
            self.time_series_models[model_key] = fitted_model

            logger.info(f"ARIMA{order} forecasting completed: AIC={aic:.2f}, BIC={bic:.2f}")

            return results

    @handle_analysis_exception
    def exponential_smoothing(
            self,
            ts: pd.Series,
            trend: Optional[str] = None,
            seasonal: Optional[str] = None,
            seasonal_periods: Optional[int] = None,
            forecast_steps: int = 10,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Perform exponential smoothing forecasting.

        Args:
            ts: Time series data
            trend: Trend component ('add', 'mul', None)
            seasonal: Seasonal component ('add', 'mul', None)
            seasonal_periods: Seasonal periods
            forecast_steps: Number of steps to forecast
            **kwargs: Additional parameters

        Returns:
            Dictionary with exponential smoothing results
        """
        with PerformanceLogger("exponential smoothing", logger):
            # Fit Holt-Winters model
            model = ExponentialSmoothing(
                ts,
                trend=trend,
                seasonal=seasonal,
                seasonal_periods=seasonal_periods,
                **kwargs
            )
            fitted_model = model.fit()

            # Generate forecasts
            forecast = fitted_model.forecast(forecast_steps)

            # Model diagnostics
            fitted_values = fitted_model.fittedvalues
            residuals = ts - fitted_values
            aic = fitted_model.aic
            bic = fitted_model.bic

            # Calculate metrics
            train_rmse = np.sqrt(mean_squared_error(ts, fitted_values))
            train_mae = mean_absolute_error(ts, fitted_values)

            results = {
                'model': 'ExponentialSmoothing',
                'trend': trend,
                'seasonal': seasonal,
                'seasonal_periods': seasonal_periods,
                'fitted_model': fitted_model,
                'forecast': forecast,
                'fitted_values': fitted_values,
                'residuals': residuals,
                'metrics': {
                    'aic': aic,
                    'bic': bic,
                    'train_rmse': train_rmse,
                    'train_mae': train_mae,
                    'smoothing_level': fitted_model.params['smoothing_level'],
                    'smoothing_trend': fitted_model.params.get('smoothing_trend', np.nan),
                    'smoothing_seasonal': fitted_model.params.get('smoothing_seasonal', np.nan)
                }
            }

            logger.info(f"Exponential smoothing completed: AIC={aic:.2f}")

            return results

    @handle_analysis_exception
    def time_series_cross_validation(
            self,
            ts: pd.Series,
            model_type: str = 'arima',
            order: Tuple[int, int, int] = (1, 0, 0),
            n_splits: int = 5,
            test_size: float = 0.2
    ) -> Dict[str, Any]:
        """
        Perform time series cross-validation.

        Args:
            ts: Time series data
            model_type: Type of model ('arima', 'ets')
            order: ARIMA order (if applicable)
            n_splits: Number of cross-validation splits
            test_size: Proportion of data for testing

        Returns:
            Dictionary with cross-validation results
        """
        with PerformanceLogger("time series cross-validation", logger):
            cv_metrics = []

            # Create time series splits
            n_test = int(len(ts) * test_size)

            for i in range(n_splits):
                try:
                    # Create train-test split
                    train_end = len(ts) - n_test - i
                    test_start = train_end
                    test_end = test_start + n_test

                    if train_end <= 0 or test_end > len(ts):
                        continue

                    train_data = ts.iloc[:train_end]
                    test_data = ts.iloc[test_start:test_end]

                    # Fit model and forecast
                    if model_type == 'arima':
                        model = ARIMA(train_data, order=order)
                        fitted_model = model.fit()
                        forecast = fitted_model.forecast(steps=len(test_data))

                    elif model_type == 'ets':
                        model = ExponentialSmoothing(train_data)
                        fitted_model = model.fit()
                        forecast = fitted_model.forecast(len(test_data))

                    else:
                        continue

                    # Calculate metrics
                    rmse = np.sqrt(mean_squared_error(test_data, forecast))
                    mae = mean_absolute_error(test_data, forecast)
                    mape = np.mean(np.abs((test_data - forecast) / test_data)) * 100

                    cv_metrics.append({
                        'split': i + 1,
                        'train_size': len(train_data),
                        'test_size': len(test_data),
                        'rmse': rmse,
                        'mae': mae,
                        'mape': mape
                    })

                except Exception as e:
                    logger.warning(f"CV split {i + 1} failed: {str(e)}")
                    continue

            if not cv_metrics:
                raise AnalysisError("All cross-validation splits failed")

            cv_df = pd.DataFrame(cv_metrics)

            results = {
                'model_type': model_type,
                'cv_metrics': cv_df,
                'mean_rmse': cv_df['rmse'].mean(),
                'std_rmse': cv_df['rmse'].std(),
                'mean_mae': cv_df['mae'].mean(),
                'std_mae': cv_df['mae'].std(),
                'mean_mape': cv_df['mape'].mean(),
                'std_mape': cv_df['mape'].std()
            }

            logger.info(f"Time series CV completed: Mean RMSE={results['mean_rmse']:.3f}")

            return results