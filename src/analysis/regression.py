import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import statsmodels.api as sm
from scipy import stats
import logging

from ..error_handling.exceptions import AnalysisError
from ..utils.logging import PerformanceLogger
from ..error_handling.exceptions import handle_analysis_exception

logger = logging.getLogger(__name__)


class RegressionAnalyzer:
    """Comprehensive regression analysis with multiple algorithms."""

    def __init__(self):
        self.regression_models = {}
        self.analysis_history = []

    @handle_analysis_exception
    def linear_regression(
            self,
            df: pd.DataFrame,
            dependent_var: str,
            independent_vars: List[str],
            method: str = 'ols',
            **kwargs
    ) -> Dict[str, Any]:
        """
        Perform linear regression analysis.

        Args:
            df: Input DataFrame
            dependent_var: Dependent variable
            independent_vars: Independent variables
            method: Regression method ('ols', 'ridge', 'lasso', 'elasticnet')
            **kwargs: Additional parameters for regression

        Returns:
            Dictionary with regression results
        """
        with PerformanceLogger(f"{method} linear regression", logger):
            # Prepare data
            regression_data = df[[dependent_var] + independent_vars].dropna()
            X = regression_data[independent_vars]
            y = regression_data[dependent_var]

            if len(regression_data) < len(independent_vars) + 1:
                raise AnalysisError("Insufficient data for regression")

            if method == 'ols':
                # Using statsmodels for detailed statistics
                X_sm = sm.add_constant(X)
                model = sm.OLS(y, X_sm).fit()

                results = {
                    'method': 'ordinary_least_squares',
                    'model_summary': model.summary2().tables[1],
                    'rsquared': model.rsquared,
                    'rsquared_adj': model.rsquared_adj,
                    'f_statistic': model.fvalue,
                    'f_pvalue': model.f_pvalue,
                    'aic': model.aic,
                    'bic': model.bic,
                    'coefficients': model.params.to_dict(),
                    'p_values': model.pvalues.to_dict(),
                    'confidence_intervals': model.conf_int().to_dict(),
                    'residuals': model.resid.tolist(),
                    'fitted_values': model.fittedvalues.tolist(),
                    'model': model
                }

            else:
                # Using scikit-learn for regularized regression
                if method == 'ridge':
                    regressor = Ridge(alpha=kwargs.get('alpha', 1.0))
                elif method == 'lasso':
                    regressor = Lasso(alpha=kwargs.get('alpha', 1.0))
                elif method == 'elasticnet':
                    regressor = ElasticNet(
                        alpha=kwargs.get('alpha', 1.0),
                        l1_ratio=kwargs.get('l1_ratio', 0.5)
                    )

                # Create pipeline with scaling
                pipeline = Pipeline([
                    ('scaler', StandardScaler()),
                    ('regressor', regressor)
                ])

                # Fit model
                pipeline.fit(X, y)

                # Predictions
                y_pred = pipeline.predict(X)

                # Calculate metrics
                mse = mean_squared_error(y, y_pred)
                r2 = r2_score(y, y_pred)
                mae = mean_absolute_error(y, y_pred)

                results = {
                    'method': method,
                    'coefficients': dict(zip(['intercept'] + independent_vars,
                                             [pipeline.named_steps['regressor'].intercept_] +
                                             list(pipeline.named_steps['regressor'].coef_))),
                    'metrics': {
                        'mse': mse,
                        'rmse': np.sqrt(mse),
                        'r2': r2,
                        'mae': mae
                    },
                    'predictions': y_pred.tolist(),
                    'model': pipeline
                }

            # Store model
            model_key = f"{method}_regression_{dependent_var}"
            self.regression_models[model_key] = results['model']

            logger.info(f"Linear regression completed: R² = {results.get('rsquared', results['metrics']['r2']):.3f}")

            return results

    @handle_analysis_exception
    def multiple_regression_compare(
            self,
            df: pd.DataFrame,
            dependent_var: str,
            independent_vars: List[str],
            methods: List[str] = ['ols', 'ridge', 'lasso', 'random_forest']
    ) -> Dict[str, Any]:
        """
        Compare multiple regression methods.

        Args:
            df: Input DataFrame
            dependent_var: Dependent variable
            independent_vars: Independent variables
            methods: List of regression methods to compare

        Returns:
            Dictionary with comparison results
        """
        with PerformanceLogger("multiple regression comparison", logger):
            # Prepare data
            regression_data = df[[dependent_var] + independent_vars].dropna()
            X = regression_data[independent_vars]
            y = regression_data[dependent_var]

            # Split data for evaluation
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            comparison_results = {}

            for method in methods:
                try:
                    if method == 'ols':
                        model = LinearRegression()
                        model_name = 'Linear Regression'
                    elif method == 'ridge':
                        model = Ridge(alpha=1.0)
                        model_name = 'Ridge Regression'
                    elif method == 'lasso':
                        model = Lasso(alpha=1.0)
                        model_name = 'Lasso Regression'
                    elif method == 'random_forest':
                        model = RandomForestRegressor(n_estimators=100, random_state=42)
                        model_name = 'Random Forest'
                    elif method == 'gradient_boosting':
                        model = GradientBoostingRegressor(n_estimators=100, random_state=42)
                        model_name = 'Gradient Boosting'
                    elif method == 'svr':
                        model = SVR(kernel='rbf')
                        model_name = 'Support Vector Regression'
                    else:
                        continue

                    # Create pipeline
                    pipeline = Pipeline([
                        ('scaler', StandardScaler()),
                        ('regressor', model)
                    ])

                    # Fit model
                    pipeline.fit(X_train, y_train)

                    # Predictions
                    y_pred_train = pipeline.predict(X_train)
                    y_pred_test = pipeline.predict(X_test)

                    # Calculate metrics
                    train_r2 = r2_score(y_train, y_pred_train)
                    test_r2 = r2_score(y_test, y_pred_test)
                    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
                    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

                    # Cross-validation
                    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='r2')

                    comparison_results[method] = {
                        'model_name': model_name,
                        'train_r2': train_r2,
                        'test_r2': test_r2,
                        'train_rmse': train_rmse,
                        'test_rmse': test_rmse,
                        'cv_mean': cv_scores.mean(),
                        'cv_std': cv_scores.std(),
                        'model': pipeline
                    }

                except Exception as e:
                    logger.warning(f"Failed to fit {method}: {str(e)}")
                    continue

            # Find best model
            if comparison_results:
                best_method = max(
                    comparison_results.keys(),
                    key=lambda x: comparison_results[x]['test_r2']
                )
                comparison_results['best_model'] = {
                    'method': best_method,
                    'test_r2': comparison_results[best_method]['test_r2']
                }

            logger.info(f"Compared {len(comparison_results)} regression methods")

            return comparison_results

    @handle_analysis_exception
    def regression_diagnostics(
            self,
            regression_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Perform regression diagnostics.

        Args:
            regression_results: Results from regression analysis

        Returns:
            Dictionary with diagnostic information
        """
        with PerformanceLogger("regression diagnostics", logger):
            diagnostics = {}

            if 'model' in regression_results and hasattr(regression_results['model'], 'resid'):
                # StatsModels model
                model = regression_results['model']
                residuals = model.resid
                fitted_values = model.fittedvalues

                # Normality of residuals
                jb_stat, jb_pvalue = stats.jarque_bera(residuals)
                shapiro_stat, shapiro_pvalue = stats.shapiro(residuals)

                # Heteroscedasticity (Breusch-Pagan test)
                try:
                    _, bp_pvalue, _, _ = sm.stats.diagnostic.het_breuschpagan(residuals, model.model.exog)
                except:
                    bp_pvalue = None

                # Autocorrelation (Durbin-Watson)
                dw_stat = sm.stats.stattools.durbin_watson(residuals)

                diagnostics.update({
                    'residuals_normality': {
                        'jarque_bera_stat': jb_stat,
                        'jarque_bera_p': jb_pvalue,
                        'shapiro_stat': shapiro_stat,
                        'shapiro_p': shapiro_pvalue,
                        'is_normal': jb_pvalue > 0.05
                    },
                    'heteroscedasticity': {
                        'breusch_pagan_p': bp_pvalue,
                        'has_heteroscedasticity': bp_pvalue is not None and bp_pvalue < 0.05
                    },
                    'autocorrelation': {
                        'durbin_watson': dw_stat,
                        'has_autocorrelation': dw_stat < 1.5 or dw_stat > 2.5
                    }
                })

            # Variance Inflation Factor (VIF) for multicollinearity
            if 'model' in regression_results and hasattr(regression_results['model'], 'model'):
                try:
                    from statsmodels.stats.outliers_influence import variance_inflation_factor

                    X = regression_results['model'].model.exog
                    vif_data = []
                    for i in range(1, X.shape[1]):  # Skip intercept
                        vif = variance_inflation_factor(X, i)
                        vif_data.append({
                            'variable': regression_results['model'].model.exog_names[i],
                            'vif': vif
                        })

                    diagnostics['multicollinearity'] = {
                        'vif_values': vif_data,
                        'has_multicollinearity': any(vif['vif'] > 10 for vif in vif_data)
                    }
                except:
                    diagnostics['multicollinearity'] = {'error': 'VIF calculation failed'}

            logger.info("Regression diagnostics completed")

            return diagnostics

    @handle_analysis_exception
    def polynomial_regression(
            self,
            df: pd.DataFrame,
            dependent_var: str,
            independent_var: str,
            degree: int = 2
    ) -> Dict[str, Any]:
        """
        Perform polynomial regression.

        Args:
            df: Input DataFrame
            dependent_var: Dependent variable
            independent_var: Independent variable
            degree: Polynomial degree

        Returns:
            Dictionary with polynomial regression results
        """
        with PerformanceLogger(f"polynomial regression (degree {degree})", logger):
            from sklearn.preprocessing import PolynomialFeatures

            # Prepare data
            regression_data = df[[dependent_var, independent_var]].dropna()
            X = regression_data[[independent_var]]
            y = regression_data[dependent_var]

            # Create polynomial features
            poly = PolynomialFeatures(degree=degree, include_bias=False)
            X_poly = poly.fit_transform(X)

            # Fit linear regression on polynomial features
            model = LinearRegression()
            model.fit(X_poly, y)

            # Predictions
            y_pred = model.predict(X_poly)

            # Calculate metrics
            r2 = r2_score(y, y_pred)
            mse = mean_squared_error(y, y_pred)

            # Get coefficients
            feature_names = [f"{independent_var}^{i}" for i in range(1, degree + 1)]
            coefficients = dict(zip(['intercept'] + feature_names,
                                    [model.intercept_] + list(model.coef_)))

            results = {
                'degree': degree,
                'coefficients': coefficients,
                'metrics': {
                    'r2': r2,
                    'mse': mse,
                    'rmse': np.sqrt(mse)
                },
                'predictions': y_pred.tolist(),
                'polynomial_features': X_poly,
                'model': model,
                'poly_transformer': poly
            }

            logger.info(f"Polynomial regression completed: R² = {r2:.3f}")

            return results

    @handle_analysis_exception
    def cross_validation(
            self,
            df: pd.DataFrame,
            dependent_var: str,
            independent_vars: List[str],
            model_type: str = 'linear',
            cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        Perform cross-validation for regression model.

        Args:
            df: Input DataFrame
            dependent_var: Dependent variable
            independent_vars: Independent variables
            model_type: Type of regression model
            cv_folds: Number of cross-validation folds

        Returns:
            Dictionary with cross-validation results
        """
        with PerformanceLogger(f"{cv_folds}-fold cross-validation", logger):
            # Prepare data
            regression_data = df[[dependent_var] + independent_vars].dropna()
            X = regression_data[independent_vars]
            y = regression_data[dependent_var]

            # Select model
            if model_type == 'linear':
                model = LinearRegression()
            elif model_type == 'ridge':
                model = Ridge(alpha=1.0)
            elif model_type == 'random_forest':
                model = RandomForestRegressor(n_estimators=100, random_state=42)
            else:
                model = LinearRegression()

            # Create pipeline
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('regressor', model)
            ])

            # Perform cross-validation
            cv_r2_scores = cross_val_score(pipeline, X, y, cv=cv_folds, scoring='r2')
            cv_rmse_scores = cross_val_score(pipeline, X, y, cv=cv_folds,
                                             scoring='neg_mean_squared_error')
            cv_rmse_scores = np.sqrt(-cv_rmse_scores)

            # Fit final model on all data
            pipeline.fit(X, y)

            results = {
                'cv_r2_scores': cv_r2_scores.tolist(),
                'cv_rmse_scores': cv_rmse_scores.tolist(),
                'cv_r2_mean': cv_r2_scores.mean(),
                'cv_r2_std': cv_r2_scores.std(),
                'cv_rmse_mean': cv_rmse_scores.mean(),
                'cv_rmse_std': cv_rmse_scores.std(),
                'final_model': pipeline
            }

            logger.info(f"Cross-validation completed: Mean R² = {cv_r2_scores.mean():.3f}")

            return results