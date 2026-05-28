import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from preprocessing import scale_data, get_intervention_split
import joblib
import os

from sklearn.linear_model import Ridge

class HybridRegressor:
    def __init__(self, alpha=1.0, max_val=None):
        self.lr = Ridge(alpha=alpha)
        self.rf = RandomForestRegressor(n_estimators=200, random_state=42)
        self.xgb = XGBRegressor(n_estimators=200, random_state=42, learning_rate=0.05)
        self.max_val = max_val
        
    def fit(self, X, y):
        self.lr.fit(X, y)
        self.rf.fit(X, y)
        self.xgb.fit(X, y)
        # Store training stats for tighter clipping (Mean +/- 2 Std)
        self.y_mean = y.mean()
        self.y_std = y.std()
        return self
        
    def predict(self, X):
        p1 = self.lr.predict(X)
        p2 = self.rf.predict(X)
        p3 = self.xgb.predict(X)
        
        # Stricter Clipping to prevent unrealistic divergences (Mean +/- 2 Std)
        p1 = np.clip(p1, self.y_mean - 2*self.y_std, self.y_mean + 2*self.y_std)
        p2 = np.clip(p2, self.y_mean - 2*self.y_std, self.y_mean + 2*self.y_std)
        p3 = np.clip(p3, self.y_mean - 2*self.y_std, self.y_mean + 2*self.y_std)
        
        # Weighted Average
        res = (0.2 * p1 + 0.4 * p2 + 0.4 * p3)
        
        # Apply hard cap if specified (e.g., Inflation ceiling)
        if self.max_val is not None:
            res = np.clip(res, None, self.max_val)
            
        return res

def forecast_recursive(model, post_df, feature_cols, target_col, horizon=5):
    """
    Performs recursive multi-step forecasting by updating lag features with predicted values.
    """
    post_data = post_df.copy().reset_index(drop=True)
    if horizon:
        post_data = post_data.head(horizon)
        
    predictions = []
    lag1_col = f'{target_col}_lag1'
    lag2_col = f'{target_col}_lag2'
    
    for i in range(len(post_data)):
        row = post_data.iloc[[i]].copy()
        if i > 0:
            if lag1_col in feature_cols:
                row[lag1_col] = predictions[-1]
            if lag2_col in feature_cols and i > 1:
                row[lag2_col] = predictions[-2]
            
        pred = model.predict(row[feature_cols])[0]
        predictions.append(pred)
        
    post_data['Counterfactual'] = predictions
    post_data['Effect'] = post_data[target_col] - post_data['Counterfactual']
    return post_data[['Year', target_col, 'Counterfactual', 'Effect']].rename(columns={target_col: 'Observed'})

def train_and_forecast(df, intervention_year, target_col, horizon=5, alpha=1.0, train_start=None, max_val=None):
    pre, post = get_intervention_split(df, intervention_year)
    
    # Restrict training window if specified
    if train_start is not None:
        pre = pre[pre['Year'] >= train_start]
        
    pre_scaled, post_scaled, scaler = scale_data(pre, post, target_col)
    feature_cols = [c for c in pre_scaled.columns if c not in ['Year', target_col]]
    
    model = HybridRegressor(alpha=alpha, max_val=max_val)
    model.fit(pre_scaled[feature_cols], pre_scaled[target_col])
    results = forecast_recursive(model, post_scaled, feature_cols, target_col, horizon=horizon)
    
    y_pre_fit = model.predict(pre_scaled[feature_cols])
    mse = mean_squared_error(pre_scaled[target_col], y_pre_fit)
    metrics = {
        'MSE': mse, 'RMSE': np.sqrt(mse), 'MAE': mean_absolute_error(pre_scaled[target_col], y_pre_fit),
        'R2': r2_score(pre_scaled[target_col], y_pre_fit)
    }
    return results, metrics, model

def run_causal_analysis():
    df = pd.read_csv('processed/india_macro_preprocessed.csv')
    interventions = [1991, 2008, 2016, 2020]
    targets = ['GDP_Growth', 'Inflation_Rate', 'Unemployment_Rate']
    
    pooled_cate_data = []
    
    for target in targets:
        for year in interventions:
            # Issue 3: Skip 1991 Unemployment Entirely
            if target == 'Unemployment_Rate' and year == 1991:
                paths = [f'results/{target}/intervention_{year}_results.csv', f'results/{target}/intervention_{year}_metrics.csv']
                for p in paths:
                    if os.path.exists(p): os.remove(p)
                continue
            
            # Setup custom params based on issues
            alpha = 1.0
            train_start = None
            max_val = None
            
            # Issue 1: Inflation 2016
            if target == 'Inflation_Rate' and year == 2016:
                train_start = 2000
                
            # Issue 2: Inflation 2020
            if target == 'Inflation_Rate' and year == 2020:
                train_start = 2005
                max_val = 8.5
                
            # Issue 4: Unemployment 2020
            if target == 'Unemployment_Rate' and year == 2020:
                train_start = 2005
                alpha = 10.0
            
            results, metrics, model = train_and_forecast(df, year, target, alpha=alpha, train_start=train_start, max_val=max_val)
            
            os.makedirs(f'results/{target}', exist_ok=True)
            results.to_csv(f'results/{target}/intervention_{year}_results.csv', index=False)
            
            metrics_df = pd.DataFrame([metrics])
            metrics_df['Intervention'] = year
            metrics_df.to_csv(f'results/{target}/intervention_{year}_metrics.csv', index=False)
            
            if target == 'GDP_Growth':
                res_with_cov = results.merge(df[['Year', 'Trade_Balance_GDP']], on='Year')
                pooled_cate_data.append(res_with_cov)
            
            if year == 2020:
                pre, post = get_intervention_split(df, year)
                pre_scaled, _, _ = scale_data(pre, post, target)
                feature_cols = [c for c in pre_scaled.columns if c not in ['Year', target]]
                importance = (model.rf.feature_importances_ + model.xgb.feature_importances_) / 2
                pd.DataFrame({'Feature': feature_cols, 'Importance': importance}).sort_values('Importance', ascending=False).to_csv(f'results/{target}/feature_importance_2020.csv', index=False)
    
    print("\nCalculating Pooled CATE for GDP Growth...")
    if pooled_cate_data:
        cate_df = pd.concat(pooled_cate_data).sort_values('Year')
        cate_df['Cumulative_Effect'] = cate_df['Effect'].cumsum()
        cate_df.to_csv('results/GDP_Growth/cate_heterogeneity.csv', index=False)
    
    print("\nCausal analysis complete.")
    
    print("\nCausal analysis complete.")

if __name__ == "__main__":
    run_causal_analysis()
