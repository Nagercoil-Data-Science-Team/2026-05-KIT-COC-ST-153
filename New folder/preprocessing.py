import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os

def preprocess_data(file_path='data/india_macro_data.csv'):
    df = pd.read_csv(file_path)
    
    # 1. Handling Missing Values (Median Imputation)
    # Most are already there, but just in case
    df = df.fillna(df.median())
    
    # 2. Feature Engineering
    # Lag Variables (t-1, t-2)
    features_to_lag = ['GDP_Growth', 'Inflation_Rate', 'Unemployment_Rate', 
                       'Trade_Balance_GDP', 'Current_Account_Balance_GDP', 'FDI_Inflows_GDP']
    
    for feat in features_to_lag:
        df[f'{feat}_lag1'] = df[feat].shift(1)
        df[f'{feat}_lag2'] = df[feat].shift(2)
        
    # Moving Averages
    for feat in features_to_lag:
        df[f'{feat}_MA3'] = df[feat].shift(1).rolling(window=3).mean()
        
    # Drop rows with NaN from lagging
    df = df.dropna().reset_index(drop=True)
    
    # 3. Scaling (Min-Max)
    # We will do this per intervention to prevent leakage, 
    # but for general exploration, let's keep a copy of the raw data.
    
    os.makedirs('processed', exist_ok=True)
    df.to_csv('processed/india_macro_preprocessed.csv', index=False)
    print("Preprocessed data saved to processed/india_macro_preprocessed.csv")
    return df

def get_intervention_split(df, intervention_year):
    """
    Splits data into pre and post intervention.
    """
    pre = df[df['Year'] < intervention_year].copy()
    post = df[df['Year'] >= intervention_year].copy()
    return pre, post

def scale_data(train_df, test_df, target_col='GDP_Growth'):
    """
    Scales data using Min-Max scaler fitted only on train_df.
    """
    scaler = MinMaxScaler()
    feature_cols = [c for c in train_df.columns if c not in ['Year', target_col]]
    
    train_scaled = train_df.copy()
    test_scaled = test_df.copy()
    
    train_scaled[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_scaled[feature_cols] = scaler.transform(test_df[feature_cols])
    
    return train_scaled, test_scaled, scaler

if __name__ == "__main__":
    preprocess_data()
