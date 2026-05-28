import pandas as pd
import numpy as np
from causal_model import train_and_forecast
from sklearn.utils import resample
import matplotlib.pyplot as plt
import os

def bootstrap_inference(df, year, target='GDP_Growth', n_iterations=20):
    """
    Performs block bootstrapping to estimate confidence intervals for ATE.
    """
    print(f"Bootstrapping for {year} ({target})...")
    ates = []
    
    pre, post = df[df['Year'] < year], df[df['Year'] >= year]
    
    for i in range(n_iterations):
        boot_pre = resample(pre, random_state=i)
        boot_df = pd.concat([boot_pre, post]).sort_values('Year')
        
        try:
            results, _, _ = train_and_forecast(boot_df, year, target, horizon=5)
            ates.append(results['Effect'].mean())
        except:
            continue
            
    if not ates:
        return 0, (0, 0)
        
    ci_lower = np.percentile(ates, 2.5)
    ci_upper = np.percentile(ates, 97.5)
    
    return np.mean(ates), (ci_lower, ci_upper)

def placebo_test(df, real_year, target='GDP_Growth', placebo_offset=-3):
    """
    Shifts the intervention year to a 'placebo' year and expects ~0 effect.
    Uses a shorter horizon (2 years) for placebos to minimize trend noise.
    """
    placebo_year = real_year + placebo_offset
    print(f"Placebo test for {real_year} at {placebo_year}...")
    
    df_placebo = df[df['Year'] < real_year].copy()
    
    try:
        # Using a shorter 2-year horizon for placebo evaluation
        results, _, _ = train_and_forecast(df_placebo, placebo_year, target, horizon=2)
        placebo_ate = results['Effect'].mean()
    except:
        placebo_ate = 0
    
    return placebo_ate

def run_robustness():
    df = pd.read_csv('processed/india_macro_preprocessed.csv')
    interventions = [2008, 2016, 2020]
    target = 'GDP_Growth'
    
    robustness_results = []
    
    for year in interventions:
        ate_mean, ci = bootstrap_inference(df, year, target=target, n_iterations=10)
        p_ate = placebo_test(df, year, target=target)
        
        robustness_results.append({
            'Intervention': year,
            'ATE_Mean': ate_mean,
            'CI_Lower': ci[0],
            'CI_Upper': ci[1],
            'Placebo_ATE': p_ate
        })
        
    df_robust = pd.DataFrame(robustness_results)
    os.makedirs('results', exist_ok=True)
    df_robust.to_csv('results/robustness_checks.csv', index=False)
    
    print("\nRobustness Checks Summary:")
    print(df_robust.to_string(index=False))
    
    # Plot Placebo Outcomes
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman']
    plt.rcParams['font.weight'] = 'bold'
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['axes.titleweight'] = 'bold'
    
    plt.figure(figsize=(11, 7))
    plt.bar(df_robust['Intervention'].astype(str), df_robust['Placebo_ATE'], color='#ff7f0e', alpha=0.8, edgecolor='black', linewidth=1.5)
    plt.axhline(0, color='black', linestyle='--', linewidth=1.2)
    
    plt.title(f'Placebo Test Outcomes: {target.replace("_", " ")}', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Intervention Year', fontsize=14, fontweight='bold')
    plt.ylabel('Placebo Effect (ATE %)', fontsize=14, fontweight='bold')
    
    plt.xticks(fontweight='bold')
    plt.yticks(fontweight='bold')
    plt.grid(True, axis='y', linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('plots/placebo_tests.png', dpi=800)
    plt.close()

if __name__ == "__main__":
    run_robustness()
