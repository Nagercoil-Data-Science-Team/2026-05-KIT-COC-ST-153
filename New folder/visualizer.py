import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set styling
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['figure.dpi'] = 800

def plot_intervention_results(targets=['GDP_Growth', 'Inflation_Rate', 'Unemployment_Rate'], interventions=[1991, 2008, 2016, 2020]):
    os.makedirs('plots', exist_ok=True)
    
    for target in targets:
        os.makedirs(f'plots/{target}', exist_ok=True)
        for year in interventions:
            path = f'results/{target}/intervention_{year}_results.csv'
            if not os.path.exists(path):
                continue
            df = pd.read_csv(path)
            
            plt.figure(figsize=(11, 7))
            plt.plot(df['Year'], df['Observed'], marker='o', label='Observed (Actual)', color='#1f77b4', linewidth=2)
            plt.plot(df['Year'], df['Counterfactual'], marker='x', linestyle='--', label='Counterfactual (Predicted)', color='#d62728', linewidth=2)
            
            plt.axvline(x=year, color='gray', linestyle=':', label=f'Intervention Start ({year})')
            
            plt.title(f'Policy Evaluation: India {target.replace("_", " ")} ({year})', fontsize=14)
            plt.xlabel('Year', fontsize=12)
            plt.ylabel(target.replace("_", " "), fontsize=12)
            plt.legend()
            
            # Shading for effect
            plt.fill_between(df['Year'], df['Observed'], df['Counterfactual'], color='gray', alpha=0.2)
            
            plt.tight_layout()
            plt.savefig(f'plots/{target}/intervention_{year}_trend.png', dpi=800)
            plt.close()

def plot_accuracy_metrics(targets=['GDP_Growth', 'Inflation_Rate', 'Unemployment_Rate']):
    for target in targets:
        metrics_list = []
        interventions = [1991, 2008, 2016, 2020]
        for year in interventions:
            metrics_path = f'results/{target}/intervention_{year}_metrics.csv'
            if os.path.exists(metrics_path):
                df = pd.read_csv(metrics_path)
                metrics_list.append(df)
        
        if not metrics_list:
            continue
            
        metrics_df = pd.concat(metrics_list)
        
        # Normalize metrics for the plot (0-1 scale)
        max_err = max(metrics_df['RMSE'].max(), metrics_df['MAE'].max())
        if max_err == 0: max_err = 1
        
        metrics_df['RMSE_norm'] = metrics_df['RMSE'] / max_err
        metrics_df['MAE_norm'] = metrics_df['MAE'] / max_err
        
        # Plot RMSE, MAE
        plt.figure(figsize=(11, 7))
        actual_interventions = metrics_df['Intervention'].astype(str).tolist()
        x = np.arange(len(actual_interventions))
        width = 0.35
        
        # Issue 4: Conditional coloring and labeling for low confidence models
        colors1 = ['#1f77b4'] * len(metrics_df)
        colors2 = ['#ff7f0e'] * len(metrics_df)
        low_conf_idx = []
        
        for i, row in metrics_df.reset_index().iterrows():
            if target == 'Unemployment_Rate' and row['Intervention'] == 2020 and row['R2'] < 0.65:
                colors1[i] = 'orange'
                colors2[i] = '#ffbb78' # lighter orange
                low_conf_idx.append(i)
        
        rects1 = plt.bar(x - width/2, metrics_df['RMSE_norm'], width, label='RMSE', color=colors1)
        rects2 = plt.bar(x + width/2, metrics_df['MAE_norm'], width, label='MAE', color=colors2)
        
        # Add R2 text and Low Confidence labels
        for i, r2 in enumerate(metrics_df['R2']):
            y_pos = 1.05 # Relative to normalized scale
            plt.text(i, y_pos, f'R²: {r2:.3f}', ha='center', fontweight='bold', color='darkgreen')
            
            if i in low_conf_idx:
                plt.text(i, y_pos * 1.12, 'LOW CONFIDENCE', ha='center', color='red', fontsize=10, fontweight='bold')
        
        # Add values on top of bars (Original Raw Values)
        def autolabel(rects, original_values):
            for i, rect in enumerate(rects):
                height = rect.get_height()
                val = original_values.iloc[i]
                plt.annotate(f'{val:.2f}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),  # 3 points vertical offset
                            textcoords="offset points",
                            ha='center', va='bottom', fontsize=9, fontweight='bold')

        autolabel(rects1, metrics_df['RMSE'])
        autolabel(rects2, metrics_df['MAE'])
        
        plt.xticks(x, actual_interventions)
        title = f'Forecast Accuracy Metrics: {target.replace("_", " ")}'
        plt.title(title, fontsize=14)
        
        # Issue 3: Note for 1991 Unemployment exclusion
        if target == 'Unemployment_Rate':
            plt.figtext(0.5, 0.01, "Note: 1991 intervention excluded for Unemployment Rate: insufficient pre-intervention variance for causal identification.", 
                        ha="center", fontsize=9, color="darkred", bbox={"facecolor":"orange", "alpha":0.1, "pad":5})
            plt.subplots_adjust(bottom=0.15)
            
        plt.ylabel('Error Value', fontsize=12)
        plt.ylim(0, 1.35)
        plt.legend()
        plt.savefig(f'plots/{target}/accuracy_metrics.png', dpi=800)
        plt.close()

def plot_cate():
    """
    Visualizes pooled Heterogeneous Treatment Effects (CATE) against Trade Balance.
    """
    path = 'results/GDP_Growth/cate_heterogeneity.csv'
    if not os.path.exists(path): return
    df = pd.read_csv(path)
    
    # Label intervention periods
    df['Intervention_Period'] = df['Year'].apply(lambda x: 
        '1991+' if x < 2008 else '2008+' if x < 2016 else '2016+' if x < 2020 else '2020+')
    
    plt.figure(figsize=(11, 7))
    sns.regplot(data=df, x='Trade_Balance_GDP', y='Effect', scatter=False, color='gray', line_kws={"color": "red", "alpha":0.5})
    sns.scatterplot(data=df, x='Trade_Balance_GDP', y='Effect', hue='Intervention_Period', style='Intervention_Period', s=100)
    
    plt.title('Pooled CATE: GDP Effect vs Trade Dependency (All Interventions)', fontsize=14)
    plt.xlabel('Trade Balance (% of GDP)', fontsize=12)
    plt.ylabel('Causal Effect on GDP Growth (%)', fontsize=12)
    plt.axhline(0, color='black', linestyle='--', linewidth=0.8)
    plt.legend(title='Intervention Period')
    plt.grid(False)
    plt.savefig('plots/GDP_Growth/cate_heterogeneity_plot.png', dpi=800)
    plt.close()

def plot_feature_importance(targets=['GDP_Growth']):
    for target in targets:
        path = f'results/{target}/feature_importance_2020.csv'
        if not os.path.exists(path): continue
        df = pd.read_csv(path).head(10)
        plt.figure(figsize=(11, 7))
        sns.barplot(data=df, x='Importance', y='Feature', hue='Feature', palette='viridis', legend=False)
        plt.title(f'Key Drivers: {target.replace("_", " ")}', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'plots/{target}/feature_importance.png', dpi=800)
        plt.close()

def plot_cumulative_effect():
    path = 'results/GDP_Growth/cate_heterogeneity.csv'
    if not os.path.exists(path): return
    df = pd.read_csv(path).sort_values('Year')
    plt.figure(figsize=(11, 7))
    plt.plot(df['Year'], df['Cumulative_Effect'], marker='D', linestyle='-', color='#d62728', linewidth=2.5)
    plt.axhline(0, color='black', linestyle='--', linewidth=1)
    
    plt.title('Cumulative Policy Effect on GDP (Pooled Interventions)', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Year', fontsize=14, fontweight='bold')
    plt.ylabel('Cumulative Causal Effect on GDP (%)', fontsize=14, fontweight='bold')
    
    plt.xticks(fontweight='bold')
    plt.yticks(fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('plots/GDP_Growth/cumulative_effect_pooled.png', dpi=800)
    plt.close()

def generate_summary_table():
    targets = ['GDP_Growth', 'Inflation_Rate', 'Unemployment_Rate']
    interventions = [1991, 2008, 2016, 2020]
    summary_data = []
    for target in targets:
        for year in interventions:
            path = f'results/{target}/intervention_{year}_results.csv'
            if os.path.exists(path):
                df = pd.read_csv(path)
                ate = df['Effect'].mean()
                summary_data.append({'Indicator': target, 'Intervention': year, 'ATE': f"{ate:.2f}%"})
    pd.DataFrame(summary_data).to_csv('results/final_policy_evaluation_summary.csv', index=False)

if __name__ == "__main__":
    plot_intervention_results()
    plot_accuracy_metrics()
    plot_feature_importance()
    plot_cumulative_effect()
    plot_cate()
    generate_summary_table()
