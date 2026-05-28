import pandas as pd
import requests
import os

def fetch_india_macro_data():
    """
    Fetches macroeconomic indicators for India from the World Bank API (1991-2024).
    """
    indicators = {
        'NY.GDP.MKTP.KD.ZG': 'GDP_Growth',
        'FP.CPI.TOTL.ZG': 'Inflation_Rate',
        'SL.UEM.TOTL.ZS': 'Unemployment_Rate',
        'NE.TRD.GNFS.ZS': 'Trade_Balance_GDP',
        'BN.CAB.XOKA.GD.ZS': 'Current_Account_Balance_GDP',
        'BX.KLT.DINV.WD.GD.ZS': 'FDI_Inflows_GDP',
        'GC.BAL.CASH.GD.ZS': 'Fiscal_Deficit_GDP' # Cash surplus/deficit
    }
    
    country_code = 'IND'
    base_url = "http://api.worldbank.org/v2/country/{}/indicator/{}?format=json&date=1960:2024&per_page=1000"
    
    all_data = []
    
    for code, name in indicators.items():
        print(f"Fetching {name} ({code})...")
        url = base_url.format(country_code, code)
        response = requests.get(url)
        
        if response.status_code == 200:
            data = response.json()
            if len(data) > 1:
                records = data[1]
                for record in records:
                    all_data.append({
                        'Year': int(record['date']),
                        'Indicator': name,
                        'Value': record['value']
                    })
            else:
                print(f"No data found for {name}")
        else:
            print(f"Failed to fetch {name}")
            
    df = pd.DataFrame(all_data)
    
    # Pivot to wide format
    df_wide = df.pivot(index='Year', columns='Indicator', values='Value').reset_index()
    df_wide = df_wide.sort_values('Year').reset_index(drop=True)
    
    # Ensure directory exists
    os.makedirs('data', exist_ok=True)
    df_wide.to_csv('data/india_macro_data.csv', index=False)
    print("Data saved to data/india_macro_data.csv")
    return df_wide

if __name__ == "__main__":
    fetch_india_macro_data()
