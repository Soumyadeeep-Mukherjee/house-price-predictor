# clean_data.py (Improved with Outlier Removal)

import pandas as pd
import numpy as np

def clean_unified_data(filepath='India_House_Prices.csv'):
    """Cleans the combined dataset with better outlier removal."""
    df = pd.read_csv(filepath)
    
    df.rename(columns={'Area': 'total_sqft', 'No. of Bedrooms': 'bhk'}, inplace=True, errors='ignore')

    # --- Price Conversion ---
    def convert_price_to_lakhs(price_str):
        try:
            price_str = str(price_str).lower()
            if 'cr' in price_str:
                return float(price_str.replace('cr', '').strip()) * 100
            elif 'l' in price_str:
                return float(price_str.replace('l', '').strip())
            return float(price_str)
        except (ValueError, AttributeError):
            return np.nan
    df['Price'] = df['Price'].apply(convert_price_to_lakhs)

    # --- Initial Data Cleaning ---
    df.dropna(subset=['Price', 'total_sqft', 'Location', 'City', 'bhk'], inplace=True)
    df['bhk'] = df['bhk'].astype(int)
    df = df[df['bhk'] > 0] # Remove entries with 0 bedrooms

    # --- NEW: More Advanced Outlier Removal ---
    # Remove rows where sqft per bedroom is unrealistically low (e.g., < 300 sqft/bhk)
    df = df[~(df['total_sqft'] / df['bhk'] < 300)]
    
    print(f"Data shape after outlier removal: {df.shape}")

    # --- Final Column Selection ---
    essential_cols = ['Price', 'total_sqft', 'Location', 'City', 'bhk']
    df = df[essential_cols]

    print("Unified data cleaning complete.")
    return df