import pandas as pd
import numpy as np
import os

def load_and_clean_data(filepath: str) -> pd.DataFrame:
    """
    Load and clean the sleep health dataset.
    Handles missing values, empty strings, and duplicates.
    """
    df = pd.read_csv(filepath)
    
    # Replace empty/placeholder strings with NaN
    df.replace(["", "NA", "N/A", "null"], np.nan, inplace=True)
    
    # Drop rows with any missing values
    df.dropna(inplace=True)
    
    # Remove duplicates (keep first)
    df.drop_duplicates(inplace=True, keep='first')
    
    # Reset index
    df.reset_index(drop=True, inplace=True)
    
    return df