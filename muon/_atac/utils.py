import re
import pandas as pd


def parse_region_string(region: str) ->pd.DataFrame:
    """TODO: Implement this function"""
    # Use regex to extract chromosome, start, and end from the region string
    pattern = r'([^:]+):(\d+)-(\d+)'
    match = re.match(pattern, region)
    
    if not match:
        raise ValueError(f"Invalid region format: {region}. Expected format: 'chr:start-end'")
    
    chrom, start, end = match.groups()
    
    # Create a DataFrame with the extracted information
    data = {
        'chrom': [chrom],
        'start': [int(start)],
        'end': [int(end)]
    }
    
    return pd.DataFrame(data)
