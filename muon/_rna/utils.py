import pandas as pd
from anndata import AnnData
from .. import MuData
from typing import Union


def get_gene_annotation_from_rna(data: Union[AnnData, MuData]) ->pd.DataFrame:
    """
    Get data frame with start and end positions from interval
    column of the 'rna' layers .var.

    Parameters
    ----------
    mdata: MuData
            MuData object
    """
    if isinstance(data, MuData):
        adata = data.mod['rna']
    else:
        adata = data
    
    if 'interval' not in adata.var:
        raise ValueError("No 'interval' column found in .var")
    
    intervals = adata.var['interval']
    # Split into chromosome and positions, then split positions
    split_intervals = intervals.str.split(r'[:-]', expand=True)
    if split_intervals.shape[1] != 3:
        raise ValueError("Interval format should be 'chr:start-end'")
    
    result = pd.DataFrame({
        'chromosome': split_intervals[0],
        'start': split_intervals[1].astype(int),
        'end': split_intervals[2].astype(int)
    }, index=adata.var.index)
    
    return result
