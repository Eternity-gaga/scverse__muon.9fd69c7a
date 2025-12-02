from typing import Union, Optional, Iterable
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from anndata import AnnData
import scanpy as sc

from mudata import MuData

# Utility functions


def _get_values(data: Union[AnnData, MuData], key: Optional[str]=None,
    use_raw: Optional[bool]=None, layer: Optional[str]=None, obsmap:
    Optional[np.ndarray]=None) ->Optional[Iterable]:
    """
    A helper function to get values
    for variables or annotations of observations (.obs columns).

    Strings like "rna:total_count", unless present in .var_names or .obs.columns,
    will be searched for in the modality "rna" if it's present.

    Strings like "X_umap:1" will be interpreted as .obsm["X_umap"][:,0]
    (indexing is 1-based due to how these are typically used).
    Respectively, value definition as "rna:X_umap:1" is supported as well.

    An AnnData object is returned with the requested variables
    available in .obs so that scanpy.pl interface can be reused.

    Parameters
    ----------
    data : Union[AnnData, MuData]
        MuData or AnnData object
    key : Optional[str]
        String to search for
    use_raw : Optional[bool], optional (default: None)
        Use `.raw` attribute of the modality where a feature (from `color`) is derived from.
        If `None`, defaults to `True` if `.raw` is present and a valid `layer` is not provided.
    layer : Optional[str], optional (default: None)
        Name of the layer in the modality where a feature (from `color`) is derived from.
        No layer is used by default. If a valid `layer` is provided, this takes precedence
        over `use_raw=True`.
    obsmap : Optional[np.ndarray], optional (default: None)
        Provide a vector of the desired size were 0 are missing values and non-zero values
        correspond to the 1-based index of the value.
        This is used internally for when AnnData as a modality has less observations
        than MuData has globally (i.e. other modalities have other cells).
    """
    if key is None:
        return None
    
    # Handle MuData case
    if isinstance(data, MuData):
        if ':' in key:
            mod, mod_key = key.split(':', 1)
            if mod in data.mod:
                return _get_values(data[mod], mod_key, use_raw, layer, obsmap)
    
    # Handle obsm keys (e.g., "X_umap:1")
    if ':' in key and key.split(':')[0] in data.obsm:
        obsm_key, idx = key.split(':')
        try:
            idx = int(idx) - 1  # Convert to 0-based index
            values = data.obsm[obsm_key][:, idx]
            if obsmap is not None:
                values = values[obsmap - 1] if obsmap.ndim == 1 else values[obsmap[:, 0] - 1, obsmap[:, 1] - 1]
            return values
        except (ValueError, IndexError):
            pass
    
    # Check obs columns first
    if key in data.obs.columns:
        values = data.obs[key].values
        if obsmap is not None:
            values = values[obsmap - 1] if obsmap.ndim == 1 else values[obsmap[:, 0] - 1]
        return values
    
    # Check var_names for expression data
    if key in data.var_names:
        # Determine whether to use raw or layer
        if layer is not None and layer in data.layers:
            X = data.layers[layer]
        elif use_raw or (use_raw is None and data.raw is not None and layer is None):
            X = data.raw.X
        else:
            X = data.X
        
        # Get the column index
        if data.raw is not None and X is data.raw.X:
            var_idx = np.where(data.raw.var_names == key)[0][0]
        else:
            var_idx = np.where(data.var_names == key)[0][0]
        
        # Extract the column
        if issparse(X):
            values = X[:, var_idx].toarray().flatten()
        else:
            values = X[:, var_idx]
        
        if obsmap is not None:
            values = values[obsmap - 1] if obsmap.ndim == 1 else values[obsmap[:, 0] - 1]
        return values
    
    return None
