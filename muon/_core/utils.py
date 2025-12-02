from typing import Union, Optional, Iterable
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from anndata import AnnData
import scanpy as sc

from mudata import MuData

# Utility functions


def _get_values(
    data: Union[AnnData, MuData],
    key: Optional[str] = None,
    use_raw: Optional[bool] = None,
    layer: Optional[str] = None,
    obsmap: Optional[np.ndarray] = None,
) -> Optional[Iterable]:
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

    def _maybe_apply_obsmap(vec, m):
        if m is not None:
            # Avoid numpy conversion of uint indices to float
            m = m.astype(int)
            return pd.Series([vec[i - 1] if i != 0 else np.nan for i in m]).values
        return vec

    # Handle multiple keys
    if isinstance(key, Iterable) and not isinstance(key, str):
        all_values = [
            _get_values(data, k, use_raw=use_raw, layer=layer, obsmap=obsmap) for k in key
        ]
        df = pd.DataFrame(all_values).T
        df.columns = [k for k in key if k is not None]
        return df

    if not isinstance(key, str):
        raise TypeError("Expected key to be a string.")

    # Handle composite keys, e.g. rna:n_counts
    key_mod, mod_key = None, None
    if isinstance(data, MuData) and key not in data.var_names and key not in data.obsm:
        pass

    # Handle composite keys, e.g. X_umap:1
    obsm_key, obsm_index = None, None
    if ":" in key and key_mod is None and key not in data.var_names:
        maybe_obsm_key, maybe_index = key.split(":", 1)
        if maybe_obsm_key in data.obsm:
            try:
                maybe_index = int(maybe_index)
            except ValueError:
                pass
            if maybe_index == 0:
                raise ValueError(
                    f"Enumeration for the components in .obsm starts at 1, by convention."
                )
            obsm_key, obsm_index = maybe_obsm_key, maybe_index

    raise ValueError(f"Key {key} could not be found.")
