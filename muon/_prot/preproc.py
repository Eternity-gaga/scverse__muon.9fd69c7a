from typing import Optional, Iterable, Tuple, Union
from numbers import Integral, Real
from warnings import warn

import numpy as np
import pandas as pd
from scipy.sparse import issparse, csc_matrix, csr_matrix
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from anndata import AnnData

from mudata import MuData


def dsb(data: Union[AnnData, MuData], data_raw: Optional[Union[AnnData,
    MuData]]=None, pseudocount: Integral=10, denoise_counts: bool=True,
    isotype_controls: Optional[Iterable[str]]=None, empty_counts_range:
    Optional[Tuple[Real, Real]]=None, cell_counts_range: Optional[Tuple[
    Real, Real]]=None, add_layer: bool=False, random_state: Optional[Union[
    int, np.random.RandomState, None]]=None) ->Union[None, MuData]:
    """
    Normalize protein expression with DSB (Denoised and Scaled by Background)

    Normalized data will be written to ``data`` (if it is an AnnData object) or ``data.mod['prot']``
    (if it is a MuData object) as an X matrix or as a new layer named ``dsb``.

    References:
        Mulè et al, 2020 (`doi:10.1101/2020.02.24.963603 <https://dx.doi.org/10.1101/2020.02.24.963603>`_)

    Args:
        data: AnnData object with protein expression counts or MuData object with ``prot`` modality.
            If ``data_raw`` is ``None``, must be a ``MuData`` object containing raw (unfiltered,
            including empty droplets) data for both ``prot`` and ``rna`` modalities. If ``data_raw``
            is not ``None``, must contain filtered (non-empty droplets) data.
        data_raw: AnnData object with protein expression counts or MuData object with 'prot' modality
            containing raw (unfiltered, including empty droplets) data.
        pseudocount: Pseudocount to add before log-transform.
        denoise_counts: Whether to perform denoising.
        isotype_controls: Names of the isotype controls. If ``None``, isotype controls will not be used.
        empty_counts_range: If ``data_raw`` is ``None``, i.e. ``data`` contains the unfiltered data,
            this specifies the minimum and maximum log10-counts for a droplet to be considered empty.
        cell_counts_range: If ``data_raw`` is ``None``, i.e. ``data`` contains the unfiltered data,
            this specifies the minimum and maximum log10-counts for a droplet to be considered not empty.
        add_layer: Whether to add a ``'dsb'`` layer instead of assigning to the X matrix.
        random_state: Random seed.

    Returns:
        ``None`` if ``data_raw`` is not ``None`` (in this case the normalized data are written directly
        to ``data``), otherwise a ``MuData`` object containing filtered data (non-empty droplets).
    """
    # Handle random state
    if isinstance(random_state, int):
        random_state = np.random.RandomState(random_state)
    
    # Get protein data from MuData if needed
    if isinstance(data, MuData):
        adata = data.mod['prot']
    else:
        adata = data
    
    # Case 1: Raw data is provided separately
    if data_raw is not None:
        if isinstance(data_raw, MuData):
            adata_raw = data_raw.mod['prot']
        else:
            adata_raw = data_raw
        
        # Get raw counts matrix
        X_raw = adata_raw.X
        if issparse(X_raw):
            X_raw = X_raw.toarray()
        
        # Get filtered counts matrix
        X = adata.X
        if issparse(X):
            X = X.toarray()
        
        # Calculate background stats from empty droplets
        background_mean = np.mean(np.log1p(X_raw + pseudocount), axis=0)
        background_sd = np.std(np.log1p(X_raw + pseudocount), axis=0)
        
        # Normalize cell data
        norm_data = (np.log1p(X + pseudocount) - background_mean) / background_sd
        
        # Handle isotype controls if provided
        if isotype_controls is not None:
            isotype_idx = [np.where(adata.var_names == c)[0][0] for c in isotype_controls]
            isotype_tech = np.mean(norm_data[:, isotype_idx], axis=1)
            norm_data = norm_data - isotype_tech[:, np.newaxis]
        
        # Denoise if requested
        if denoise_counts:
            pca = PCA(n_components=5, random_state=random_state)
            pca.fit(norm_data)
            denoised = pca.inverse_transform(pca.transform(norm_data))
            norm_data = denoised
        
        # Store results
        if add_layer:
            adata.layers['dsb'] = norm_data
        else:
            adata.X = norm_data
        
        return None
    
    # Case 2: Need to identify empty droplets from MuData
    else:
        if not isinstance(data, MuData):
            raise ValueError("If data_raw is None, data must be a MuData object")
        
        # Get RNA data for identifying empty droplets
        rna_adata = data.mod['rna']
        prot_adata = data.mod['prot']
        
        # Calculate RNA library sizes
        rna_counts = rna_adata.X.sum(axis=1)
        if issparse(rna_counts):
            rna_counts = rna_counts.A1
        log_rna_counts = np.log10(rna_counts + 1)
        
        # Identify empty droplets
        if empty_counts_range is None:
            empty_counts_range = (0, 2.5)
        if cell_counts_range is None:
            cell_counts_range = (2.5, None)
        
        empty_mask = (log_rna_counts >= empty_counts_range[0]) & (log_rna_counts <= empty_counts_range[1])
        cell_mask = log_rna_counts >= cell_counts_range[0]
        if cell_counts_range[1] is not None:
            cell_mask = cell_mask & (log_rna_counts <= cell_counts_range[1])
        
        # Get protein counts for empty droplets and cells
        X_empty = prot_adata.X[empty_mask]
        X_cells = prot_adata.X[cell_mask]
        if issparse(X_empty):
            X_empty = X_empty.toarray()
        if issparse(X_cells):
            X_cells = X_cells.toarray()
        
        # Calculate background stats from empty droplets
        background_mean = np.mean(np.log1p(X_empty + pseudocount), axis=0)
        background_sd = np.std(np.log1p(X_empty + pseudocount), axis=0)
        
        # Normalize cell data
        norm_data = (np.log1p(X_cells + pseudocount) - background_mean) / background_sd
        
        # Handle isotype controls if provided
        if isotype_controls is not None:
            isotype_idx = [np.where(prot_adata.var_names == c)[0][0] for c in isotype_controls]
            isotype_tech = np.mean(norm_data[:, isotype_idx], axis=1)
            norm_data = norm_data - isotype_tech[:, np.newaxis]
        
        # Denoise if requested
        if denoise_counts:
            pca = PCA(n_components=5, random_state=random_state)
            pca.fit(norm_data)
            denoised = pca.inverse_transform(pca.transform(norm_data))
            norm_data = denoised
        
        # Create filtered MuData object
        filtered_rna = rna_adata[cell_mask].copy()
        filtered_prot = prot_adata[cell_mask].copy()
        
        if add_layer:
            filtered_prot.layers['dsb'] = norm_data
        else:
            filtered_prot.X = norm_data
        
        filtered_mudata = MuData({'rna': filtered_rna, 'prot': filtered_prot})
        return filtered_mudata


def clr(adata: AnnData, inplace: bool = True, axis: int = 0) -> Union[None, AnnData]:
    """
    Apply the centered log ratio (CLR) transformation
    to normalize counts in adata.X.

    Args:
        data: AnnData object with protein expression counts.
        inplace: Whether to update adata.X inplace.
        axis: Axis across which CLR is performed.
    """

    if axis not in [0, 1]:
        raise ValueError("Invalid value for `axis` provided. Admissible options are `0` and `1`.")

    if not inplace:
        adata = adata.copy()

    if issparse(adata.X) and axis == 0 and not isinstance(adata.X, csc_matrix):
        warn("adata.X is sparse but not in CSC format. Converting to CSC.")
        x = csc_matrix(adata.X)
    elif issparse(adata.X) and axis == 1 and not isinstance(adata.X, csr_matrix):
        warn("adata.X is sparse but not in CSR format. Converting to CSR.")
        x = csr_matrix(adata.X)
    else:
        x = adata.X

    if issparse(x):
        x.data /= np.repeat(
            np.exp(np.log1p(x).sum(axis=axis).A / x.shape[axis]), x.getnnz(axis=axis)
        )
        np.log1p(x.data, out=x.data)
    else:
        np.log1p(
            x / np.exp(np.log1p(x).sum(axis=axis, keepdims=True) / x.shape[axis]),
            out=x,
        )

    adata.X = x

    return None if inplace else adata
