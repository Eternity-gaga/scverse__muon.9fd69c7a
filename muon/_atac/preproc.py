from typing import Union, Optional
from warnings import warn

import numpy as np
from scipy.sparse import csr_matrix, dia_matrix, issparse

from anndata import AnnData
from mudata import MuData

from scanpy._utils import view_to_actual


# Computational methods for preprocessing


def tfidf(data: Union[AnnData, MuData], log_tf: bool=True, log_idf: bool=
    True, log_tfidf: bool=False, scale_factor: Union[int, float]=10000.0,
    inplace: bool=True, copy: bool=False, from_layer: Optional[str]=None,
    to_layer: Optional[str]=None):
    """
    Transform peak counts with TF-IDF (Term Frequency - Inverse Document Frequency).

    TF: peak counts are normalised by total number of counts per cell
    DF: total number of counts for each peak
    IDF: number of cells divided by DF

    By default, log(TF) * log(IDF) is returned.

    Parameters
    ----------
    data
            AnnData object with peak counts or multimodal MuData object with 'atac' modality.
    log_idf
            Log-transform IDF term (True by default).
    log_tf
            Log-transform TF term (True by default).
    log_tfidf
            Log-transform TF*IDF term (False by default).
            Can only be used when log_tf and log_idf are False.
    scale_factor
            Scale factor to multiply the TF-IDF matrix by (1e4 by default).
    inplace
            If to modify counts in the AnnData object (True by default).
    copy
            If to return a copy of the AnnData object or the 'atac' modality (False by default).
            Not compatible with inplace=False.
    from_layer
            Layer to use counts (AnnData.layers[from_layer])
            instead of AnnData.X used by default.
    to_layer
            Layer to save transformed counts to (AnnData.layers[to_layer])
            instead of AnnData.X used by default.
            Not compatible with inplace=False.
    """
    if not inplace and copy:
        raise ValueError("Cannot use copy=True with inplace=False")
    if not inplace and to_layer is not None:
        raise ValueError("Cannot use to_layer with inplace=False")
    
    if isinstance(data, AnnData):
        adata = data
    elif isinstance(data, MuData) and "atac" in data.mod:
        adata = data.mod["atac"]
    else:
        raise TypeError("Expected AnnData or MuData object with 'atac' modality")
    
    if copy:
        adata = adata.copy()
    
    # Get the count matrix
    X = adata.layers[from_layer] if from_layer is not None else adata.X
    
    # Convert to sparse matrix if not already
    if not issparse(X):
        X = csr_matrix(X)
    
    # Calculate TF (term frequency)
    tf = X.astype(np.float64)
    tf = tf.multiply(1 / tf.sum(axis=1))
    
    # Calculate IDF (inverse document frequency)
    n_cells = X.shape[0]
    df = np.array(X.astype(bool).sum(axis=0)).flatten()
    idf = np.log(n_cells / (df + 1)) + 1
    
    # Apply log transformations
    if log_tf:
        tf.data = np.log(tf.data) + 1
    if log_idf:
        idf = np.log(idf)
    
    # Calculate TF-IDF
    tfidf_matrix = tf.multiply(idf)
    
    if log_tfidf:
        if log_tf or log_idf:
            raise ValueError("log_tfidf can only be True when both log_tf and log_idf are False")
        tfidf_matrix.data = np.log(tfidf_matrix.data)
    
    # Scale the matrix
    tfidf_matrix = tfidf_matrix * scale_factor
    
    # Store the result
    if to_layer is not None:
        adata.layers[to_layer] = tfidf_matrix
    else:
        adata.X = tfidf_matrix
    
    return adata if copy else None


def binarize(data: Union[AnnData, MuData]):
    """
    Transform peak counts to the binary matrix (all the non-zero values become 1).

    Parameters
    ----------
    data
            AnnData object with peak counts or multimodal MuData object with 'atac' modality.
    """
    if isinstance(data, AnnData):
        adata = data
    elif isinstance(data, MuData) and "atac" in data.mod:
        adata = data.mod["atac"]
    else:
        raise TypeError("Expected AnnData or MuData object with 'atac' modality")

    if issparse(adata.X):
        # Sparse matrix
        adata.X.data[adata.X.data != 0] = 1
    else:
        adata.X[adata.X != 0] = 1


def scopen(
    data: Union[AnnData, MuData],
    n_components: int = 30,
    max_iter: int = 500,
    min_rho: float = 0.0,
    max_rho: float = 0.5,
    alpha: int = 1,
    verbose: bool = False,
):
    """
    Run scOpen (Li et al., 2019, https://doi.org/10.1101/865931) on the count matrix

    This function follows the original implementation of the main method
    (https://github.com/CostaLab/scopen/blob/master/scopen/Main.py)
    adapting it for AnnDaata and MuData formats.

    Parameters
    ----------
    data
            AnnData object with peak counts or multimodal MuData object with 'atac' modality.
    """
    if isinstance(data, AnnData):
        adata = data
    elif isinstance(data, MuData) and "atac" in data.mod:
        adata = data.mod["atac"]
    else:
        raise TypeError("Expected AnnData or MuData object with 'atac' modality")

    try:
        import time
        from scopen.MF import non_negative_factorization
    except ImportError:
        raise ImportError(
            "scOpen is not available. Install scOpen from PyPI (`pip install scopen`) \
            or from GitHub (`pip install git+https://github.com/CostaLab/scopen`)"
        )

    start = time.time()

    data = adata.X.T
    # Make a dense matrix if it's sparse
    if callable(getattr(data, "toarray", None)):
        data = data.toarray()

    data = np.greater(data, 0)

    (m, n) = data.shape

    n_open_regions = np.log10(data.sum(axis=0))
    max_n_open_regions = np.max(n_open_regions)
    min_n_open_regions = np.min(n_open_regions)

    print(f"Number of peaks: {m}\nNumber of cells: {n}")
    print(f"Number of non-zeros before imputation: {np.count_nonzero(data)}")

    rho = min_rho + (max_rho - min_rho) * (max_n_open_regions - n_open_regions) / (
        max_n_open_regions - min_n_open_regions
    )

    data = data[:, :] * (1 / (1 - rho))

    # Run bounded non-negative matrix factorisation
    w_hat, h_hat, _ = non_negative_factorization(
        X=data, n_components=n_components, alpha=alpha, max_iter=max_iter, verbose=int(verbose)
    )

    del data

    # Calculate imputed matrix
    m_hat = np.dot(w_hat, h_hat)
    np.clip(m_hat, 0, 1, out=m_hat)

    # Save results in the AnnData object
    adata.obsm["X_scopen"] = h_hat.T
    adata.varm["scopen"] = w_hat
    adata.X = m_hat.T

    # Output time stats
    secs = time.time() - start
    m, s = divmod(secs, 60)
    h, m = divmod(m, 60)
    print("[total time: ", "%dh %dm %ds" % (h, m, s), "]")
