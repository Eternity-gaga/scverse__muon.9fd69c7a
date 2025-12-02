from typing import Union, Optional
from warnings import warn

import numpy as np
from scipy.sparse import csr_matrix, dia_matrix, issparse

from anndata import AnnData
from mudata import MuData

from scanpy._utils import view_to_actual


# Computational methods for preprocessing


def tfidf(
    data: Union[AnnData, MuData],
    log_tf: bool = True,
    log_idf: bool = True,
    log_tfidf: bool = False,
    scale_factor: Union[int, float] = 1e4,
    inplace: bool = True,
    copy: bool = False,
    from_layer: Optional[str] = None,
    to_layer: Optional[str] = None,
):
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
    if isinstance(data, AnnData):
        adata = data
    elif isinstance(data, MuData) and "atac" in data.mod:
        adata = data.mod["atac"]
    else:
        raise TypeError("Expected AnnData or MuData object with 'atac' modality")

    if log_tfidf and (log_tf or log_idf):
        raise AttributeError(
            "When returning log(TF*IDF), \
            applying neither log(TF) nor log(IDF) is possible."
        )

    if copy and not inplace:
        raise ValueError("`copy=True` cannot be used with `inplace=False`.")

    if to_layer is not None and not inplace:
        raise ValueError(f"`to_layer='{str(to_layer)}'` cannot be used with `inplace=False`.")

    if copy:
        adata = adata.copy()

    view_to_actual(adata)

    counts = adata.X if from_layer is None else adata.layers[from_layer]

    # Check before the computation
    if to_layer is not None and to_layer in adata.layers:
        warn(f"Existing layer '{str(to_layer)}' will be overwritten")

    if issparse(counts):
        n_peaks = np.asarray(counts.sum(axis=1)).reshape(-1)
        n_peaks = dia_matrix((1.0 / n_peaks, 0), shape=(n_peaks.size, n_peaks.size))
        # This prevents making TF dense
        tf = np.dot(n_peaks, counts)
    else:
        n_peaks = np.asarray(counts.sum(axis=1)).reshape(-1, 1)
        tf = adata.X / n_peaks

    if scale_factor is not None and scale_factor != 0 and scale_factor != 1:
        tf = tf * scale_factor
    if log_tf:
        tf = np.log1p(tf)

    idf = np.asarray(adata.shape[0] / adata.X.sum(axis=0)).reshape(-1)
    if log_idf:
        idf = np.log1p(idf)

    if issparse(tf):
        idf = dia_matrix((idf, 0), shape=(idf.size, idf.size))
        tf_idf = np.dot(tf, idf)
    else:
        tf_idf = np.dot(csr_matrix(tf), csr_matrix(np.diag(idf)))

    if log_tfidf:
        tf_idf = np.log1p(tf_idf)

    res = np.nan_to_num(tf_idf, nan=0.0)
    if not inplace:
        return res

    if to_layer is not None:
        adata.layers[to_layer] = res
    else:
        adata.X = res

    if copy:
        return adata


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


def scopen(data: Union[AnnData, MuData], n_components: int=30, max_iter:
    int=500, min_rho: float=0.0, max_rho: float=0.5, alpha: int=1, verbose:
    bool=False):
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

    # TF-IDF normalization
    tfidf_matrix = tfidf(adata, log_tf=True, log_idf=True, inplace=False)

    # Convert to dense if sparse
    if issparse(tfidf_matrix):
        tfidf_matrix = tfidf_matrix.toarray()

    # Initialize W and H matrices
    n_cells, n_peaks = tfidf_matrix.shape
    W = np.abs(np.random.randn(n_cells, n_components))
    H = np.abs(np.random.randn(n_components, n_peaks))

    # Regularization parameter
    rho = min_rho

    # NMF with regularization
    for iteration in range(max_iter):
        # Update H
        numerator = np.dot(W.T, tfidf_matrix)
        denominator = np.dot(np.dot(W.T, W), H) + rho * H + 1e-10
        H *= numerator / denominator

        # Update W
        numerator = np.dot(tfidf_matrix, H.T)
        denominator = np.dot(W, np.dot(H, H.T)) + rho * W + 1e-10
        W *= numerator / denominator

        # Update rho
        rho = min(max_rho, rho + (max_rho - min_rho) / max_iter)

        if verbose and iteration % 100 == 0:
            print(f"Iteration {iteration}, rho={rho:.4f}")

    # Impute the data
    imputed_data = np.dot(W, H)

    # Store results
    adata.obsm['X_scopen'] = W
    adata.varm['X_scopen'] = H.T
    adata.layers['scopen_imputed'] = csr_matrix(imputed_data) if issparse(adata.X) else imputed_data
