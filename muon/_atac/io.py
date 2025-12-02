from os import PathLike
from typing import Optional
from warnings import warn

import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData


def read_10x_h5(filename: PathLike, atac_only: bool = True, *args, **kwargs) -> AnnData:
    adata = sc.read_10x_h5(filename, gex_only=False, *args, **kwargs)
    if atac_only:
        adata = adata[:, list(map(lambda x: x == "Peaks", adata.var["feature_types"]))]
    return adata


def read_10x_mtx(filename: PathLike, atac_only: bool = True, *args, **kwargs) -> AnnData:
    adata = sc.read_10x_mtx(filename, gex_only=False, *args, **kwargs)
    if atac_only:
        adata = adata[:, list(map(lambda x: x == "Peaks", adata.var["feature_types"]))]
    return adata


def read_snap(filename: PathLike, matrix: str, bin_size: Optional[int]=None):
    """
    Read a matrix from a .snap file.

    Parameters
    ----------
    filename : str
            Path to .snap file.
    matrix : str
            Count matrix to be read, which can be
            - cell-by-peak ('peaks', 'PM'),
            - cell-by-gene ('genes', 'GM'),
            - cell-by-bin matrix ('bins', 'AM').
            In the latter case `bin_size` has to be provided.
    bin_size : Optional[int]
            Bin size, only relevant and necessary when cells x bins matrix (AM) is read.
    """
    import snaptools as snap
    
    # Validate matrix type
    matrix = matrix.lower()
    if matrix in ['peaks', 'pm']:
        matrix_type = 'PM'
    elif matrix in ['genes', 'gm']:
        matrix_type = 'GM'
    elif matrix in ['bins', 'am']:
        if bin_size is None:
            raise ValueError("bin_size must be provided when reading bins matrix")
        matrix_type = 'AM'
    else:
        raise ValueError(f"Unknown matrix type: {matrix}. Must be one of: 'peaks', 'PM', 'genes', 'GM', 'bins', 'AM'")
    
    # Read the matrix from snap file
    if matrix_type == 'AM':
        adata = snap.read_snap_to_anndata(filename, matrix_type, bin_size=bin_size)
    else:
        adata = snap.read_snap_to_anndata(filename, matrix_type)
    
    return adata
