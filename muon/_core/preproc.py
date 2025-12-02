from typing import Union, Callable, Optional, Sequence, Dict, Iterable, Literal
from functools import reduce
import warnings
from itertools import repeat

import numpy as np
from scipy.sparse import (
    csr_matrix,
    issparse,
    SparseEfficiencyWarning,
    linalg,
    isspmatrix_csc,
    isspmatrix_csr,
    isspmatrix_coo,
)
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.utils import check_random_state

from anndata import AnnData
import scanpy
from scanpy import logging
from scanpy.tools._utils import _choose_representation
from umap.distances import euclidean
from umap.sparse import sparse_euclidean, sparse_jaccard
from umap.umap_ import nearest_neighbors
from numba import njit, prange

from packaging.version import Version

if Version(scanpy.__version__) < Version("1.10"):
    from scanpy.neighbors import _compute_connectivities_umap
else:
    from scanpy.neighbors._connectivity import umap as _compute_connectivities_umap

from mudata import MuData

# Computational methods for preprocessing

_euclidean = njit(euclidean.py_func, inline="always", fastmath=True)
_sparse_euclidean = njit(sparse_euclidean.py_func, inline="always")
_sparse_jaccard = njit(sparse_jaccard.py_func, inline="always")


@njit
def _jaccard_euclidean_metric(
    x: int,
    y: int,
    X: np.ndarray,
    neighbors_indices: np.ndarray,
    neighbors_indptr: np.ndarray,
    neighbors_data: np.ndarray,
    N: int,
    bbox_norm: float,
):
    x = int(x[0])  # this is for compatibility with pynndescent
    y = int(y[0])  # pynndescent converts the data to float32
    if x == y:
        return N + 1.0

    from_inds = neighbors_indices[neighbors_indptr[x] : neighbors_indptr[x + 1]]
    from_data = neighbors_data[neighbors_indptr[x] : neighbors_indptr[x + 1]]
    to_inds = neighbors_indices[neighbors_indptr[y] : neighbors_indptr[y + 1]]
    to_data = neighbors_data[neighbors_indptr[y] : neighbors_indptr[y + 1]]
    jac = _sparse_jaccard(from_inds, from_data, to_inds, to_data)

    if jac < 1.0:
        return (N - jac * N) + (bbox_norm - _euclidean(X[x, :], X[y, :])) / bbox_norm
    else:
        return N + 1.0


@njit
def _jaccard_sparse_euclidean_metric(
    x: int,
    y: int,
    X_indices: np.ndarray,
    X_indptr: np.ndarray,
    X_data: np.ndarray,
    neighbors_indices: np.ndarray,
    neighbors_indptr: np.ndarray,
    neighbors_data: np.ndarray,
    N: int,
    bbox_norm: float,
):
    x = int(x[0])  # this is for compatibility with pynndescent
    y = int(y[0])  # pynndescent converts the data to float32
    if x == y:
        return N + 1.0

    from_inds = X_indices[X_indptr[x] : X_indptr[x + 1]]
    from_data = X_data[X_indptr[x] : X_indptr[x + 1]]
    to_inds = X_indices[X_indptr[y] : X_indptr[y + 1]]
    to_data = X_data[X_indptr[y] : X_indptr[y + 1]]
    jac = _sparse_jaccard(from_inds, from_data, to_inds, to_data)

    if jac < 1.0:
        euclidean = _sparse_euclidean(from_inds, from_data, to_inds, to_data)
        return (N - jac * N) + (bbox_norm - euclidean) / bbox_norm
    else:
        return N + 1.0


@njit(parallel=True)
def _sparse_csr_fast_knn_(
    N: int, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray, n_neighbors: int
):
    knn_indptr = np.arange(N * n_neighbors, step=n_neighbors, dtype=indptr.dtype)
    knn_indices = np.zeros((N * n_neighbors,), dtype=indices.dtype)
    knn_data = np.zeros((N * n_neighbors,), dtype=data.dtype)

    for i in prange(indptr.size - 1):
        start = indptr[i]
        end = indptr[i + 1]
        cols = indices[start:end]
        rowdata = data[start:end]

        # would like to use argpartition, but not supported by numba
        idx = np.argsort(rowdata)
        startidx = i * n_neighbors
        endidx = (i + 1) * n_neighbors
        # numba's parallel loops only support reductions, not assignment
        knn_indices[startidx:endidx] += cols[idx[:n_neighbors]]
        knn_data[startidx:endidx] += rowdata[idx[:n_neighbors]]
    return knn_data, knn_indices, knn_indptr


# numba doesn't know about SciPy
def _sparse_csr_fast_knn(X: csr_matrix, n_neighbors: int):
    data, indices, indptr = _sparse_csr_fast_knn_(
        X.shape[0], X.indptr, X.indices, X.data, n_neighbors
    )
    indptr = np.concatenate((indptr, (indices.size,)))
    return csr_matrix((data, indices, indptr), X.shape)


@njit(parallel=True)
def _sparse_csr_ptp_(N: int, indptr: np.ndarray, indices: np.ndarray, data: np.ndarray):
    minelems = np.zeros((N,), dtype=data.dtype)
    maxelems = np.zeros((N,), dtype=data.dtype)
    for row in range(indptr.size - 1):
        cols = indices[indptr[row] : indptr[row + 1]]
        minelems[cols] = np.minimum(minelems[cols], data[indices[indptr[row] : indptr[row + 1]]])
        maxelems[cols] = np.maximum(maxelems[cols], data[indices[indptr[row] : indptr[row + 1]]])
    return maxelems - minelems


def _sparse_csr_ptp(X: csr_matrix):
    return _sparse_csr_ptp_(X.shape[1], X.indptr, X.indices, X.data)


def _make_slice_intervals(idx, maxsize=10000):
    bins = np.concatenate(((-1,), np.where(np.diff(idx) > 1)[0], (idx.size - 1,)))
    allstarts, allstops = [], []
    for start, stop in zip(bins[:-1] + 1, bins[1:]):
        size = stop - start
        if size > maxsize:
            nbins = size // maxsize
            starts = np.arange(nbins) * maxsize + start
            stops = np.concatenate((starts[1:], (size,)))
            allstarts.append(starts)
            allstops.append(stops)
        else:
            allstarts.append((start,))
            allstops.append((stop,))
    return np.concatenate(allstarts), np.concatenate(allstops)


def _l2norm(
    adata: AnnData, rep: Optional[Union[Iterable[str], str]] = None, n_pcs: Optional[int] = 0
):
    X = _choose_representation(adata=adata, use_rep=rep, n_pcs=n_pcs)
    sparse_X = issparse(X)
    if sparse_X:
        X_norm = linalg.norm(X, ord=2, axis=1)
        norm = X / np.expand_dims(X_norm, axis=1)
        if not issparse(norm):
            norm = csr_matrix(norm)
        norm.data[~np.isfinite(norm.data)] = 0
    else:
        norm = X / np.linalg.norm(X, ord=2, axis=1, keepdims=True)
        norm[~np.isfinite(norm)] = 0
    X.astype(norm.dtype, copy=False)
    if sparse_X and (isspmatrix_csc(X) or isspmatrix_csr(X) or isspmatrix_coo(X)):
        X.data[:] = norm.data[:]
    else:
        X[:] = norm


def l2norm(
    mdata: Union[MuData, AnnData],
    mod: Optional[Union[Iterable[str], str]] = None,
    rep: Optional[Union[Iterable[str], str]] = None,
    n_pcs: Optional[Union[Iterable[int], int]] = 0,
    copy: bool = False,
) -> Optional[Union[MuData, AnnData]]:
    """
    Normalize observations to unit L2 norm.

    Args:
        mdata: The MuData or AnnData object to normalize.
        mod: If ``mdata`` is a MuData object, this specifies the modalities to normalize.
            ``None`` indicates all modalities.
        rep: The representation to normalize. ``X`` or any key for ``.obsm`` is valid. If
            ``None``, the representation is chosen automatically. If ``mdata`` is a MuData
            object and this is not an iterable, the given representation will be used for
            all modalities.
        n_pcs: The number of principal components to use. This affects the result only if
            a PCA representation is being normalized. If ``mdata`` is a MuData object and
            this is not an iterable, the given number will be used for all modalities.
        copy: Return a copy instead of writing to `mdata`.

    Returns: Depending on ``copy``, returns or updates ``mdata``.
    """
    if isinstance(mdata, AnnData):
        if rep is not None and not isinstance(rep, str):
            it = iter(rep)
            rep = next(it)
            try:
                next(it)
            except StopIteration:
                pass
            else:
                raise RuntimeError("If 'rep' is an Iterable, it must have length 1")
        if n_pcs is not None and isinstance(n_pcs, Iterable):
            it = iter(n_pcs)
            n_pcs = next(it)
            try:
                next(it)
            except StopIteration:
                pass
            else:
                raise RuntimeError("If 'n_pcs' is an Iterable, it must have length 1")
        if copy:
            mdata = mdata.copy()
        _l2norm(mdata, rep, n_pcs)
    else:
        if mod is None:
            mod = mdata.mod.keys()
        elif isinstance(mod, str):
            mod = [mod]
        if rep is None or isinstance(rep, str):
            rep = repeat(rep)
        if n_pcs is None or isinstance(n_pcs, int):
            n_pcs = repeat(n_pcs)
        if copy:
            mdata = mdata.copy()
        for m, r, n in zip(mod, rep, n_pcs):
            _l2norm(mdata.mod[m], r, n)

    return mdata if copy else None


def neighbors(mdata: MuData, n_neighbors: Optional[int]=None,
    n_bandwidth_neighbors: int=20, n_multineighbors: int=200, neighbor_keys:
    Optional[Dict[str, Optional[str]]]=None, metric: Literal['euclidean',
    'braycurtis', 'canberra', 'chebyshev', 'cityblock', 'correlation',
    'cosine', 'dice', 'hamming', 'jaccard', 'jensenshannon', 'kulsinski',
    'mahalanobis', 'matching', 'minkowski', 'rogerstanimoto', 'russellrao',
    'seuclidean', 'sokalmichener', 'sokalsneath', 'sqeuclidean',
    'wminkowski', 'yule']='euclidean', low_memory: Optional[bool]=None,
    key_added: Optional[str]=None, weight_key: Optional[str]='mod_weight',
    add_weights_to_modalities: bool=False, eps: float=0.0001, copy: bool=
    False, random_state: Optional[Union[int, np.random.RandomState]]=42
    ) ->Optional[MuData]:
    """
    Multimodal nearest neighbor search.

    This implements the multimodal nearest neighbor method of Hao et al. and Swanson et al. The neighbor search
    efficiency on this heavily relies on UMAP. In particular, you may want to decrease n_multineighbors for large
    data set to avoid excessive peak memory use. Note that to achieve results as close as possible to the Seurat
    implementation, observations must be normalized to unit L2 norm (see :func:`l2norm`) prior to running per-modality
    nearest-neighbor search.

    References:
        Hao et al, 2020 (`doi:10.1101/2020.10.12.335331 <https://dx.doi.org/10.1101/2020.10.12.335331>`_)
        Swanson et al, 2020 (`doi:10.1101/2020.09.04.283887 <https://dx.doi.org/10.1101/2020.09.04.283887>`_)

    Args:
        mdata: MuData object. Per-modality nearest neighbor search must have already been performed for all modalities
            that are to be used for multimodal nearest neighbor search.
        n_neighbors: Number of nearest neighbors to find. If ``None``, will be set to the arithmetic mean of per-modality
            neighbors.
        n_bandwidth_neighbors: Number of nearest neighbors to use for bandwidth selection.
        n_multineighbors: Number of nearest neighbors in each modality to consider as candidates for multimodal nearest
            neighbors. Only points in the union of per-modality nearest neighbors are candidates for multimodal nearest
            neighbors. This will use the same metric that was used for the nearest neighbor search in the respective modality.
        neighbor_keys: Keys in .uns where per-modality neighborhood information is stored. Defaults to ``"neighbors"``.
            If set, only the modalities present in ``neighbor_keys`` will be used for multimodal nearest neighbor search.
        metric: Distance measure to use. This will only be used in the final step to search for nearest neighbors in the set
            of candidates.
        low_memory: Whether to use the low-memory implementation of nearest-neighbor descent. If not set, will default to True
            if the data set has more than 50 000 samples.
        key_added: If not specified, the multimodal neighbors data is stored in ``.uns["neighbors"]``, distances and
            connectivities are stored in ``.obsp["distances"]`` and ``.obsp["connectivities"]``, respectively. If specified, the
            neighbors data is added to ``.uns[key_added]``, distances are stored in ``.obsp[key_added + "_distances"]`` and
            connectivities in ``.obsp[key_added + "_connectivities"]``.
        weight_key: Weight key to add to each modality's ``.obs`` or to ``mdata.obs``. By default, it is ``"mod_weight"``.
        add_weights_to_modalities: If to add weights to individual modalities. By default, it is ``False``
            and the weights will be added to ``mdata.obs``.
        eps: Small number to avoid numerical errors.
        copy: Return a copy instead of writing to ``mdata``.
        random_state: Random seed.

    Returns: Depending on ``copy``, returns or updates ``mdata``. Cell-modality weights will be stored in
        ``.obs["modality_weight"]`` separately for each modality.
    """
    if copy:
        mdata = mdata.copy()
    
    random_state = check_random_state(random_state)
    
    if neighbor_keys is None:
        neighbor_keys = {mod: "neighbors" for mod in mdata.mod}
    else:
        neighbor_keys = {mod: key if key is not None else "neighbors" 
                        for mod, key in neighbor_keys.items()}
    
    # Get per-modality neighbor information
    mod_neighbors = {}
    mod_distances = {}
    mod_connectivities = {}
    mod_n_neighbors = []
    
    for mod, key in neighbor_keys.items():
        if key not in mdata.mod[mod].uns:
            raise ValueError(f"Modality {mod} does not have neighbor information in .uns['{key}']")
        
        neighbors_info = mdata.mod[mod].uns[key]
        mod_neighbors[mod] = neighbors_info['indices']
        mod_distances[mod] = neighbors_info['distances']
        mod_connectivities[mod] = neighbors_info['connectivities']
        mod_n_neighbors.append(neighbors_info['params']['n_neighbors'])
    
    # Set default n_neighbors if not provided
    if n_neighbors is None:
        n_neighbors = int(np.mean(mod_n_neighbors))
    
    # Determine low memory mode
    if low_memory is None:
        low_memory = mdata.n_obs > 50000
    
    # Compute weights for each modality
    weights = {}
    for mod in neighbor_keys:
        # Compute bandwidth using n_bandwidth_neighbors
        bandwidth = np.mean(mod_distances[mod][:, :n_bandwidth_neighbors], axis=1)
        bandwidth = np.maximum(bandwidth, eps)
        
        # Compute weights using Gaussian kernel
        weights[mod] = np.exp(-mod_distances[mod][:, :n_multineighbors]**2 / 
                             (2 * bandwidth[:, None]**2))
        weights[mod] = np.sum(weights[mod], axis=1)
    
    # Normalize weights across modalities
    total_weight = sum(weights.values())
    for mod in weights:
        weights[mod] = weights[mod] / total_weight
    
    # Store weights
    if add_weights_to_modalities:
        for mod in weights:
            mdata.mod[mod].obs[weight_key] = weights[mod]
    else:
        for mod in weights:
            mdata.obs[f"{mod}_{weight_key}"] = weights[mod]
    
    # Combine nearest neighbors from all modalities
    all_neighbors = []
    for mod in neighbor_keys:
        all_neighbors.append(mod_neighbors[mod][:, :n_multineighbors])
    all_neighbors = np.unique(np.concatenate(all_neighbors, axis=1))
    
    # Get the union of candidate neighbors
    candidate_neighbors = np.unique(all_neighbors)
    
    # Compute final distances using the specified metric
    X = _choose_representation(mdata, use_rep=None)
    distances = cdist(X, X[candidate_neighbors], metric=metric)
    
    # Find nearest neighbors among candidates
    knn_indices = np.argpartition(distances, n_neighbors-1, axis=1)[:, :n_neighbors]
    knn_indices = candidate_neighbors[knn_indices]
    knn_distances = np.take_along_axis(distances, 
                                      np.argpartition(distances, n_neighbors-1, axis=1)[:, :n_neighbors],
                                      axis=1)
    
    # Sort neighbors by distance
    sorted_idx = np.argsort(knn_distances, axis=1)
    knn_indices = np.take_along_axis(knn_indices, sorted_idx, axis=1)
    knn_distances = np.take_along_axis(knn_distances, sorted_idx, axis=1)
    
    # Compute connectivities
    connectivities = _compute_connectivities_umap(
        knn_indices, 
        knn_distances, 
        mdata.n_obs, 
        n_neighbors
    )
    
    # Store results
    neighbors_dict = {
        'params': {
            'n_neighbors': n_neighbors,
            'method': 'umap',
            'metric': metric,
            'n_pcs': None,
            'use_rep': None
        },
        'indices': knn_indices,
        'distances': knn_distances,
        'connectivities': connectivities
    }
    
    if key_added is None:
        key_added = "neighbors"
        dist_key = "distances"
        conn_key = "connectivities"
    else:
        dist_key = f"{key_added}_distances"
        conn_key = f"{key_added}_connectivities"
    
    mdata.uns[key_added] = neighbors_dict
    mdata.obsp[dist_key] = csr_matrix(
        (knn_distances.ravel(), 
         knn_indices.ravel(), 
         np.arange(0, knn_distances.size + 1, knn_distances.shape[1])),
        shape=(mdata.n_obs, mdata.n_obs)
    )
    mdata.obsp[conn_key] = connectivities
    
    return mdata if copy else None


# Utility functions: intersecting observations


def intersect_obs(mdata: MuData):
    """
    Subset observations (samples or cells) in-place
    taking observations present only in all modalities.

    Parameters
    ----------
    mdata: MuData
            MuData object
    """

    if mdata.isbacked:
        warnings.warn(
            "MuData object is backed. It might be required to re-read the object with `backed=False` to make the intersection work."
        )

    common_obs = reduce(np.intersect1d, [m.obs_names for m in mdata.mod.values()])

    for mod in mdata.mod:
        filter_obs(mdata.mod[mod], common_obs)

    mdata.update_obs()

    return


# Utility functions: filtering observations


def filter_obs(
    data: Union[AnnData, MuData], var: Union[str, Sequence[str]], func: Optional[Callable] = None
) -> None:
    """
    Filter observations (samples or cells) in-place
    using any column in .obs or in .X.

    Parameters
    ----------
    data: AnnData or MuData
            AnnData or MuData object
    var: str or Sequence[str]
            Column name in .obs or in .X to be used for filtering.
            Alternatively, obs_names can be provided directly.
    func
            Function to apply to the variable used for filtering.
            If the variable is of type boolean and func is an identity function,
            the func argument can be omitted.
    """

    if data.is_view:
        raise ValueError(
            "The provided adata is a view. In-place filtering does not operate on views."
        )
    if data.isbacked:
        if isinstance(data, AnnData):
            warnings.warn(
                "AnnData object is backed. The requested subset of the matrix .X will be read into memory, and the object will not be backed anymore."
            )
        else:
            warnings.warn(
                "MuData object is backed. The requested subset of the .X matrices of its modalities will be read into memory, and the object will not be backed anymore."
            )

    if isinstance(var, str):
        if var in data.obs.columns:
            if func is None:
                if data.obs[var].dtypes.name == "bool":

                    def func(x):
                        return x

                else:
                    raise ValueError(f"Function has to be provided since {var} is not boolean")
            obs_subset = func(data.obs[var].values)
        elif var in data.var_names:
            obs_subset = func(data.X[:, np.where(data.var_names == var)[0]].reshape(-1))
        else:
            raise ValueError(
                f"Column name from .obs or one of the var_names was expected but got {var}."
            )
    else:
        if func is None:
            if np.array(var).dtype == bool:
                obs_subset = np.array(var)
            else:
                obs_subset = data.obs_names.isin(var)
        else:
            raise ValueError("When providing obs_names directly, func has to be None.")

    # Subset .obs
    data._obs = data.obs[obs_subset]
    data._n_obs = data.obs.shape[0]

    # Subset .obsm
    for k, v in data.obsm.items():
        data.obsm[k] = v[obs_subset]

    # Subset .obsp
    for k, v in data.obsp.items():
        data.obsp[k] = v[obs_subset][:, obs_subset]

    if isinstance(data, AnnData):
        # Subset .X
        if data._X is not None:
            try:
                data._X = data.X[obs_subset, :]
            except TypeError:
                data._X = data.X[np.where(obs_subset)[0], :]
                # For some h5py versions, indexing arrays must have integer dtypes
                # https://github.com/h5py/h5py/issues/1847

        if data.isbacked:
            data.file.close()
            data.filename = None

        # Subset layers
        for layer in data.layers:
            data.layers[layer] = data.layers[layer][obs_subset, :]

        # Subset raw
        if data.raw is not None:
            data.raw._X = data.raw.X[obs_subset, :]
            data.raw._n_obs = data.raw.X.shape[0]

    else:
        # filter_obs() for each modality
        for m, mod in data.mod.items():
            obsmap = data.obsmap[m][obs_subset]
            obsidx = obsmap > 0
            filter_obs(mod, mod.obs_names[obsmap[obsidx] - 1])
            maporder = np.argsort(obsmap[obsidx])
            nobsmap = np.empty(maporder.size)
            nobsmap[maporder] = np.arange(1, maporder.size + 1)
            obsmap[obsidx] = nobsmap
            data.obsmap[m] = obsmap

    return


# Utility functions: filtering variables


def filter_var(
    data: Union[AnnData, MuData], var: Union[str, Sequence[str]], func: Optional[Callable] = None
):
    """
    Filter variables (features, e.g. genes) in-place
    using any column in .var or row in .X.

    Parameters
    ----------
    data: AnnData or MuData
            AnnData or MuData object
    var: str or Sequence[str]
            Column name in .var or row name in .X to be used for filtering.
            Alternatively, var_names can be provided directly.
    func
            Function to apply to the variable used for filtering.
            If the variable is of type boolean and func is an identity function,
            the func argument can be omitted.
    """

    if data.is_view:
        raise ValueError(
            "The provided adata is a view. In-place filtering does not operate on views."
        )
    if data.isbacked:
        if isinstance(data, AnnData):
            warnings.warn(
                "AnnData object is backed. The requested subset of the matrix .X will be read into memory, and the object will not be backed anymore."
            )
        else:
            warnings.warn(
                "MuData object is backed. The requested subset of the .X matrices of its modalities will be read into memory, and the object will not be backed anymore."
            )

    if isinstance(var, str):
        if var in data.var.columns:
            if func is None:
                if data.var[var].dtypes.name == "bool":

                    def func(x):
                        return x

                else:
                    raise ValueError(f"Function has to be provided since {var} is not boolean")
            var_subset = func(data.var[var].values)
        elif var in data.obs_names:
            var_subset = func(data.X[:, np.where(data.obs_names == var)[0]].reshape(-1))
        else:
            raise ValueError(
                f"Column name from .var or one of the obs_names was expected but got {var}."
            )
    else:
        if func is None:
            var_subset = var if np.array(var).dtype == bool else data.var_names.isin(var)
        else:
            raise ValueError("When providing var_names directly, func has to be None.")

    # Subset .var
    data._var = data.var[var_subset]
    data._n_vars = data.var.shape[0]

    # Subset .varm
    for k, v in data.varm.items():
        data.varm[k] = v[var_subset]

    # Subset .varp
    for k, v in data.varp.items():
        data.varp[k] = v[var_subset][:, var_subset]

    if isinstance(data, AnnData):
        # Subset .X
        try:
            data._X = data.X[:, var_subset]
        except TypeError:
            data._X = data.X[:, np.where(var_subset)[0]]
            # For some h5py versions, indexing arrays must have integer dtypes
            # https://github.com/h5py/h5py/issues/1847
        if data.isbacked:
            data.file.close()
            data.filename = None

        # Subset layers
        for layer in data.layers:
            data.layers[layer] = data.layers[layer][:, var_subset]

        # NOTE: .raw is not subsetted

    else:
        # filter_var() for each modality
        for m, mod in data.mod.items():
            varmap = data.varmap[m][var_subset]
            varidx = varmap > 0
            filter_var(mod, mod.var_names[varmap[varidx] - 1])
            maporder = np.argsort(varmap[varidx])
            nvarmap = np.empty(maporder.size)
            nvarmap[maporder] = np.arange(1, maporder.size + 1)
            varmap[varidx] = nvarmap
            data.varmap[m] = varmap

    return


# Subsampling observations


def sample_obs(
    data: Union[AnnData, MuData],
    frac: float = 0.1,
    groupby: Optional[str] = None,
    min_n: Optional[int] = None,
):
    """
    Return an object with some of the observations (subsampling).

    Parameters
    ----------
    data: AnnData or MuData
        AnnData or MuData object.
    frac: float (0.1 by default)
        A fraction of observations to return.
    groupby: str
        Categorical column in .obs that is used for prior grouping
        before sampling observations.
    min_n: int
        Return min_n observations if fraction frac of observations
        is below min_n. When groupby is not None, min_n is applied
        per group.

    Returns a view of the data.
    """
    if groupby is None:
        new_n = np.ceil(data.n_obs * frac).astype(int)
        if min_n is not None and new_n < min_n:
            new_n = min_n
        obs_indices = np.random.choice(range(data.n_obs), size=new_n, replace=False)
        return data[obs_indices]
    elif groupby not in data.obs:
        raise ValueError(f"{groupby} is not in .obs")
    elif data.obs[groupby].dtype != "category":
        raise TypeError(f".obs['{groupby}'] is not categorical")
    else:
        obs_names = []
        for cat in data.obs[groupby].cat.categories:
            view = data[data.obs[groupby] == cat]
            new_n = np.ceil(view.n_obs * frac).astype(int)
            if min_n is not None and new_n < min_n:
                new_n = min_n
            obs_names.append(np.random.choice(view.obs_names.values, size=new_n, replace=False))
        obs_names = np.concatenate(obs_names)
        return data[obs_names]
