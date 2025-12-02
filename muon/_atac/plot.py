from collections import defaultdict
from typing import Union, Optional, List, Iterable, Mapping, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy.sparse import issparse
import scanpy as sc
from anndata import AnnData

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
import seaborn as sns

from mudata import MuData
from . import tools


def _average_peaks(adata: AnnData, keys: List[str], average: Optional[str],
    func: str, use_raw: bool, layer: Optional[str]):
    """Process and average peak data based on specified parameters
    
    Parameters
    ----------
    adata : AnnData
        AnnData object containing peak data
    keys : List[str]
        List of peak names/features to process
    average : Optional[str]
        Column name in adata.obs to group by for averaging
    func : str
        Aggregation function to apply ('mean', 'median', etc.)
    use_raw : bool
        Whether to use adata.raw.X
    layer : Optional[str]
        Specific layer to use instead of X
    
    Returns
    -------
    Tuple containing:
        - Processed data matrix
        - List of attribute names
        - List of temporary names (same as attribute names)
    """
    # Get the appropriate data matrix
    if use_raw and adata.raw is not None:
        x = adata.raw.X
        var_names = adata.raw.var_names
    elif layer is not None:
        x = adata.layers[layer]
        var_names = adata.var_names
    else:
        x = adata.X
        var_names = adata.var_names
    
    # Convert sparse to dense if needed
    if issparse(x):
        x = x.toarray()
    
    # Get indices of requested features
    feature_indices = [i for i, name in enumerate(var_names) if name in keys]
    x = x[:, feature_indices]
    attr_names = [var_names[i] for i in feature_indices]
    
    # Apply averaging if requested
    if average is not None and average in adata.obs.columns:
        groups = adata.obs[average].values
        unique_groups = np.unique(groups)
        group_indices = {group: np.where(groups == group)[0] for group in unique_groups}
        
        # Apply aggregation function
        if func == "mean":
            x_avg = np.array([x[group_indices[group]].mean(axis=0) for group in unique_groups])
        elif func == "median":
            x_avg = np.array([np.median(x[group_indices[group]], axis=0) for group in unique_groups])
        else:
            raise ValueError(f"Unsupported aggregation function: {func}")
        
        x = x_avg
    
    return x, attr_names, attr_names


def embedding(
    data: Union[AnnData, MuData],
    basis: str,
    color: Optional[Union[str, List[str]]] = None,
    average: Optional[str] = "total",
    func: Optional[str] = "mean",
    use_raw: bool = True,
    layer: Optional[str] = None,
    **kwargs,
):
    """
    Scatter plot in the define basis

    See sc.pl.embedding for details.
    """
    if isinstance(data, AnnData):
        adata = data
    elif isinstance(data, MuData):
        adata = data.mod["atac"]
    else:
        raise TypeError("Expected AnnData or MuData object with 'atac' modality")

    if color is not None:
        if isinstance(color, str):
            keys = [color]
        elif isinstance(color, Iterable):
            keys = color
        else:
            raise TypeError("Expected color to be a string or an iterable.")

        x, attr_names, _ = _average_peaks(
            adata=adata, keys=keys, average=average, func=func, use_raw=use_raw, layer=layer
        )
        ad = AnnData(x, obs=adata.obs, obsm=adata.obsm)
        retval = sc.pl.embedding(ad, basis=basis, color=attr_names, **kwargs)
        for aname in attr_names:
            try:
                adata.uns[f"{aname}_colors"] = ad.uns[f"{aname}_colors"]
            except KeyError:
                pass
        return retval

    else:
        return sc.pl.embedding(adata, basis=basis, use_raw=use_raw, layer=layer, **kwargs)


def pca(data: Union[AnnData, MuData], **kwargs) -> Union[Axes, List[Axes], None]:
    """
    Scatter plot for principle components

    See sc.pl.embedding for details.
    """
    return embedding(data, basis="pca", **kwargs)


def lsi(data: Union[AnnData, MuData], **kwargs) -> Union[Axes, List[Axes], None]:
    """
    Scatter plot for latent semantic indexing components

    See sc.pl.embedding for details.
    """
    return embedding(data, basis="lsi", **kwargs)


def umap(data: Union[AnnData, MuData], **kwargs) -> Union[Axes, List[Axes], None]:
    """
    Scatter plot in UMAP space

    See sc.pl.embedding for details.
    """
    return embedding(data, basis="umap", **kwargs)


def mofa(mdata: MuData, **kwargs) -> Union[Axes, List[Axes], None]:
    """
    Scatter plot in MOFA factors coordinates

    See sc.pl.embedding for details.
    """
    return embedding(mdata, "mofa", **kwargs)


def dotplot(data: Union[AnnData, MuData], var_names: Union[str, Sequence[
    str], Mapping[str, Union[str, Sequence[str]]]], groupby: Optional[Union
    [str]]=None, average: Optional[str]='total', func: Optional[str]='mean',
    use_raw: Optional[Union[bool]]=None, layer: Optional[str]=None, **kwargs):
    """
    Dotplot

    See sc.pl.embedding for details.
    """
    if isinstance(data, AnnData):
        adata = data
    elif isinstance(data, MuData):
        adata = data.mod["atac"]
    else:
        raise TypeError("Expected AnnData or MuData object with 'atac' modality")

    if isinstance(var_names, str):
        keys = [var_names]
    elif isinstance(var_names, Iterable) and not isinstance(var_names, Mapping):
        keys = list(var_names)
    else:
        keys = list(var_names.keys())

    x, attr_names, tmp_names = _average_peaks(
        adata=adata, keys=keys, average=average, func=func, use_raw=use_raw, layer=layer
    )

    ad = AnnData(x, obs=adata.obs)
    
    # Create a copy of kwargs to avoid modifying the original
    plot_kwargs = kwargs.copy()
    
    # If groupby is not specified, use the default from kwargs or None
    if groupby is None:
        groupby = plot_kwargs.pop('groupby', None)
    
    # Create the dotplot
    retval = sc.pl.dotplot(ad, var_names=attr_names, groupby=groupby, **plot_kwargs)
    
    # Clean up temporary columns if any were created
    for tmp in tmp_names:
        if tmp in adata.obs.columns:
            del adata.obs[tmp]
    
    return retval


def tss_enrichment(
    data: AnnData,
    color: Optional[Union[str]] = None,
    title: str = "TSS Enrichment",
    ax: Optional[Axes] = None,
):
    """
    Plot relative enrichment scores around a TSS.

    Parameters
    ----------
    data
        AnnData object with cell x TSS_position matrix as generated by `muon.atac.tl.tss_enrichment`.
    color
        Column name of .obs slot of the AnnData object which to group TSS signals by.
    title
        Plot title.
    ax
        A matplotlib axes object.
    """
    ax = ax or plt.gca()

    if color is not None:
        if isinstance(color, str):
            color = [color]

        groups = data.obs.groupby(color)

        for name, group in groups:
            ad = data[group.index]
            _tss_enrichment_single(ad, ax, label=name)
    else:
        _tss_enrichment_single(data, ax)

    # TODO Not sure how to best deal with plot returning/showing
    ax.set_title(title)
    ax.set_xlabel("Distance from TSS, bp")
    ax.set_ylabel("Average TSS enrichment score")
    if color:
        ax.legend(loc="upper right", title=", ".join(color))
    plt.show()
    return None


def _tss_enrichment_single(data: AnnData, ax: Axes, sd: bool=False, *args,
    **kwargs):
    """Plot TSS enrichment scores for a single group of cells.
    
    Parameters
    ----------
    data
        AnnData object with cell x TSS_position matrix
    ax
        Matplotlib axes to plot on
    sd
        Whether to show standard deviation bands
    *args, **kwargs
        Additional arguments passed to plotting function
    """
    # Get the TSS enrichment scores matrix
    if issparse(data.X):
        scores = data.X.toarray()
    else:
        scores = data.X
    
    # Calculate mean and optionally standard deviation
    mean_scores = np.mean(scores, axis=0)
    positions = np.arange(len(mean_scores)) - (len(mean_scores) // 2)
    
    # Plot the mean line
    ax.plot(positions, mean_scores, *args, **kwargs)
    
    # Optionally plot standard deviation bands
    if sd and scores.shape[0] > 1:
        std_scores = np.std(scores, axis=0)
        ax.fill_between(
            positions,
            mean_scores - std_scores,
            mean_scores + std_scores,
            alpha=0.2,
            **kwargs
        )


def fragment_histogram(
    data: Union[AnnData, MuData],
    region: str = "chr1-1-2000000",
    groupby: Optional[Union[str]] = None,
    barcodes: Optional[str] = None,
    show: Optional[bool] = None,
    save: Union[str, bool, None] = None,
):
    """
    Plot Histogram of Fragment lengths within specified region.
    Parameters
    ----------
    data
        AnnData object with peak counts or multimodal MuData object with 'atac' modality.
    region
        Region to plot. Specified with the format `chr1:1-2000000` or`chr1-1-2000000`.
    groupby
        Column name(s) of .obs slot of the AnnData object according to which the plot is split.
    barcodes
        Column name of .obs slot of the AnnData object
        with barcodes corresponding to the ones in the fragments file.
    show
        Show the plot, do not return axis.
    save
        If `True` or a `str`, save the figure.
        A string is appended to the default filename.
        Infer the filetype if ending on {`'.pdf'`, `'.png'`, `'.svg'`}.
    """
    from scanpy.plotting._utils import savefig_or_show

    if isinstance(data, AnnData):
        adata = data
    elif isinstance(data, MuData):
        adata = data.mod["atac"]
    else:
        raise TypeError("Expected AnnData or MuData object with 'atac' modality")

    fragment_path = adata.uns["files"]["fragments"]
    fragments = tools.fetch_regions_to_df(fragment_path=fragment_path, features=region)

    fragments["length"] = fragments.End - fragments.Start
    fragments.set_index(keys="Cell", inplace=True)
    if barcodes and barcodes in adata.obs.columns:
        fragments = fragments.join(adata.obs.set_index(barcodes), how="right")
    else:
        fragments = fragments.join(adata.obs, how="right")

    # Handle sns.distplot deprecation and sns.histplot addition
    hist = sns.histplot if hasattr(sns, "histplot") else sns.distplot

    binwidth = 5
    if hasattr(sns, "histplot"):
        kwargs = {"binwidth": binwidth}
    else:
        n_bins = int(np.ceil(fragments.length.max() / binwidth))
        kwargs = {"bins": n_bins, "kde": False}

    if groupby is not None:
        if isinstance(groupby, str):
            groupby = [groupby]
        if len(groupby) > 2:
            raise ValueError("Maximum 2 categories in groupby")
        elif len(groupby) == 2:
            g = sns.FacetGrid(fragments, col=groupby[0], row=groupby[1], sharey=False)
        elif len(groupby) == 1:
            g = sns.FacetGrid(fragments, col=groupby[0], sharey=False)
        g.map(hist, "length", **kwargs)
        g.set_xlabels("Fragment length (bp)")
    else:
        # Handle sns.distplot deprecation and sns.histplot addition
        g = hist(fragments.length, **kwargs)
        g.set_xlabel("Fragment length (bp)")
    g.set(xlim=(0, 1000))

    savefig_or_show("fragment_histogram_", show=show, save=save)
