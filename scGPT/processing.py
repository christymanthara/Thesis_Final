import anndata
import scanpy as sc
import os
import pandas as pd  # Ensure pandas handles string assignments correctly
from sklearn import decomposition
import scipy
import numpy as np


def load_and_label_scGPT(file1, file2, use_basename=True, restrict_to_known_labels=False):
    """
    Loads two AnnData files, optionally filters file2 to match labels from file1,
    assigns source labels, concatenates them, and returns the combined AnnData.
    
    Parameters:
        file1 (str): Path to the first .h5ad file (reference).
        file2 (str): Path to the second .h5ad file (potentially filtered).
        use_basename (bool): Whether to use only the file's basename as the source label.
        restrict_to_known_labels (bool): Whether to restrict file2's cells to those
                                         whose labels are found in file1.
    
    Returns:
        adata_combined (AnnData): The concatenated AnnData object.
        source1 (str): Source label for file1.
        source2 (str): Source label for file2 (after potential filtering).
    """
    adata1 = anndata.read_h5ad(file1)
    adata2 = anndata.read_h5ad(file2)
    
    #normalize the data 1
    sc.pp.normalize_total(adata1, target_sum=1e4)
    sc.pp.log1p(adata1)
    
    #normalize the data 2
    sc.pp.normalize_total(adata2, target_sum=1e4)
    sc.pp.log1p(adata2)

    # Optionally restrict adata2 to only known labels in adata1
    if restrict_to_known_labels:
        if "labels" not in adata1.obs or "labels" not in adata2.obs:
            raise ValueError("Both AnnData objects must contain 'labels' in .obs to restrict by known labels.")
        
        before_count = adata2.n_obs
        cell_mask = adata2.obs["labels"].isin(adata1.obs["labels"])
        adata2 = adata2[cell_mask].copy()
        after_count = adata2.n_obs
        
        print(f"Restricting to known labels: {before_count} → {after_count} cells in second dataset")


    # Add 'source' to obs
    if use_basename:
        source1 = os.path.splitext(os.path.basename(file1))[0]
        source2 = os.path.splitext(os.path.basename(file2))[0]
    else:
        source1 = file1
        source2 = file2

    adata1.obs["source"] = pd.Categorical([source1] * adata1.n_obs)
    adata2.obs["source"] = pd.Categorical([source2] * adata2.n_obs)

    # Concatenate datasets
    adata_combined = anndata.concat(
        [adata1, adata2],
        join="inner",
        label="batch",
        keys=[source1, source2]
    )

    return adata_combined, source1, source2