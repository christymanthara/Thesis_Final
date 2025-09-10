import anndata
import scanpy as sc
import os
import pandas as pd  # Ensure pandas handles string assignments correctly
from sklearn import decomposition
import scipy
import numpy as np

def load_and_preprocess_multi_embedder(file1, file2, label_column="labels", use_basename=True, save=False, split_output=False):
    """
    Loads two AnnData files, assigns source labels, filters matching cells based on a given column,
    concatenates them, filters genes, and prepares data for multiple embedding methods.
    
    The original .uns metadata (name, organism, source_file, tissue, year) is stored in .obs
    for each cell, allowing easy recovery when splitting datasets later.
    
    Parameters:
    -----------
    file1, file2 : str
        Paths to the two h5ad files
    label_column : str
        Column name to use for filtering matching cells
    use_basename : bool
        Whether to use basename for source labels
    save : bool
        If True, saves the processed files
    split_output : bool
        If True, returns (adata1, adata2) tuple instead of combined dataset
    
    Returns:
    --------
    AnnData with metadata stored in .obs columns:
    - source: Source dataset identifier
    - dataset_name: Original 'name' from .uns
    - dataset_organism: Original 'organism' from .uns  
    - dataset_source_file: Original 'source_file' from .uns
    - dataset_tissue: Original 'tissue' from .uns
    - dataset_year: Original 'year' from .uns
    """
    
    # Load the datasets
    if isinstance(file1, str):
        adata = anndata.read_h5ad(file1)
        file_path = file1
    else:
        adata = file1
        file1 = "File1"
    
    if isinstance(file2, str):
        new = anndata.read_h5ad(file2)
        file_path = file2
    else:
        new = file2
        file2 = "File2"
    
    print(f"📦 Available keys in before preprocessing file 1:")
    print(list(adata.uns.keys()) if hasattr(adata, 'uns') else "No 'uns' attribute")
    
    print(f"📦 Available keys in before preprocessing file 2:")
    print(list(new.uns.keys()) if hasattr(new, 'uns') else "No 'uns' attribute")

    # Debug print to check file paths
    print(f"file1 path: {file1}")
    print(f"file2 path: {file2}")

    adata.layers['original_X'] = adata.X.copy() 
    new.layers['original_X'] = new.X.copy()
    
    # Extract just the filename before ".h5ad"
    def extract_filename(path):
        filename = os.path.basename(path)  # Get file name
        return filename.rsplit('.h5ad', 1)[0]  # Remove the extension

    # Store original source names for later splitting
    source1_name = extract_filename(file1) if use_basename else file1
    source2_name = extract_filename(file2) if use_basename else file2

    # STORE ORIGINAL .uns METADATA IN .obs FOR EACH CELL
    # This allows easy recovery when splitting datasets later
    
    # Define the metadata keys to preserve
    metadata_keys = ['name', 'organism', 'source_file', 'tissue', 'year']
    
    # Add metadata from file1 to each cell in adata
    for key in metadata_keys:
        if key in adata.uns:
            # Handle both scalar and array values
            value = adata.uns[key]
            if hasattr(value, '__len__') and not isinstance(value, str):
                # If it's an array/list, take the first value or unique value
                unique_vals = np.unique(value) if hasattr(value, '__iter__') else [value]
                if len(unique_vals) == 1:
                    adata.obs[f'dataset_{key}'] = unique_vals[0]
                else:
                    # If multiple unique values, store as string representation
                    adata.obs[f'dataset_{key}'] = str(value)
            else:
                # Scalar value
                adata.obs[f'dataset_{key}'] = value
        else:
            adata.obs[f'dataset_{key}'] = 'unknown'
    
    # Add metadata from file2 to each cell in new
    for key in metadata_keys:
        if key in new.uns:
            # Handle both scalar and array values
            value = new.uns[key]
            if hasattr(value, '__len__') and not isinstance(value, str):
                # If it's an array/list, take the first value or unique value
                unique_vals = np.unique(value) if hasattr(value, '__iter__') else [value]
                if len(unique_vals) == 1:
                    new.obs[f'dataset_{key}'] = unique_vals[0]
                else:
                    # If multiple unique values, store as string representation
                    new.obs[f'dataset_{key}'] = str(value)
            else:
                # Scalar value
                new.obs[f'dataset_{key}'] = value
        else:
            new.obs[f'dataset_{key}'] = 'unknown'

    # Add source labels
    adata.obs["source"] = pd.Categorical([source1_name] * adata.n_obs)
    new.obs["source"] = pd.Categorical([source2_name] * new.n_obs)

    # Debug print to check source labels and metadata
    print("Unique source labels in adata:", adata.obs["source"].unique())
    print("Unique source labels in new:", new.obs["source"].unique())
    print("Dataset metadata columns added:", [col for col in adata.obs.columns if col.startswith('dataset_')])
    
    # Filter new data: keep only cells whose label_column values exist in adata
    if label_column in new.obs and label_column in adata.obs:
        cell_mask = new.obs[label_column].isin(adata.obs[label_column])
        new = new[cell_mask].copy()

    # Concatenate the two datasets
    full = adata.concatenate(new)
    full.layers['original_X'] = full.X.copy()

    # Filter genes with at least 1 count
    sc.pp.filter_genes(full, min_counts=1)

    # PRESERVE RAW COUNTS in .X for scVI/scANVI
    if not np.issubdtype(full.X.dtype, np.integer):
        print("Warning: Converting X to integer counts")
        full.X = full.X.astype(int)

    # Create normalized layer for scGPT, UCE, etc.
    adata_norm = full.copy()
    adata_norm.X = adata_norm.X.astype(float)
    sc.pp.normalize_per_cell(adata_norm, counts_per_cell_after=1_000_000)
    sc.pp.log1p(adata_norm)
    
    # Store normalized data in layers
    full.layers['normalized'] = adata_norm.X.copy()

    # Create standardized layer for traditional ML methods
    adata_std = adata_norm.copy()
    if scipy.sparse.issparse(adata_std.X):
        adata_std.X = adata_std.X.toarray()
    
    # Standardize with NaN handling
    means = adata_std.X.mean(axis=0)
    stds = adata_std.X.std(axis=0)
    stds[stds == 0] = 1.0
    
    adata_std.X -= means
    adata_std.X /= stds
    adata_std.X = np.nan_to_num(adata_std.X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Store standardized data in layers
    full.layers['standardized'] = adata_std.X.copy()

    # Compute PCA and store in obsm
    full.obsm["X_pca"] = decomposition.PCA(n_components=50).fit_transform(adata_std.X)

    # Optional: Add batch information for scVI
    full.obs['batch'] = full.obs['source'].copy()

    print(f"📦 Metadata preserved in .obs columns:")
    metadata_cols = [col for col in full.obs.columns if col.startswith('dataset_')]
    for col in metadata_cols:
        print(f"  {col}: {full.obs[col].unique()}")

    # Save files if requested
    if save:
        base1 = extract_filename(file1)
        base2 = extract_filename(file2)
        
        combined_filename = f"{base1}_{base2}_preprocessed_with_metadata.h5ad"
        print(f"Saving combined dataset to: {combined_filename}")
        full.write_h5ad(combined_filename)
        
        # Save split files
        adata1_save, adata2_save = split_by_source_with_metadata_recovery(full, source1_name, source2_name)
        
        filename1 = f"{base1}_preprocessed_with_metadata.h5ad"
        filename2 = f"{base2}_preprocessed_with_metadata.h5ad"
        
        print(f"Saving split datasets to: {filename1}, {filename2}")
        adata1_save.write_h5ad(filename1)
        adata2_save.write_h5ad(filename2)

    # Return based on split_output flag
    if split_output:
        adata1, adata2 = split_by_source_with_metadata_recovery(full, source1_name, source2_name)
        return adata1, adata2
    else:
        return full


def split_by_source_with_metadata_recovery(full_adata, source1_name, source2_name):
    """
    Split combined AnnData back into individual datasets and optionally restore .uns metadata
    """
    # Split by source
    adata1 = full_adata[full_adata.obs['source'] == source1_name].copy()
    adata2 = full_adata[full_adata.obs['source'] == source2_name].copy()
    
    # Optionally restore .uns metadata from .obs (if you want to recreate original structure)
    def restore_uns_from_obs(adata):
        """Restore .uns metadata from dataset_* columns in .obs"""
        metadata_keys = ['name', 'organism', 'source_file', 'tissue', 'year']
        for key in metadata_keys:
            obs_key = f'dataset_{key}'
            if obs_key in adata.obs.columns:
                # Get the unique value (should be same for all cells from same dataset)
                unique_vals = adata.obs[obs_key].unique()
                if len(unique_vals) == 1 and unique_vals[0] != 'unknown':
                    adata.uns[key] = unique_vals[0]
    
    restore_uns_from_obs(adata1)
    restore_uns_from_obs(adata2)
    
    return adata1, adata2


def get_dataset_metadata(adata, source_name=None):
    """
    Helper function to extract dataset metadata from .obs columns
    Useful for creating results tables
    """
    if source_name:
        # Filter to specific source first
        source_mask = adata.obs['source'] == source_name
        subset = adata.obs[source_mask]
    else:
        subset = adata.obs
    
    metadata = {}
    metadata_keys = ['name', 'organism', 'source_file', 'tissue', 'year']
    
    for key in metadata_keys:
        obs_key = f'dataset_{key}'
        if obs_key in subset.columns:
            unique_vals = subset[obs_key].unique()
            if len(unique_vals) == 1:
                metadata[key] = unique_vals[0]
            else:
                metadata[key] = list(unique_vals)  # Multiple values
        else:
            metadata[key] = 'unknown'
    
    return metadata


def split_by_source(adata, source1_name, source2_name):
    """
    Helper function to split the combined AnnData back into two datasets
    while preserving all layers and embeddings.
    """
    mask_source1 = adata.obs["source"] == source1_name
    mask_source2 = adata.obs["source"] == source2_name
    
    adata1 = adata[mask_source1].copy()
    adata2 = adata[mask_source2].copy()
    
    return adata1, adata2


# Usage examples for different embedders:
def prepare_for_scvi(adata):
    """Prepare data for scVI - uses raw counts in .X"""
    return adata  # .X already contains raw counts

def prepare_for_scgpt(adata):
    """Prepare data for scGPT - typically uses log-normalized data"""
    adata_scgpt = adata.copy()
    adata_scgpt.X = adata.layers['normalized'].copy()
    return adata_scgpt

def prepare_for_uce(adata):
    """Prepare data for UCE - check their specific requirements"""
    adata_uce = adata.copy()
    # UCE might need raw counts or normalized - check documentation
    # adata_uce.X = adata.layers['normalized'].copy()  # if normalized
    return adata_uce

def prepare_for_traditional_ml(adata):
    """Prepare data for traditional ML methods - uses standardized data"""
    adata_ml = adata.copy()
    adata_ml.X = adata.layers['standardized'].copy()
    return adata_ml

if __name__ == "__main__":
    combined_data = load_and_preprocess_multi_embedder(
    file1="../Datasets/baron_2016h.h5ad", 
    file2="../Datasets/xin_2016.h5ad",
    save=True,          # Saves all files
    split_output=True   # Returns individual datasets
)
    
    