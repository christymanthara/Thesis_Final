import scanpy as sc
import anndata
import os
import matplotlib.pyplot as plt

def visualize_scgpt_embeddings(
    adata,
    cell_type_key="cell_type",
    # source_key="source",
    source_key="is_ref",
    embedding_key="X_scGPT",
    save_prefix="visualization",
    show_plots=True,
    save_plots=True
):
    """
    Visualize scGPT embeddings using UMAP.
    
    Parameters:
    -----------
    adata : anndata.AnnData
        AnnData object with scGPT embeddings in .obsm[embedding_key]
    cell_type_key : str
        Column name in adata.obs for cell type annotations
    source_key : str
        Column name in adata.obs for source/dataset annotations
    embedding_key : str
        Key in adata.obsm where scGPT embeddings are stored
    save_prefix : str
        Prefix for saved plot files
    show_plots : bool
        Whether to display plots
    save_plots : bool
        Whether to save plots to files
    
    Returns:
    --------
    adata : anndata.AnnData
        AnnData object with UMAP coordinates added
    """
    
    print(f"Visualizing embeddings from {embedding_key}")
    print(f"Available obsm keys: {list(adata.obsm.keys())}")
    print(f"Available obs columns: {list(adata.obs.columns)}")
    
    # Check if scGPT embeddings exist
    if embedding_key not in adata.obsm:
        raise ValueError(f"'{embedding_key}' not found in adata.obsm. Available keys: {list(adata.obsm.keys())}")
    
    # Calculate neighbors and UMAP from scGPT embeddings
    print("Computing neighbors...")
    sc.pp.neighbors(adata, use_rep=embedding_key)
    
    print("Computing UMAP...")
    sc.tl.umap(adata)
    
    # Prepare color variables
    color_vars = []
    
    # Add source if available
    if source_key in adata.obs.columns:
        color_vars.append(source_key)
        print(f"Will color by {source_key}")
    
    # Add cell type if available
    if cell_type_key in adata.obs.columns:
        color_vars.append(cell_type_key)
        print(f"Will color by {cell_type_key}")
    
    if not color_vars:
        print("Warning: No color variables found. Will create basic UMAP plot.")
        color_vars = None
    
    # Create visualization
    print("Creating UMAP visualization...")
    
    if color_vars:
        fig = sc.pl.umap(
            adata, 
            color=color_vars, 
            wspace=0.4, 
            frameon=False, 
            ncols=1,
            show=show_plots,
            return_fig=True
        )
    else:
        fig = sc.pl.umap(
            adata,
            show=show_plots,
            return_fig=True
        )
    
    # Save plots if requested
    if save_plots:
        if color_vars:
            for i, color_var in enumerate(color_vars):
                filename = f"{save_prefix}_umap_{color_var}.png"
                # Create individual plots for saving
                sc.pl.umap(
                    adata, 
                    color=color_var, 
                    frameon=False,
                    show=False,
                    save=f"_{save_prefix}_{color_var}_normalized.pdf"
                )
                print(f"Plot saved with scanpy's save functionality")
        else:
            sc.pl.umap(
                adata,
                show=False,
                save=f"_{save_prefix}_basic_normalized.pdf"
            )
    
    return adata

def visualize_concatenated_datasets(
    file1_path,
    file2_path,
    embedded_file_path=None,
    cell_type_key="cell_type",
    create_combined_view=True
):
    """
    Visualize two datasets that have been embedded with scGPT.
    
    Parameters:
    -----------
    file1_path : str
        Path to first embedded dataset (.h5ad file)
    file2_path : str
        Path to second embedded dataset (.h5ad file)
    embedded_file_path : str, optional
        Path to pre-concatenated embedded file
    cell_type_key : str
        Column name for cell type annotations
    create_combined_view : bool
        Whether to create a combined visualization
    """
    
    if embedded_file_path and os.path.exists(embedded_file_path):
        print(f"Loading pre-concatenated embedded file: {embedded_file_path}")
        adata_concat = anndata.read_h5ad(embedded_file_path)
        
        # Visualize the concatenated data
        visualize_scgpt_embeddings(
            adata_concat,
            cell_type_key=cell_type_key,
            source_key="source" if "source" in adata_concat.obs.columns else "is_ref",
            save_prefix="concatenated"
        )
        
    else:
        # Load individual files
        print(f"Loading {file1_path}")
        adata1 = anndata.read_h5ad(file1_path)
        
        print(f"Loading {file2_path}")
        adata2 = anndata.read_h5ad(file2_path)
        
        # Visualize individual datasets
        print("Visualizing first dataset...")
        visualize_scgpt_embeddings(
            adata1,
            cell_type_key=cell_type_key,
            save_prefix="dataset1"
        )
        
        print("Visualizing second dataset...")
        visualize_scgpt_embeddings(
            adata2,
            cell_type_key=cell_type_key,
            save_prefix="dataset2"
        )
        
        if create_combined_view:
            print("Creating combined visualization...")
            # Concatenate for combined view
            adata_concat = adata1.concatenate(adata2, batch_key="dataset")
            adata_concat.obs["source"] = ["Dataset1"] * len(adata1) + ["Dataset2"] * len(adata2)
            
            # Visualize combined
            visualize_scgpt_embeddings(
                adata_concat,
                cell_type_key=cell_type_key,
                source_key="source",
                save_prefix="combined"
            )

# Example usage function
def main_visualization_example():
    """
    Example of how to use the visualization functions
    """
    
    # If you have individual embedded files
    file1_embedded = "baron_2016h_scGPT.h5ad"
    file2_embedded = "xin_2016_scGPT.h5ad"
    
    # If you have a concatenated embedded file
    concat_embedded = "concat_embedded_baron_2016h_xin_2016_normalized.h5ad"
    
    # Method 1: Visualize concatenated file directly
    if os.path.exists(concat_embedded):
        print("Visualizing concatenated embedded dataset...")
        adata = anndata.read_h5ad(concat_embedded)
        visualize_scgpt_embeddings(
            adata,
            cell_type_key="labels",  # or "cell_type" depending on your data
            source_key="source",
            save_prefix="final_visualization"
        )
    
    # Method 2: Visualize individual files and create combined view
    elif os.path.exists(file1_embedded) and os.path.exists(file2_embedded):
        print("Visualizing individual embedded datasets...")
        visualize_concatenated_datasets(
            file1_embedded,
            file2_embedded,
            cell_type_key="labels"
        )
    
    else:
        print("No embedded files found. Please check file paths.")

if __name__ == "__main__":
    main_visualization_example()