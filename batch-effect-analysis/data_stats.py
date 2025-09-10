import anndata
import scanpy as sc
import numpy as np


def analyze_adata(adata_path, title=None,  cell_type_column="", batch_column=""):
    """
    Analyze and print detailed statistics about an AnnData object,
    including inspection of gene identifiers and obsm values.
    
    Parameters:
    -----------
    adata_path : str
        Path to the AnnData h5ad file
    title : str, optional
        Optional title to display before the analysis
    cell_type_column : str, optional
        Column name in obs containing cell type information
    batch_column : str, optional
        Column name in obs containing batch information
    """

    adata = anndata.read_h5ad(adata_path)
    if title:
        print(f"\n{'='*50}\n{title}\n{'='*50}")
    
    # Basic dataset information
    print(f"📊 Dataset Shape: {adata.shape} (Cells × Genes)")
    
    # Gene filtering information if available in uns
    if 'genes_before_filter' in adata.uns:
        print(f"🧬 Genes Before Filtering: {adata.uns['genes_before_filter']}")
    print(f"🧬 Genes After Filtering: {adata.n_vars}")
    
    # Metadata in obs
    print(f"🔍 Available columns in obs (Cell Metadata):")
    print(list(adata.obs.columns))
    
    # NEW: Show unique values in each obs column
    print(f"\n📋 Unique values in each obs column:")
    for col in adata.obs.columns:
        unique_vals = adata.obs[col].unique()
        n_unique = len(unique_vals)
        
        # Convert to list and handle mixed types safely
        unique_list = unique_vals.tolist()
        
        # Separate NaN/None values from others for better display
        non_null_vals = [v for v in unique_list if v is not None and not (isinstance(v, float) and np.isnan(v))]
        null_vals = [v for v in unique_list if v is None or (isinstance(v, float) and np.isnan(v))]
        
        # Sort non-null values safely
        try:
            sorted_vals = sorted(non_null_vals)
        except TypeError:
            # If sorting fails due to mixed types, just use the original order
            sorted_vals = non_null_vals
        
        # Add null values at the end
        all_vals = sorted_vals + null_vals
        
        # For columns with few unique values, show all values
        if n_unique <= 10:
            print(f"  🔹 {col} ({n_unique} unique): {all_vals}")
        else:
            # For columns with many unique values, show count and first few examples
            print(f"  🔹 {col} ({n_unique} unique): {all_vals[:5]}... (showing first 5)")
        
        # Show value counts for categorical-like data
        if n_unique <= 20:  # Only show counts for columns with reasonable number of categories
            value_counts = adata.obs[col].value_counts(dropna=False)  # Include NaN in counts
            print(f"      Value counts: {dict(value_counts)}")
    
    
    # Metadata in var
    print(f"🔬 Available columns in var (Gene Metadata):")
    print(list(adata.var.columns))
    
    # Inspect gene identifiers
    print(f"🔬 Gene Identifiers (first 5):")
    print(adata.var.index[:5].tolist())
    
    # Check for gene_name or similar columns
    gene_id_columns = [col for col in adata.var.columns if 'gene' in col.lower() or 'symbol' in col.lower()]
    if gene_id_columns:
        print(f"🧬 Potential gene identifier columns: {gene_id_columns}")
        for col in gene_id_columns:
            print(f"  - Column '{col}' (first 5 values): {adata.var[col][:5].tolist()}")
    else:
        print("🧬 No explicit gene name/symbol columns found. Gene identifiers are likely in the var index.")
    
    
    # Cell type and batch analysis
    print(f"\n📋 Cell Type and Batch Analysis:")
    if not cell_type_column and not batch_column:
        print("  Parameters not passed.")
    else:
        if cell_type_column:
            if cell_type_column in adata.obs.columns:
                unique_cell_types = len(adata.obs[cell_type_column].unique())
                print(f"  🧬 Number of unique cell types in '{cell_type_column}': {unique_cell_types}")
            else:
                print(f"  ⚠️ Cell type column '{cell_type_column}' not found in obs.")
        
        if batch_column:
            if batch_column in adata.obs.columns:
                unique_batches = len(adata.obs[batch_column].unique())
                batch_names = adata.obs[batch_column].unique().tolist()
                print(f"  🔬 Number of unique batches in '{batch_column}': {unique_batches}")
                print(f"  🔬 Batch names: {batch_names}")
            else:
                print(f"  ⚠️ Batch column '{batch_column}' not found in obs.")
    
    # Labels if available
    if 'labels' in adata.obs:
        print(f"🏷️ Unique Labels in obs['labels']:")
        print(adata.obs['labels'].value_counts())
    
    # Available unstructured data
    print(f"📦 Available keys in uns (Unstructured Data):")
    print(list(adata.uns.keys()))
    
    # Show obsm values if they exist
    if hasattr(adata, 'obsm') and adata.obsm:
        print(f"\n📐 Available keys in obsm (Multi-dimensional Annotations):")
        for key in adata.obsm.keys():
            shape = adata.obsm[key].shape
            print(f"  - {key}: shape {shape}")
            # Show a preview of the first few values for each embedding
            if isinstance(adata.obsm[key], np.ndarray):
                print(f"    Preview (first 2 cells, up to 5 dimensions):")
                preview = adata.obsm[key][:2, :min(5, adata.obsm[key].shape[1])]
                for i, row in enumerate(preview):
                    print(f"      Cell {i}: {row}")
            else:
                print(f"    Type: {type(adata.obsm[key])}")
    else:
        print("\n📐 No obsm (Multi-dimensional Annotations) available in this dataset.")
        
        
    # Show layers if they exist
    if hasattr(adata, 'layers') and adata.layers:
        print(f"\n📚 Available layers in the dataset:")
        for key in adata.layers.keys():
            layer_shape = adata.layers[key].shape
            print(f"  - {key}: shape {layer_shape}")
            # Show preview of the first 2 rows and up to 5 columns
            try:
                preview = adata.layers[key][:2, :min(5, adata.layers[key].shape[1])]
                print(f"    Preview (first 2 cells, up to 5 genes):")
                for i, row in enumerate(preview):
                    print(f"      Cell {i}: {row}")
            except Exception as e:
                print(f"    ⚠️ Error displaying preview for layer '{key}': {e}")
    else:
        print("\n📚 No layers available in this dataset.")


if __name__ == "__main__":
    # Example usage
    # print_adata_stats("extracted_csv/GSM2230757_human1_umifm_counts_human.h5ad")
    # print_adata_stats("extracted_csv/GSM2230758_human2_umifm_counts_human.h5ad")
    # print_adata_stats("../datasets/baron_2016h.h5ad")
    # print_adata_stats("/home/thechristyjo/Documents/Thesis/datasets/baron_2016h.h5ad")
    # print_adata_stats("/home/thechristyjo/Documents/Thesis/datasets/xin_2016.h5ad")
    

    # analyze_adata(
    #     "concat_embedded_baron_2016h_xin_2016.h5ad",
    #     title="Baron 2016h and Xin 2016 Dataset Analysis with scGPT concatenated",
    #     batch_column="batch_id",    
    #     cell_type_column="labels"
    # )
    # analyze_adata(
    #     "baron_2016hxin_2016_raw.h5ad",
    #     title="Baron 2016h and Xin 2016 Dataset Analysis without scGPT concatenated",
    #     batch_column="batch_id",    
    #     cell_type_column="labels"
    # )
    
    
    

    
    analyze_adata(
        "/shared/home/christy.jo.manthara/preprocessing/baron_2016h_xin_2016_preprocessed_with_original_X.h5ad",
        title="Baron 2016h and Xin 2016 Dataset Analysis with original X before uce",
    )
    
    analyze_adata(
        "/shared/home/christy.jo.manthara/batch-effect-analysis/output/baron_2016h_uce_adata.h5ad",
        title="Baron 2016h Dataset Analysis with UCE embedding unfiltered",
    )
    
    analyze_adata(
        "/shared/home/christy.jo.manthara/Datasets/baron_2016h.h5ad",
        title="Baron 2016h Dataset RAW",
    )
    analyze_adata(
        "/shared/home/christy.jo.manthara/batch-effect-analysis/output/baron_2016h_xin_2016_preprocessed_with_original_X_uce_adata_X_scvi_X_scanvi_X_uce_test.h5ad",
        title="Baron 2016h Dataset full processed with UCE, scVI, scANVI embeddings",
    )
    
    # analyze_adata(
    #     "baron_2016hxin_2016_uce_adata_X_scvi_X_scanvi_X_scGPT_test.h5ad",
    #     title="Baron 2016h and Xin 2016 Dataset Analysis with UCE and other embeddings",
    #     batch_column="batch_id",    
    #     cell_type_column="labels"
    # )
        