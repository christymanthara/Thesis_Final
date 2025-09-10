import anndata
import scanpy as sc
import numpy as np
import scipy.sparse


def analyze_adata(adata_path, title=None, cell_type_column="", batch_column=""):
    """
    Analyze and print detailed statistics about an AnnData object,
    including inspection of gene identifiers, obsm values, and COUNT DATA VALIDATION.
    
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
    
    # NEW: Detailed .X (count data) validation
    print(f"\n🔢 Count Data (.X) Validation:")
    print(f"  📊 Data type: {adata.X.dtype}")
    print(f"  📊 Matrix type: {type(adata.X)}")
    print(f"  📊 Is sparse: {scipy.sparse.issparse(adata.X)}")
    
    # Get sample of data for analysis
    if scipy.sparse.issparse(adata.X):
        # For sparse matrices, convert a small sample to dense
        sample_size = min(100, adata.X.shape[0])
        data_sample = adata.X[:sample_size, :].toarray()
        print(f"  📊 Analyzing sample of {sample_size} cells")
    else:
        data_sample = adata.X
    
    # Data range analysis
    min_val = data_sample.min()
    max_val = data_sample.max()
    mean_val = data_sample.mean()
    
    print(f"  📊 Value range: {min_val:.2f} to {max_val:.2f}")
    print(f"  📊 Mean value: {mean_val:.2f}")
    
    # Check if data looks like raw counts
    has_negatives = min_val < 0
    has_decimals = not np.allclose(data_sample, data_sample.astype(int), rtol=1e-10)
    
    print(f"  🔍 Contains negative values: {has_negatives}")
    print(f"  🔍 Contains decimal values: {has_decimals}")
    
    if not has_negatives and not has_decimals:
        print("  ✅ Data appears to be raw counts (non-negative integers)")
    elif not has_negatives and has_decimals:
        print("  ⚠️ Data appears to be normalized/scaled (non-negative floats)")
    else:
        print("  ❌ Data contains negative values - likely normalized/scaled data")
    
    # Sparsity analysis
    zeros = (data_sample == 0).sum()
    total = data_sample.size
    sparsity = zeros / total * 100
    print(f"  📊 Sparsity: {sparsity:.1f}% zeros")
    
    if sparsity > 80:
        print("  ✅ High sparsity typical of scRNA-seq data")
    elif sparsity > 50:
        print("  ⚠️ Moderate sparsity")
    else:
        print("  ❌ Low sparsity - unusual for scRNA-seq count data")
    
    # Sample of actual values
    print(f"  📊 Sample values (first 3 cells, first 5 genes):")
    if scipy.sparse.issparse(adata.X):
        sample_vals = adata.X[:3, :5].toarray()
    else:
        sample_vals = adata.X[:3, :5]
    
    for i, row in enumerate(sample_vals):
        print(f"    Cell {i}: {row}")
    
    # Gene filtering information if available in uns
    if 'genes_before_filter' in adata.uns:
        print(f"\n🧬 Genes Before Filtering: {adata.uns['genes_before_filter']}")
    print(f"🧬 Genes After Filtering: {adata.n_vars}")
    
    # NEW: Enhanced gene identifier validation
    print(f"\n🧬 Gene Identifier Validation:")
    gene_names = adata.var.index.tolist()
    
    # Check for ENSEMBL IDs
    ensembl_count = sum(1 for name in gene_names if str(name).startswith('ENS'))
    ensembl_percentage = (ensembl_count / len(gene_names)) * 100
    
    print(f"  🔍 Total genes: {len(gene_names)}")
    print(f"  🔍 Genes starting with 'ENS': {ensembl_count} ({ensembl_percentage:.1f}%)")
    
    if ensembl_percentage > 50:
        print("  ❌ Majority are ENSEMBL IDs - gene symbols required!")
    elif ensembl_percentage > 0:
        print("  ⚠️ Some ENSEMBL IDs detected - check if conversion needed")
    else:
        print("  ✅ No ENSEMBL IDs detected - likely gene symbols")
    
    # Sample gene names
    print(f"  📊 Sample gene identifiers:")
    print(f"    First 10: {gene_names[:10]}")
    print(f"    Random 5: {np.random.choice(gene_names, 5, replace=False).tolist()}")
    
    # Check for common gene name patterns
    common_genes = ['GAPDH', 'ACTB', 'TP53', 'MYC', 'EGFR', 'CD3E', 'CD4', 'CD8A']
    found_common = [gene for gene in common_genes if gene in gene_names]
    print(f"  🔍 Common genes found: {found_common}")
    
    # Metadata in obs
    print(f"\n🔍 Available columns in obs (Cell Metadata):")
    print(list(adata.obs.columns))
    
    # Show unique values in each obs column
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
    print(f"\n🔬 Available columns in var (Gene Metadata):")
    print(list(adata.var.columns))
    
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
    print(f"\n📦 Available keys in uns (Unstructured Data):")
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
                if scipy.sparse.issparse(adata.layers[key]):
                    preview = adata.layers[key][:2, :min(5, adata.layers[key].shape[1])].toarray()
                else:
                    preview = adata.layers[key][:2, :min(5, adata.layers[key].shape[1])]
                print(f"    Preview (first 2 cells, up to 5 genes):")
                for i, row in enumerate(preview):
                    print(f"      Cell {i}: {row}")
            except Exception as e:
                print(f"    ⚠️ Error displaying preview for layer '{key}': {e}")
    else:
        print("\n📚 No layers available in this dataset.")
    
    # NEW: Summary validation report
    print(f"\n{'='*50}")
    print("📋 VALIDATION SUMMARY")
    print(f"{'='*50}")
    
    # Check count data
    if not has_negatives and not has_decimals and sparsity > 50:
        print("✅ .X appears to contain valid scRNA-seq count data")
    else:
        print("❌ .X may not contain raw count data - check normalization")
    
    # Check gene names
    if ensembl_percentage < 10:
        print("✅ Gene names appear to be symbols (not ENSEMBL IDs)")
    else:
        print("❌ Gene names appear to be ENSEMBL IDs - conversion needed")
    
    print(f"{'='*50}")


# Example usage:
# analyze_adata("your_file.h5ad", title="My Dataset Analysis")
analyze_adata("/shared/home/christy.jo.manthara/preprocessing/baron_2016h_xin_2016_preprocessed_with_original_X.h5ad",
        title="Baron 2016h and Xin 2016 Dataset Analysis with original X before uce",
        )
analyze_adata("/shared/home/christy.jo.manthara/preprocessing/baron_2016h_preprocessed_with_original_X.h5ad",
        title="Baron 2016h with original X before uce",
        )
analyze_adata("/shared/home/christy.jo.manthara/Datasets/baron_2016h.h5ad",
        title="Baron 2016h RAW dataset",
        )