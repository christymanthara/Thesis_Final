import scanpy as sc
import scvi
import pandas as pd
import numpy as np
from scipy.sparse import issparse
import warnings
warnings.filterwarnings('ignore')
import os

# Set scanpy settings
sc.settings.verbosity = 3
sc.settings.set_figure_params(dpi=80, facecolor='white')

def preprocess_for_scvi(adata, batch_key='batch_id', label_key='labels'):
    """
    Comprehensive preprocessing pipeline for scVI/scANVI
    """
    print(f"Starting preprocessing...")
    print(f"Initial shape: {adata.shape}")
    
    # 1. Make a copy to avoid modifying original
    adata_processed = adata.copy()
    
    # 2. Basic information
    print(f"Batch key: {batch_key}")
    print(f"Label key: {label_key}")
    print(f"Unique batches: {adata_processed.obs[batch_key].unique()}")
    print(f"Unique labels: {len(adata_processed.obs[label_key].unique())}")
    
    # 3. Ensure X is not log-transformed (scVI expects raw counts)
    if adata_processed.X.max() < 50:  # Likely log-transformed
        print("⚠️  Data appears to be log-transformed. scVI expects raw counts!")
        print("Please provide raw count data if possible.")
    
    # 4. Convert to dense if very sparse (sometimes helps with seg faults)
    if issparse(adata_processed.X):
        sparsity = 1 - (adata_processed.X.nnz / np.prod(adata_processed.X.shape))
        print(f"Data sparsity: {sparsity:.3f}")
        
        # If dataset is small enough, convert to dense to avoid sparse matrix issues
        if adata_processed.shape[0] * adata_processed.shape[1] < 50_000_000:  # ~50M elements
            print("Converting to dense matrix to avoid potential sparse matrix issues...")
            adata_processed.X = adata_processed.X.toarray()
    
    # 5. Filter genes and cells
    print("Filtering genes and cells...")
    
    # Filter genes (expressed in at least 3 cells)
    sc.pp.filter_genes(adata_processed, min_cells=3)
    
    # Filter cells (express at least 200 genes)
    sc.pp.filter_cells(adata_processed, min_genes=200)
    
    print(f"After filtering: {adata_processed.shape}")
    
    # 6. Calculate QC metrics
    print("Calculating QC metrics...")
    adata_processed.var['mt'] = adata_processed.var_names.str.startswith('mt-')
    sc.pp.calculate_qc_metrics(adata_processed, percent_top=None, log1p=False, inplace=True)
    
    # 7. Store raw counts
    adata_processed.raw = adata_processed
    
    # 8. Ensure proper data types
    adata_processed.obs[batch_key] = adata_processed.obs[batch_key].astype('category')
    adata_processed.obs[label_key] = adata_processed.obs[label_key].astype('category')
    
    # 9. Setup for scVI
    print("Setting up scVI...")
    
    # Setup scVI with explicit parameters to avoid issues
    scvi.model.SCVI.setup_anndata(
        adata_processed, 
        batch_key=batch_key,
        layer=None,  # Use .X
        categorical_covariate_keys=None,
        continuous_covariate_keys=None,
        labels_key=label_key
    )
    
    return adata_processed

def train_scvi_model(adata, n_latent=30, n_layers=2, n_hidden=128, max_epochs=200):
    """
    Train scVI model with conservative settings to avoid seg faults
    """
    print("Training scVI model...")
    
    # Create model with conservative settings
    model = scvi.model.SCVI(
        adata, 
        n_latent=n_latent,
        n_layers=n_layers,
        n_hidden=n_hidden,
        dropout_rate=0.1,
        dispersion="gene",
        gene_likelihood="zinb"
    )
    
    print(f"Model created. Training for {max_epochs} epochs...")
    
    # Train with conservative settings
    model.train(
        max_epochs=max_epochs,
        batch_size=128,  # Smaller batch size to avoid memory issues
        train_size=0.9,
        validation_size=0.1,
        shuffle_set_split=True,
        early_stopping=True,
        early_stopping_patience=20,
        plan_kwargs={"lr": 1e-3}  # Conservative learning rate
    )
    
    return model

def setup_scanvi_model(adata, scvi_model, label_key='labels', unlabeled_category="Unknown"):
    """
    Setup and train scANVI model
    """
    print("Setting up scANVI...")
    
    # Setup scANVI
    scvi.model.SCANVI.setup_anndata(
        adata,
        batch_key='batch_id',
        labels_key=label_key,
        unlabeled_category=unlabeled_category
    )
    
    # Create scANVI model from scVI model
    scanvi_model = scvi.model.SCANVI.from_scvi_model(
        scvi_model,
        unlabeled_category=unlabeled_category,
        adata=adata
    )
    
    print("Training scANVI model...")
    scanvi_model.train(
        max_epochs=100,
        batch_size=128,
        train_size=0.9,
        validation_size=0.1,
        early_stopping=True,
        early_stopping_patience=20
    )
    
    return scanvi_model

def get_embeddings(model, adata):
    """
    Extract embeddings from trained model
    """
    print("Extracting embeddings...")
    
    # Get latent representation
    latent = model.get_latent_representation()
    
    # Add to obsm
    if isinstance(model, scvi.model.SCVI):
        adata.obsm["X_scVI"] = latent
        print("Added scVI embeddings to adata.obsm['X_scVI']")
    elif isinstance(model, scvi.model.SCANVI):
        adata.obsm["X_scANVI"] = latent
        print("Added scANVI embeddings to adata.obsm['X_scANVI']")
    
    return latent

# Example usage functions:
def load_and_run_pipeline(path1, path2, batch_names=['Ovary_1', 'Ovary_2']):
    """
    Load AnnData from file paths and run the pipeline
    
    Parameters:
    -----------
    path1, path2 : str
        File paths to .h5ad files
    batch_names : list
        Names for the batches
    """
    print(f"Loading data from:")
    print(f"  - {path1}")
    print(f"  - {path2}")
    
    # Load the datasets
    adata_ovary1 = sc.read_h5ad(path1)
    adata_ovary2 = sc.read_h5ad(path2)
    
    # Run the main pipeline
    return main_pipeline(adata_ovary1, adata_ovary2, batch_names)

def main_pipeline(adata_ovary1, adata_ovary2, batch_names=['Ovary_1', 'Ovary_2']):
    """
    Main pipeline for processing both ovary datasets
    
    Parameters:
    -----------
    adata_ovary1, adata_ovary2 : AnnData
        The two datasets to process
    batch_names : list
        Names for the batches (will update batch_id column)
    """
    print("=== Processing Ovary1 Dataset ===")
    # Ensure correct batch names
    adata_ovary1.obs['batch_id'] = batch_names[0]
    ovary1_processed = preprocess_for_scvi(adata_ovary1)
    
    print("\n=== Processing Ovary2 Dataset ===")
    # Ensure correct batch names  
    adata_ovary2.obs['batch_id'] = batch_names[1]
    ovary2_processed = preprocess_for_scvi(adata_ovary2)
    
    # Concatenate datasets
    print("\n=== Concatenating Datasets ===")
    adata_combined = ovary1_processed.concatenate(
        ovary2_processed, 
        batch_key='batch_id',
        batch_categories=batch_names
    )
    
    print(f"Combined dataset shape: {adata_combined.shape}")
    
    # Re-setup after concatenation
    scvi.model.SCVI.setup_anndata(
        adata_combined, 
        batch_key='batch_id',
        labels_key='labels'
    )
    
    # Train models
    print("\n=== Training scVI ===")
    scvi_model = train_scvi_model(adata_combined)
    
    print("\n=== Training scANVI ===")
    scanvi_model = setup_scanvi_model(adata_combined, scvi_model, label_key='labels')
    
    # Get embeddings
    scvi_embeddings = get_embeddings(scvi_model, adata_combined)
    scanvi_embeddings = get_embeddings(scanvi_model, adata_combined)
    
    return adata_combined, scvi_model, scanvi_model

def run_pipeline_single_file(file_path, batch_key='batch_id', label_key='labels'):
    """
    Run pipeline on a single file that already contains multiple batches
    
    Parameters:
    -----------
    file_path : str
        Path to .h5ad file containing multiple batches
    batch_key : str
        Column name for batch information
    label_key : str
        Column name for cell type labels
    """
    print(f"Loading single file: {file_path}")
    adata = sc.read_h5ad(file_path)
    
    print(f"Processing single dataset with {len(adata.obs[batch_key].unique())} batches")
    adata_processed = preprocess_for_scvi(adata, batch_key=batch_key, label_key=label_key)
    
    # Train models
    print("\n=== Training scVI ===")
    scvi_model = train_scvi_model(adata_processed)
    
    print("\n=== Training scANVI ===")
    scanvi_model = setup_scanvi_model(adata_processed, scvi_model, label_key=label_key)
    
    # Get embeddings
    scvi_embeddings = get_embeddings(scvi_model, adata_processed)
    scanvi_embeddings = get_embeddings(scanvi_model, adata_processed)
    
    return adata_processed, scvi_model, scanvi_model



# Debugging helper
def debug_segfault_issues(adata):
    """
    Check for common issues that cause segmentation faults
    """
    print("=== Debugging Potential Issues ===")
    
    # Check data types
    print(f"X data type: {adata.X.dtype}")
    print(f"X shape: {adata.X.shape}")
    print(f"X is sparse: {issparse(adata.X)}")
    
    # Check for NaN/inf values
    if issparse(adata.X):
        has_nan = np.isnan(adata.X.data).any()
        has_inf = np.isinf(adata.X.data).any()
    else:
        has_nan = np.isnan(adata.X).any()
        has_inf = np.isinf(adata.X).any()
    
    print(f"Has NaN values: {has_nan}")
    print(f"Has infinite values: {has_inf}")
    
    # Check memory usage
    if issparse(adata.X):
        memory_mb = adata.X.data.nbytes / (1024**2)
    else:
        memory_mb = adata.X.nbytes / (1024**2)
    
    print(f"Approximate memory usage: {memory_mb:.2f} MB")
    
    # Check for extremely large values
    if issparse(adata.X):
        max_val = adata.X.data.max()
        min_val = adata.X.data.min()
    else:
        max_val = adata.X.max()
        min_val = adata.X.min()
    
    print(f"Data range: [{min_val}, {max_val}]")
    
    return {
        'has_nan': has_nan,
        'has_inf': has_inf,
        'memory_mb': memory_mb,
        'data_range': (min_val, max_val)
    }

def plot_and_save_embeddings(adata, output_dir):
    """
    Comprehensive plotting and saving of embeddings
    
    Parameters:
    -----------
    adata : AnnData
        Processed dataset with embeddings
    output_dir : str
        Directory to save plots and embedding files
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    
    try:
        # Set up plotting parameters
        plt.rcParams['figure.figsize'] = (10, 8)
        plt.rcParams['figure.dpi'] = 150
        sns.set_style("whitegrid")
        
        print("   📊 Creating visualizations...")
        
        # =================== SAVE RAW EMBEDDINGS ===================
        print("   💾 Saving raw embedding matrices...")
        
        if 'X_scVI' in adata.obsm:
            # Save as CSV for easy loading in other tools
            scvi_df = pd.DataFrame(
                adata.obsm['X_scVI'], 
                index=adata.obs_names,
                columns=[f'scVI_dim_{i+1}' for i in range(adata.obsm['X_scVI'].shape[1])]
            )
            scvi_df.to_csv(os.path.join(output_dir, 'scVI_embeddings.csv'))
            
            # Save as numpy array
            np.save(os.path.join(output_dir, 'scVI_embeddings.npy'), adata.obsm['X_scVI'])
            print(f"      ✅ scVI embeddings saved (shape: {adata.obsm['X_scVI'].shape})")
        
        if 'X_scANVI' in adata.obsm:
            # Save as CSV
            scanvi_df = pd.DataFrame(
                adata.obsm['X_scANVI'], 
                index=adata.obs_names,
                columns=[f'scANVI_dim_{i+1}' for i in range(adata.obsm['X_scANVI'].shape[1])]
            )
            scanvi_df.to_csv(os.path.join(output_dir, 'scANVI_embeddings.csv'))
            
            # Save as numpy array
            np.save(os.path.join(output_dir, 'scANVI_embeddings.npy'), adata.obsm['X_scANVI'])
            print(f"      ✅ scANVI embeddings saved (shape: {adata.obsm['X_scANVI'].shape})")
        
        # =================== DIMENSIONALITY REDUCTION ===================
        print("   🔄 Computing dimensionality reductions...")
        
        # UMAP on scVI embeddings
        if 'X_scVI' in adata.obsm:
            print("      🗺️  Computing UMAP on scVI embeddings...")
            sc.pp.neighbors(adata, use_rep='X_scVI', n_neighbors=15, key_added='scVI')
            sc.tl.umap(adata, neighbors_key='scVI')
            adata.obsm['X_umap_scVI'] = adata.obsm['X_umap'].copy()
        
        # UMAP on scANVI embeddings  
        if 'X_scANVI' in adata.obsm:
            print("      🗺️  Computing UMAP on scANVI embeddings...")
            sc.pp.neighbors(adata, use_rep='X_scANVI', n_neighbors=15, key_added='scANVI')
            sc.tl.umap(adata, neighbors_key='scANVI')
            adata.obsm['X_umap_scANVI'] = adata.obsm['X_umap'].copy()
        
        # t-SNE on scVI embeddings (optional, can be slow)
        if 'X_scVI' in adata.obsm and adata.n_obs < 10000:  # Only for smaller datasets
            print("      📊 Computing t-SNE on scVI embeddings...")
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            adata.obsm['X_tsne_scVI'] = tsne.fit_transform(adata.obsm['X_scVI'])
        
        # PCA for comparison
        print("      📈 Computing PCA...")
        sc.tl.pca(adata, svd_solver='arpack', n_comps=50)
        sc.pp.neighbors(adata, use_rep='X_pca', n_neighbors=15, key_added='pca')
        sc.tl.umap(adata, neighbors_key='pca')
        adata.obsm['X_umap_pca'] = adata.obsm['X_umap'].copy()
        
        # =================== COMPREHENSIVE PLOTTING ===================
        print("   🎨 Creating comprehensive plots...")
        
        # 1. Main comparison plot (scVI vs scANVI vs PCA)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Embedding Comparison: scVI vs scANVI vs PCA', fontsize=16, y=0.98)
        
        # scVI UMAP - Batches
        if 'X_umap_scVI' in adata.obsm:
            adata.obsm['X_umap'] = adata.obsm['X_umap_scVI']
            sc.pl.umap(adata, color='batch_id', ax=axes[0,0], show=False, frameon=False, 
                      title='scVI - Batches', legend_loc='right margin')
            
            # scVI UMAP - Cell Types
            sc.pl.umap(adata, color='labels', ax=axes[1,0], show=False, frameon=False,
                      title='scVI - Cell Types', legend_loc=None)
        
        # scANVI UMAP - Batches  
        if 'X_umap_scANVI' in adata.obsm:
            adata.obsm['X_umap'] = adata.obsm['X_umap_scANVI']
            sc.pl.umap(adata, color='batch_id', ax=axes[0,1], show=False, frameon=False,
                      title='scANVI - Batches', legend_loc='right margin')
            
            # scANVI UMAP - Cell Types
            sc.pl.umap(adata, color='labels', ax=axes[1,1], show=False, frameon=False,
                      title='scANVI - Cell Types', legend_loc=None)
        
        # PCA UMAP - Batches
        if 'X_umap_pca' in adata.obsm:
            adata.obsm['X_umap'] = adata.obsm['X_umap_pca']
            sc.pl.umap(adata, color='batch_id', ax=axes[0,2], show=False, frameon=False,
                      title='PCA - Batches', legend_loc='right margin')
            
            # PCA UMAP - Cell Types
            sc.pl.umap(adata, color='labels', ax=axes[1,2], show=False, frameon=False,
                      title='PCA - Cell Types', legend_loc=None)
        
        plt.tight_layout()
        main_plot_path = os.path.join(output_dir, "embedding_comparison.png")
        plt.savefig(main_plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"      ✅ Main comparison plot: {main_plot_path}")
        
        # 2. Detailed scVI analysis
        if 'X_scVI' in adata.obsm:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Detailed scVI Analysis', fontsize=16)
            
            # UMAP colored by batches
            adata.obsm['X_umap'] = adata.obsm['X_umap_scVI']
            sc.pl.umap(adata, color='batch_id', ax=axes[0,0], show=False, frameon=False,
                      title='Batches', legend_loc='right margin')
            
            # UMAP colored by cell types
            sc.pl.umap(adata, color='labels', ax=axes[0,1], show=False, frameon=False,
                      title='Cell Types', legend_loc=None)
            
            # t-SNE if available
            if 'X_tsne_scVI' in adata.obsm:
                # Create temporary embedding for plotting
                adata.obsm['X_umap'] = adata.obsm['X_tsne_scVI']
                sc.pl.umap(adata, color='batch_id', ax=axes[1,0], show=False, frameon=False,
                          title='t-SNE - Batches', legend_loc='right margin')
                sc.pl.umap(adata, color='labels', ax=axes[1,1], show=False, frameon=False,
                          title='t-SNE - Cell Types', legend_loc=None)
            else:
                # Plot embedding dimensions directly
                scatter_df = pd.DataFrame(adata.obsm['X_scVI'][:, :2], columns=['Dim1', 'Dim2'])
                scatter_df['batch_id'] = adata.obs['batch_id'].values
                scatter_df['labels'] = adata.obs['labels'].values
                
                sns.scatterplot(data=scatter_df, x='Dim1', y='Dim2', hue='batch_id', 
                               ax=axes[1,0], s=20, alpha=0.7)
                axes[1,0].set_title('scVI Latent Dims 1-2 (Batches)')
                
                sns.scatterplot(data=scatter_df, x='Dim1', y='Dim2', hue='labels', 
                               ax=axes[1,1], s=20, alpha=0.7)
                axes[1,1].set_title('scVI Latent Dims 1-2 (Cell Types)')
                axes[1,1].legend().remove()
            
            plt.tight_layout()
            scvi_plot_path = os.path.join(output_dir, "scVI_detailed_analysis.png")
            plt.savefig(scvi_plot_path, dpi=300, bbox_inches='tight')
            plt.show()
            print(f"      ✅ Detailed scVI plot: {scvi_plot_path}")
        
        # 3. Cell type distribution analysis
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Cell type counts per batch
        ct_batch_df = adata.obs.groupby(['batch_id', 'labels']).size().reset_index(name='count')
        ct_pivot = ct_batch_df.pivot(index='labels', columns='batch_id', values='count').fillna(0)
        
        # Stacked bar plot
        ct_pivot.plot(kind='bar', stacked=True, ax=axes[0], rot=45)
        axes[0].set_title('Cell Type Distribution by Batch')
        axes[0].set_xlabel('Cell Types')
        axes[0].set_ylabel('Number of Cells')
        axes[0].legend(title='Batch')
        
        # Proportion plot
        ct_prop = ct_pivot.div(ct_pivot.sum(axis=1), axis=0)
        ct_prop.plot(kind='bar', stacked=True, ax=axes[1], rot=45)
        axes[1].set_title('Cell Type Proportions by Batch')
        axes[1].set_xlabel('Cell Types')
        axes[1].set_ylabel('Proportion')
        axes[1].legend(title='Batch')
        
        plt.tight_layout()
        dist_plot_path = os.path.join(output_dir, "cell_type_distribution.png")
        plt.savefig(dist_plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"      ✅ Cell type distribution plot: {dist_plot_path}")
        
        # 4. Embedding quality metrics plot
        if 'X_scVI' in adata.obsm and 'X_scANVI' in adata.obsm:
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            
            # PCA variance explained
            # PCA variance explained
            if 'pca' in adata.uns and 'variance_ratio' in adata.uns['pca']:
                var_ratio = adata.uns['pca']['variance_ratio'][:20]
            elif 'pca' in adata.varm:
                # Alternative: if variance ratio is stored in varm
                var_ratio = adata.varm['pca'][:20] if adata.varm['pca'].shape[0] >= 20 else adata.varm['pca']
            else:
                # Skip PCA variance plot if not available
                var_ratio = None
            if var_ratio is not None:
                var_ratio = adata.uns['pca']['variance_ratio'][:20]
                axes[0].plot(range(1, len(var_ratio)+1), np.cumsum(var_ratio), 'o-')
                axes[0].set_xlabel('Principal Component')
                axes[0].set_ylabel('Cumulative Variance Explained')
                axes[0].set_title('PCA Variance Explained')
                axes[0].grid(True, alpha=0.3)
            else:
                axes[0].text(0.5, 0.5, 'PCA variance data\nnot available', 
                            ha='center', va='center', transform=axes[0].transAxes)
                axes[0].set_title('PCA Variance Explained (N/A)')
            
            # Embedding dimension distributions
            scvi_dims = adata.obsm['X_scVI']
            scanvi_dims = adata.obsm['X_scANVI']
            
            # Plot first few dimensions
            for i in range(min(5, scvi_dims.shape[1])):
                axes[1].hist(scvi_dims[:, i], alpha=0.7, bins=50, label=f'scVI Dim{i+1}')
            axes[1].set_xlabel('Embedding Value')
            axes[1].set_ylabel('Frequency')
            axes[1].set_title('scVI Embedding Distributions')
            axes[1].legend()
            
            for i in range(min(5, scanvi_dims.shape[1])):
                axes[2].hist(scanvi_dims[:, i], alpha=0.7, bins=50, label=f'scANVI Dim{i+1}')
            axes[2].set_xlabel('Embedding Value')
            axes[2].set_ylabel('Frequency')
            axes[2].set_title('scANVI Embedding Distributions')
            axes[2].legend()
            
            plt.tight_layout()
            quality_plot_path = os.path.join(output_dir, "embedding_quality_metrics.png")
            plt.savefig(quality_plot_path, dpi=300, bbox_inches='tight')
            plt.show()
            print(f"      ✅ Quality metrics plot: {quality_plot_path}")
        
        # =================== SAVE UMAP COORDINATES ===================
        print("   💾 Saving UMAP coordinates...")
        
        for key in ['X_umap_scVI', 'X_umap_scANVI', 'X_umap_pca']:
            if key in adata.obsm:
                umap_df = pd.DataFrame(
                    adata.obsm[key],
                    index=adata.obs_names,
                    columns=['UMAP1', 'UMAP2']
                )
                # Add metadata
                umap_df['batch_id'] = adata.obs['batch_id'].values
                umap_df['labels'] = adata.obs['labels'].values
                
                filename = key.replace('X_umap_', '') + '_umap_coordinates.csv'
                umap_df.to_csv(os.path.join(output_dir, filename))
                print(f"      ✅ {filename}")
        
        # =================== SUMMARY STATISTICS ===================
        print("   📊 Saving summary statistics...")
        
        stats = {
            'dataset_shape': adata.shape,
            'n_genes': adata.n_vars,
            'n_cells': adata.n_obs,
            'n_cell_types': len(adata.obs['labels'].unique()),
            'n_batches': len(adata.obs['batch_id'].unique()),
            'cell_types': list(adata.obs['labels'].unique()),
            'batch_names': list(adata.obs['batch_id'].unique()),
        }
        
        if 'X_scVI' in adata.obsm:
            stats['scVI_embedding_dims'] = adata.obsm['X_scVI'].shape[1]
        if 'X_scANVI' in adata.obsm:
            stats['scANVI_embedding_dims'] = adata.obsm['X_scANVI'].shape[1]
        
        # Cell type counts
        ct_counts = adata.obs['labels'].value_counts().to_dict()
        stats['cell_type_counts'] = ct_counts
        
        # Save as JSON
        import json
        with open(os.path.join(output_dir, 'dataset_summary.json'), 'w') as f:
            json.dump(stats, f, indent=2)
        
        print("      ✅ dataset_summary.json")
        
        # Reset UMAP to scVI for final state
        if 'X_umap_scVI' in adata.obsm:
            adata.obsm['X_umap'] = adata.obsm['X_umap_scVI']
        
        print("   🎉 All visualizations and embeddings saved successfully!")
        
    except Exception as e:
        print(f"   ⚠️  Error in plotting: {e}")
        import traceback
        traceback.print_exc()

# Quick fix function for common issues
def quick_fix_adata(adata):
    """
    Apply quick fixes for common segmentation fault causes
    """
    print("Applying quick fixes...")
    
    # Fix 1: Remove NaN/inf values
    if issparse(adata.X):
        adata.X.data = np.nan_to_num(adata.X.data, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        adata.X = np.nan_to_num(adata.X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Fix 2: Ensure proper data type
    if adata.X.dtype != np.float32:
        print(f"Converting from {adata.X.dtype} to float32")
        adata.X = adata.X.astype(np.float32)
    
    # Fix 3: Ensure gene names are strings
    adata.var.index = adata.var.index.astype(str)
    
    # Fix 4: Ensure obs columns are proper categories
    for col in ['batch_id', 'labels']:
        if col in adata.obs.columns:
            adata.obs[col] = adata.obs[col].astype('category')
    
    print("Quick fixes applied!")
    return adata


def main():
    """
    Main function to run the scVI/scANVI pipeline
    
    Modify the paths and parameters below according to your needs
    """
    import argparse
    import os
    import torch
    
    # Set up argument parser for command line usage
    parser = argparse.ArgumentParser(description='Run scVI/scANVI pipeline on ovary datasets')
    parser.add_argument('--path1', type=str, help='Path to first .h5ad file')
    parser.add_argument('--path2', type=str, help='Path to second .h5ad file') 
    parser.add_argument('--single_file', type=str, help='Path to single .h5ad file with multiple batches')
    parser.add_argument('--output_dir', type=str, default='./scvi_results', help='Output directory for results')
    parser.add_argument('--batch_names', nargs=2, default=['Ovary_1', 'Ovary_2'], help='Names for the two batches')
    parser.add_argument('--use_gpu', action='store_true', help='Use GPU if available')
    parser.add_argument('--debug', action='store_true', help='Run in debug mode with extra checks')
    parser.add_argument('--max_epochs_scvi', type=int, default=200, help='Max epochs for scVI training')
    parser.add_argument('--max_epochs_scanvi', type=int, default=100, help='Max epochs for scANVI training')
    
    # For Jupyter/interactive use, parse empty args
    try:
        args = parser.parse_args()
    except SystemExit:
        # If running in Jupyter, create default args
        class DefaultArgs:
            path1 = None
            path2 = None 
            single_file = None
            output_dir = './scvi_results'
            batch_names = ['Ovary_1', 'Ovary_2']
            debug = True
            max_epochs_scvi = 200
            max_epochs_scanvi = 100
        args = DefaultArgs()
    
    # Set up environment
    print("🔬 scVI/scANVI Pipeline Starting...")
    print("=" * 50)
    
    # Set random seeds for reproducibility
    scvi.settings.seed = 42
    torch.manual_seed(42)
    np.random.seed(42)
    
    # GPU setup
    if torch.cuda.is_available():
        print("🚀 Using GPU acceleration")
        scvi.settings.dl_pin_memory_gpu_training = True
    else:
        print("💻 Using CPU")
        scvi.settings.dl_pin_memory_gpu_training = False
        torch.set_num_threads(4)  # Prevent threading issues
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"📁 Output directory: {args.output_dir}")
    
    try:
        # ============= MODIFY THIS SECTION FOR YOUR USE CASE =============
        
        # Option 1: You have file paths
        if args.path1 and args.path2:
            print(f"📂 Loading from separate files:")
            print(f"   File 1: {args.path1}")  
            print(f"   File 2: {args.path2}")
            
            adata_combined, scvi_model, scanvi_model = load_and_run_pipeline(
                args.path1, args.path2, 
                batch_names=args.batch_names
            )
            
        # Option 2: You have a single file with multiple batches
        elif args.single_file:
            print(f"📂 Loading from single file: {args.single_file}")
            
            adata_combined, scvi_model, scanvi_model = run_pipeline_single_file(
                args.single_file,
                batch_key='batch_id',
                label_key='labels'
            )
            
        # Option 3: Interactive/Jupyter mode - Modify these paths!
        else:
            print("🔧 Interactive mode - using default paths")
            print("⚠️  MODIFY THE PATHS BELOW FOR YOUR DATA!")
            
            # ===== CHANGE THESE PATHS TO YOUR ACTUAL DATA FILES =====
            path1 = "path/to/your/ovary1.h5ad"  # ← CHANGE THIS
            path2 = "path/to/your/ovary2.h5ad"  # ← CHANGE THIS
            
            # Alternative: If you already have the data loaded in memory
            # Uncomment and modify the lines below:
            
            # import scanpy as sc
            # adata_ovary1 = sc.read_h5ad(path1)
            # adata_ovary2 = sc.read_h5ad(path2) 
            
            # Or if you have them as variables already:
            # adata_combined, scvi_model, scanvi_model = main_pipeline(
            #     adata_ovary1, adata_ovary2, 
            #     batch_names=['Ovary_1', 'Ovary_2']
            # )
            
            # For demonstration, try to load from paths
            if os.path.exists(path1) and os.path.exists(path2):
                adata_combined, scvi_model, scanvi_model = load_and_run_pipeline(
                    path1, path2, batch_names=args.batch_names
                )
            else:
                print("❌ Default paths don't exist. Please modify the paths in main() function")
                print("   or use command line arguments:")
                print("   python script.py --path1 /path/to/ovary1.h5ad --path2 /path/to/ovary2.h5ad")
                return
                
        # ============= END MODIFICATION SECTION =============
        
        # Debug information if requested
        if args.debug:
            print("\n🔍 Debug Information:")
            debug_segfault_issues(adata_combined)
        
        # Save results
        print(f"\n💾 Saving results to {args.output_dir}...")
        
        # Save the processed data
        output_file = os.path.join(args.output_dir, "ovary_combined_with_embeddings.h5ad")
        adata_combined.write(output_file)
        print(f"   ✅ AnnData saved: {output_file}")
        
        # Save models
        scvi_model_path = os.path.join(args.output_dir, "scvi_model")
        scanvi_model_path = os.path.join(args.output_dir, "scanvi_model")
        
        scvi_model.save(scvi_model_path, overwrite=True)
        scanvi_model.save(scanvi_model_path, overwrite=True)
        print(f"   ✅ scVI model saved: {scvi_model_path}")
        print(f"   ✅ scANVI model saved: {scanvi_model_path}")
        
        # Summary
        print(f"\n🎉 Pipeline completed successfully!")
        print("=" * 50)
        print(f"📊 Final dataset shape: {adata_combined.shape}")
        print(f"🧬 Number of genes: {adata_combined.n_vars}")
        print(f"🔬 Number of cells: {adata_combined.n_obs}")
        print(f"🏷️  Number of cell types: {len(adata_combined.obs['labels'].unique())}")
        print(f"🧪 Number of batches: {len(adata_combined.obs['batch_id'].unique())}")
        
        if 'X_scVI' in adata_combined.obsm:
            print(f"🎯 scVI embeddings: {adata_combined.obsm['X_scVI'].shape}")
        if 'X_scANVI' in adata_combined.obsm:
            print(f"🎯 scANVI embeddings: {adata_combined.obsm['X_scANVI'].shape}")
            
        print(f"\n📁 All results saved in: {args.output_dir}")
        
        # Generate comprehensive visualizations and save embeddings
        print("\n📊 Generating comprehensive visualizations...")
        plot_and_save_embeddings(adata_combined, args.output_dir)
        
        return adata_combined, scvi_model, scanvi_model
        
    except Exception as e:
        print(f"\n❌ Error occurred during pipeline execution:")
        print(f"   {type(e).__name__}: {e}")
        
        if args.debug:
            import traceback
            print("\n🔍 Full traceback:")
            traceback.print_exc()
            
        print(f"\n💡 Troubleshooting tips:")
        print("   1. Check that your file paths are correct")
        print("   2. Ensure your .h5ad files are valid")
        print("   3. Try running with --debug flag for more info")
        print("   4. Check available memory (reduce batch_size if needed)")
        print("   5. Try running on CPU if GPU causes issues (remove --use_gpu)")
        
        return None

# Entry point
if __name__ == "__main__":
    # Run the main function
    result = main()
    
    if result is not None:
        adata_combined, scvi_model, scanvi_model = result
        print("\n🔬 Pipeline variables available:")
        print("   - adata_combined: Processed AnnData with embeddings")
        print("   - scvi_model: Trained scVI model") 
        print("   - scanvi_model: Trained scANVI model")
    else:
        print("❌ Pipeline failed. Check the error messages above.")
