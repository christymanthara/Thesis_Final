import anndata
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
from .compute_tsne_embeddings import compute_tsne_embedding_pavlin, compute_tsne_transfer_combined_pavlin, compute_tsne_standard_combined
from .compute_tsne_embeddings import compute_tsne_embedding

from .knn_plot_table_simple import create_results_table


def create_transformation_plot_adapted(adata, ref_adata, query_adata, tsne_key, embedding_name, results=None):
    """
    Adapted version of create_transformation_plot to work with compute_knn_tsne_simple structure.
    
    Parameters:
    -----------
    adata : AnnData
        Full combined data with t-SNE embeddings
    ref_adata : AnnData
        Reference data subset
    query_adata : AnnData  
        Query data subset
    tsne_key : str
        Key for t-SNE coordinates in adata.obsm (e.g., "X_pca_tsne")
    embedding_name : str
        Name of the embedding being visualized
    results : dict, optional
        Results dictionary with accuracy metrics
    """
    import matplotlib.pyplot as plt
    import numpy as np
    
    try:
        import utils
        colors = utils.get_colors_for(adata)
    except:
        # Fallback color scheme
        unique_labels = np.unique(adata.obs["labels"])
        colors = {label: plt.cm.tab10(i) for i, label in enumerate(unique_labels)}
    
    # Get source information
    sources = adata.obs["source"].unique()
    source1 = sources[0] if len(sources) > 0 else "Reference"
    source2 = sources[1] if len(sources) > 1 else "Query"
    
    # Create plot with larger figure size to accommodate 12x12 subplots and legends
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(28, 12))
    
    # Add main title for the entire figure
    fig.suptitle(f"{embedding_name} Embedding Comparison", fontsize=20, fontweight='bold', y=0.95)
    
    # Get t-SNE coordinates and labels
    tsne_coords = adata.obsm[tsne_key]
    labels = adata.obs["labels"]
    sources_col = adata.obs["source"]
    
    # Plot reference data (left panel)
    ref_mask = sources_col == source1
    ref_coords = tsne_coords[ref_mask]
    ref_labels = labels[ref_mask]
    
    for label in np.unique(ref_labels):
        mask = ref_labels == label
        ax1.scatter(
            ref_coords[mask, 0], 
            ref_coords[mask, 1],
            c=[colors.get(label, 'gray')], 
            label=label, 
            s=3, 
            alpha=0.7
        )
    
    # Add title with metrics if available
    title1 = f"Reference Data - {source1}"
    if results and 'cv_accuracy' in results:
        title1 += f" (CV Acc: {results['cv_accuracy']:.3f})"
    ax1.set_title(title1)
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.axis('off')
    
    # Plot query data on reference background (right panel)
    if len(sources) > 1:
        query_mask = sources_col == source2
        query_coords = tsne_coords[query_mask]
        query_labels = labels[query_mask]
        
        # First plot reference as light background
        for label in np.unique(ref_labels):
            mask = ref_labels == label
            ax2.scatter(
                ref_coords[mask, 0], 
                ref_coords[mask, 1],
                c='lightgray', 
                s=1, 
                alpha=0.3
            )
        
        # Then plot query data on top with full colors
        for label in np.unique(query_labels):
            mask = query_labels == label
            ax2.scatter(
                query_coords[mask, 0], 
                query_coords[mask, 1],
                c=[colors.get(label, 'gray')], 
                label=label, 
                s=12, 
                alpha=1.0,
                edgecolors='black',
                linewidth=0.1
            )
        
        # Add title with transfer accuracy if available
        title2 = f"Query Data - {source2}"
        if results and 'transfer_accuracy' in results:
            title2 += f" (Transfer Acc: {results['transfer_accuracy']:.3f})"
        if results and 'tsne_accuracy' in results and results['tsne_accuracy']:
            title2 += f", t-SNE Acc: {results['tsne_accuracy']:.3f}"
        ax2.set_title(title2)
    else:
        # If only one source, show same data
        for label in np.unique(ref_labels):
            mask = ref_labels == label
            ax2.scatter(
                ref_coords[mask, 0], 
                ref_coords[mask, 1],
                c=[colors.get(label, 'gray')], 
                label=label, 
                s=3, 
                alpha=0.7
            )
        ax2.set_title(f"Same Data - {source1}")
    
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.axis('off')
    
    plt.tight_layout()
    
    # Save plot with descriptive filename
    embedding_clean = embedding_name.replace('X_', '').replace('_tsne', '')
    source1_clean = str(source1).replace('/', '_').replace('\\', '_')
    source2_clean = str(source2).replace('/', '_').replace('\\', '_')
    
    output_pdf = f"transformation_{source1_clean}_{source2_clean}_{embedding_clean}.pdf"
    plt.savefig(output_pdf, format="pdf", bbox_inches="tight", dpi=300)
    print(f"Transformation plot saved as {output_pdf}")
    plt.close()  # Close to free memory
    
    return output_pdf


def compute_knn_tsne_simple_with_transformation_plots(file_path,n_jobs = 2, reference_file=None):
    """
    Enhanced version of compute_knn_tsne_simple that uses the transformation plot style.
    """
    results_table = {} 
    
    # Initialize source variables at the start
    source1 = "unknown"
    source2 = "unknown"
    source_values = []
    
    # Step 1: Load the data
    if isinstance(file_path, str):
        adata = anndata.read_h5ad(file_path)
    else:
        adata = file_path

    print(f"📦 Available keys in uns (Unstructured Data):")
    print(list(adata.uns.keys()))
    
    embedding_keys = [key for key in adata.obsm.keys()]
    print(f"Found embeddings in adata: {embedding_keys}")
    
    # Step 2: Handle data splitting and set source variables
    if reference_file:
        ref_adata = adata.copy()
        
        if isinstance(reference_file,str):
            query_adata = anndata.read_h5ad(reference_file)
        else:
            query_adata = reference_file
        
        
        
        
        if 'source' in ref_adata.obs.columns:
            print("found source in reference adata")
            ref_sources = ref_adata.obs['source'].unique()
            source1 = ref_sources[0] if len(ref_sources) > 0 else "reference_file"
            if len(ref_sources) > 1:
                print(f"Warning: Reference data has multiple sources: {ref_sources}, using first: {source1}")
        else:
            source1 = "reference_file"
            print("Warning: No 'source' column found in reference data, using default name")
        
        # Get source from query data (reference_file)
        if 'source' in query_adata.obs.columns:
            query_sources = query_adata.obs['source'].unique()
            source2 = query_sources[0] if len(query_sources) > 0 else "query_file"
            if len(query_sources) > 1:
                print(f"Warning: Query data has multiple sources: {query_sources}, using first: {source2}")
        else:
            source2 = "query_file"
            print("Warning: No 'source' column found in query data, using default name")
        
        print(f"Using separate reference file: {reference_file}")
        print(f"Reference source: {source1}")
        print(f"Query source: {source2}")
        print(f"Reference data shape: {ref_adata.shape}")
        print(f"Query data shape: {query_adata.shape}")
        print(f"Using separate reference file: {reference_file}")
        print(f"Updating source values")
        source_values = [source1, source2]
    else:
        if 'source' in adata.obs.columns:
            source_values = adata.obs['source'].unique()
            print(f"Found source values: {source_values}")
            
            if len(source_values) == 2:
                source1, source2 = source_values
                print(f"Splitting data into {source1} and {source2}")
                print(f"Using {source1} as reference data and {source2} as query data")
                
                ref_adata = adata[adata.obs['source'] == source1].copy()
                query_adata = adata[adata.obs['source'] == source2].copy()
                
                print(f"Reference data shape: {ref_adata.shape}")
                print(f"Query data shape: {query_adata.shape}")
            elif len(source_values) == 1:
                source1 = source_values[0]
                source2 = source_values[0]  # Same source
                print(f"Found single source value: {source1}, using same data as reference")
                ref_adata = adata.copy()
                query_adata = adata.copy()
            else:
                print(f"Found {len(source_values)} source values, using same data as reference")
                source1 = "multiple_sources"
                source2 = "multiple_sources"
                ref_adata = adata.copy()
                query_adata = adata.copy()
        else:
            print("No 'source' column found, using same data as reference")
            source1 = "same_data"
            source2 = "same_data"
            ref_adata = adata.copy()
            query_adata = adata.copy()
    
    # Now source1 and source2 are available throughout the rest of the function
    print(f"Source1: {source1}, Source2: {source2}")
    
    
    # Step 3: Find embeddings (same as original)
    embedding_keys = [key for key in query_adata.obsm.keys() if key.startswith('X_')]
    print(f"Found embeddings: {embedding_keys}")
    
    results = {}
    
    # Step 4: Process each embedding
    for embedding_name in embedding_keys:
        print(f"\n--- Processing {embedding_name} ---")
        
        if embedding_name not in query_adata.obsm or embedding_name not in ref_adata.obsm:
            print(f"Skipping {embedding_name} - not found in both datasets")
            continue
        
        if embedding_name == 'X_umap':
            print(f"Skipping {embedding_name} - explicitly excluded")
            continue
        
        # Step 5: Compute t-SNE
        # Create a combined dataset for t-SNE computation : changed here from met
        
        combined_adata = ref_adata.concatenate(query_adata, batch_key='batch_temp')
        combined_adata_with_tsne = compute_tsne_for_embedding(combined_adata, embedding_name, n_jobs=n_jobs)
        
        # Add t-SNE to split datasets
        tsne_key = f"{embedding_name}_tsne"
        if tsne_key in combined_adata_with_tsne.obsm:
            print("Splitting t-SNE results back to original datasets")
            
            # Get the batch information to split back
            ref_batch_mask = combined_adata_with_tsne.obs['batch_temp'] == '0'  # First batch (ref_adata)
            query_batch_mask = combined_adata_with_tsne.obs['batch_temp'] == '1'  # Second batch (query_adata)
            
            # Add t-SNE embeddings to split datasets
            ref_adata.obsm[tsne_key] = combined_adata_with_tsne.obsm[tsne_key][ref_batch_mask]
            query_adata.obsm[tsne_key] = combined_adata_with_tsne.obsm[tsne_key][query_batch_mask]
            
            print(f"Added {tsne_key} to ref_adata with shape: {ref_adata.obsm[tsne_key].shape}")
            print(f"Added {tsne_key} to query_adata with shape: {query_adata.obsm[tsne_key].shape}")
        
        
        # Step 6-7: Classification (same as original)
        ref_embeddings = ref_adata.obsm[embedding_name]
        ref_labels = ref_adata.obs["labels"].values
        query_embeddings = query_adata.obsm[embedding_name]
        query_labels = query_adata.obs["labels"].values
        
        print(f"Training KNN classifier on {embedding_name}")
        knn = KNeighborsClassifier(n_neighbors=10, metric='cosine')
        knn.fit(ref_embeddings, ref_labels)
        
        predictions = knn.predict(query_embeddings)
        accuracy = accuracy_score(query_labels, predictions)
        cv_scores = cross_val_score(knn, ref_embeddings, ref_labels, cv=5)
        cv_accuracy = cv_scores.mean()
        
        print(f"Results for {embedding_name}:")
        print(f"  Cross-validation accuracy: {cv_accuracy:.3f}")
        print(f"  Transfer accuracy: {accuracy:.3f}")
        
        # Step 8: t-SNE classification
        tsne_key = f"{embedding_name}_tsne"
        tsne_accuracy = None
        if tsne_key in query_adata.obsm and tsne_key in ref_adata.obsm:
            knn_tsne = KNeighborsClassifier(n_neighbors=10)
            knn_tsne.fit(ref_adata.obsm[tsne_key], ref_labels)
            tsne_predictions = knn_tsne.predict(query_adata.obsm[tsne_key])
            tsne_accuracy = accuracy_score(query_labels, tsne_predictions)
            print(f"  t-SNE accuracy: {tsne_accuracy:.3f}")
        
        # Store results
        embedding_results = {
            'cv_accuracy': cv_accuracy,
            'transfer_accuracy': accuracy,
            'tsne_accuracy': tsne_accuracy
        }
        results[embedding_name] = embedding_results
        
        # Update results table
        embedding_clean = embedding_name.replace('X_', '')
        display_name = 'RAW data (original_X)' if embedding_name == 'original_X' else embedding_clean
        
        results_table[display_name] = {
            'Reference CV': f"{cv_accuracy:.3f}",
            'Query Transfer': f"{accuracy:.3f}",
        }
        if tsne_accuracy is not None:
            results_table[display_name]['t-SNE Transfer'] = f"{tsne_accuracy:.3f}"
        
        # Step 9: Create transformation plots instead of regular plots. Changes here from met
        print(f"Creating transformation plot for {embedding_name}")
        if embedding_name == 'X_pca':
            # For PCA, create plots for both t-SNE methods
            tsne_key = f"{embedding_name}_tsne"
            if tsne_key in combined_adata_with_tsne.obsm:
                create_transformation_plot_adapted(
                    combined_adata_with_tsne, ref_adata, query_adata, 
                    tsne_key, f"{embedding_name}_default", embedding_results
                )
            
            multiscale_tsne_key = "X_pca_multiscale_tsne"
            if multiscale_tsne_key in combined_adata_with_tsne.obsm:
                create_transformation_plot_adapted(
                    combined_adata_with_tsne, ref_adata, query_adata, 
                    multiscale_tsne_key, f"{embedding_name}_multiscale", embedding_results
                )
        else:
            # For other embeddings, use default t-SNE
            tsne_key = f"{embedding_name}_tsne"
            if tsne_key in combined_adata_with_tsne.obsm:
                create_transformation_plot_adapted(
                    combined_adata_with_tsne, ref_adata, query_adata, 
                    tsne_key, embedding_name, embedding_results
                )
    
    # Step 10: Create results table (same as original)
    if results_table:
        source1 = source_values[0] if 'source_values' in locals() and len(source_values) >= 1 else "unknown"
        source2 = source_values[1] if 'source_values' in locals() and len(source_values) >= 2 else "unknown"
        
        # ref_tissue = ref_adata.uns.get('tissue', 'unknown')
        # query_tissue = query_adata.uns.get('tissue', 'unknown')
        
        # ref_tissue_raw = ref_adata.uns.get('tissue', 'unknown')
        ref_tissue_raw = ref_adata.uns.get('tissue', 
            ref_adata.obs['dataset_tissue'].iloc[0] if 'dataset_tissue' in ref_adata.obs.columns else 'unknown')

        # query_tissue_raw = query_adata.uns.get('tissue', 'unknown')
        query_tissue_raw = query_adata.uns.get('tissue', 
            query_adata.obs['dataset_tissue'].iloc[0] if 'dataset_tissue' in query_adata.obs.columns else 'unknown')



        # Get unique values if it's an array
        if isinstance(ref_tissue_raw, (list, np.ndarray)):
            ref_tissue = list(set(ref_tissue_raw)) if len(set(ref_tissue_raw)) > 1 else ref_tissue_raw[0]
        else:
            ref_tissue = ref_tissue_raw

        if isinstance(query_tissue_raw, (list, np.ndarray)):
            query_tissue = list(set(query_tissue_raw)) if len(set(query_tissue_raw)) > 1 else query_tissue_raw[0]
        else:
            query_tissue = query_tissue_raw
        
        # ref_organism = ref_adata.uns.get('organism', 'unknown')
        ref_organism = ref_adata.uns.get('organism', 
            ref_adata.obs['dataset_organism'].iloc[0] if 'dataset_organism' in ref_adata.obs.columns else 'unknown')

        # query_organism = query_adata.uns.get('organism', 'unknown')
        query_organism = query_adata.uns.get('organism', 
            query_adata.obs['dataset_organism'].iloc[0] if 'dataset_organism' in query_adata.obs.columns else 'unknown')
        ref_cell_count = ref_adata.n_obs
        query_cell_count = query_adata.n_obs
        
        metadata = {
            'ref_source': source1,
            'query_source': source2,
            'ref_tissue': ref_tissue,
            'query_tissue': query_tissue,
            'ref_organism': ref_organism,
            'query_organism': query_organism,
            'ref_cell_count': ref_cell_count,
            'query_cell_count': query_cell_count
        }
        
        print(" | ".join([f"{k}: {v}" for k, v in metadata.items()]))
        
        base_filename = f"results_table_{source1}_{source2}"    
        create_results_table(results_table, source1, source2, base_filename, metadata=metadata)
        print("Results table created successfully.")
        print(f"\nCompleted processing all embeddings for {file_path}")

        return results_table, metadata
    return {}, {}

def compute_tsne_for_embedding(adata, embedding_key, n_jobs = 2):
    """
    Simple wrapper to compute t-SNE from an embedding
    """
    adata_copy = adata.copy()
    
    # Skip if it's already UMAP (2D visualization)
    if 'umap' in embedding_key.lower():
        return adata_copy
    
    # Use your existing t-SNE functions
    if embedding_key == 'X_pca':
        # Use both methods for PCA
        # First use Pavlin's method
        adata_copy = compute_tsne_embedding_pavlin(adata_copy, embedding_key,n_jobs=n_jobs, output_key="X_pca_multiscale_tsne")
        # Then use default method
        adata_copy = compute_tsne_embedding(adata_copy, embedding_key,n_jobs=n_jobs, output_key=f"{embedding_key}_tsne")
        return adata_copy
    else:
        # Use default method for others
        return compute_tsne_embedding(adata_copy, embedding_key, output_key=f"{embedding_key}_tsne")

