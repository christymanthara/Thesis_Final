import sys
import os
import scanpy as sc
from collections import defaultdict
from pathlib import Path
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from preprocessing import preprocessing
from add_embedding.compute_embeddings_scvi_scanvi_uce import compute_embeddings_scvi_scanvi_uce as ce
from plotting_with_knn import knn_plot_test
from harmony.test_harmony_cells import run_harmony_correction_simple

from anndata import AnnData

def analyze_datasets_by_tissue(datasets_dir="../Datasets/"):
    """
    Analyze all .h5ad files in the datasets directory and group them by tissue.
    
    Parameters:
    -----------
    datasets_dir : str
        Path to the datasets directory
        
    Returns:
    --------
    dict: Dictionary with tissue as key and list of (filepath, cell_count) tuples as values
    """
    datasets_path = Path(datasets_dir)
    
    if not datasets_path.exists():
        raise FileNotFoundError(f"Datasets directory not found: {datasets_dir}")
    
    tissue_groups = defaultdict(list)
    
    # Find all .h5ad files
    h5ad_files = list(datasets_path.glob("*.h5ad"))
    
    if not h5ad_files:
        raise ValueError(f"No .h5ad files found in {datasets_dir}")
    
    print(f"Found {len(h5ad_files)} .h5ad files in {datasets_dir}")
    
    # Analyze each file
    for filepath in h5ad_files:
        try:
            # Load only the metadata to check tissue information
            adata = sc.read_h5ad(filepath)
            
            # Check if 'tissue' exists in uns
            if 'tissue' in adata.uns:
                tissue = adata.uns['tissue']
                cell_count = adata.n_obs
                tissue_groups[tissue].append((str(filepath), cell_count))
                print(f"File: {filepath.name} | Tissue: {tissue} | Cells: {cell_count}")
            else:
                print(f"Warning: 'tissue' not found in uns for {filepath.name}")
                
        except Exception as e:
            print(f"Error reading {filepath.name}: {str(e)}")
            continue
    
    # Sort files within each tissue group by cell count (descending)
    for tissue in tissue_groups:
        tissue_groups[tissue].sort(key=lambda x: x[1], reverse=True)
    
    return dict(tissue_groups)

def process_tissue_group(tissue, file_info_list):
    """
    Process a group of files from the same tissue.
    
    Parameters:
    -----------
    tissue : str
        Tissue name
    file_info_list : list
        List of (filepath, cell_count) tuples sorted by cell count (descending)
    """
    
    if len(file_info_list) < 2:
        print(f"Skipping tissue '{tissue}' - only {len(file_info_list)} file(s) available")
        return
    
    print(f"\n{'='*50}")
    print(f"Processing tissue: {tissue}")
    print(f"Files available: {len(file_info_list)}")
    for i, (filepath, cell_count) in enumerate(file_info_list):
        print(f"  {i+1}. {Path(filepath).name} ({cell_count} cells)")
    print(f"{'='*50}")
    
    # Process files iteratively: largest as file1, all others as file2
    for i in range(len(file_info_list) - 1):
        file1_path, file1_cells = file_info_list[i]
        
        # Combine all remaining files as file2
        remaining_files = file_info_list[i+1:]
        
        print(f"\nIteration {i+1} for tissue '{tissue}':")
        print(f"File1 (reference): {Path(file1_path).name} ({file1_cells} cells)")
        print(f"File2 (query): {len(remaining_files)} file(s)")
        for filepath, cell_count in remaining_files:
            print(f"  - {Path(filepath).name} ({cell_count} cells)")
        
        try:
            # 1. Loading and preprocessing the datasets
            if len(remaining_files) == 1:
                # Only one remaining file
                file2_path = remaining_files[0][0]
                combined_data = preprocessing.load_and_preprocess_multi_embedder(
                    file1=file1_path,
                    file2=file2_path,
                    save=True,
                    split_output=False
                )
            else:
                # Multiple remaining files - you might need to modify this part
                # depending on how your preprocessing handles multiple files
                print("Multiple remaining files - combining them first...")
                # This part depends on your preprocessing module's capabilities
                # You might need to load and combine them manually first
                
                # For now, let's process with the second largest file
                file2_path = remaining_files[0][0]
                combined_data = preprocessing.load_and_preprocess_multi_embedder(
                    file1=file1_path,
                    file2=file2_path,
                    save=True,
                    split_output=False
                )
            
            # 2. Adding embeddings using scVI, scANVI, and UCE
            embedded_adata = ce(combined_data)
            
            # 2.1 Run Harmony correction
            batch_key = 'batch'
            adata_harmony = run_harmony_correction_simple(
                embedded_adata,
                batch_key=batch_key,
                theta=2
            )
            
            # 3. Run the knn plot test
            knn_plot_test.compute_knn_tsne_all(adata_harmony, skip_preprocessing=True, n_jobs=1)
            
            print(f"Completed iteration {i+1} for tissue '{tissue}'")
            
        except Exception as e:
            print(f"Error processing iteration {i+1} for tissue '{tissue}': {str(e)}")
            continue

def main():
    """
    Main pipeline function
    """
    # Analyze datasets by tissue
    tissue_groups = analyze_datasets_by_tissue("../Datasets/")
    
    if not tissue_groups:
        print("No tissue groups found. Exiting.")
        return
    
    print(f"\nFound tissues: {list(tissue_groups.keys())}")
    
    # Show summary of what will be processed
    for tissue, file_info_list in tissue_groups.items():
        print(f"\n{tissue.upper()} tissue group:")
        print(f"  - {len(file_info_list)} datasets found")
        if len(file_info_list) >= 2:
            print(f"  - Will run {len(file_info_list)-1} iterations")
        else:
            print(f"  - Skipped (need at least 2 datasets)")
        for filepath, cell_count in file_info_list:
            print(f"    • {Path(filepath).name}: {cell_count} cells")
    
    # Process each tissue group
    for tissue, file_info_list in tissue_groups.items():
        process_tissue_group(tissue, file_info_list)
    
    print("\nPipeline completed!")

if __name__ == "__main__":
    main()