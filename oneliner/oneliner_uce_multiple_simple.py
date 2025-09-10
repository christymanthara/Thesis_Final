import sys
import os
import subprocess
import scanpy as sc
from collections import defaultdict
from pathlib import Path
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simple_code import preprocessing
from simple_code.compute_embeddings_scvi_scanvi_uce import compute_embeddings_scvi_scanvi_uce as ce
from harmony.test_harmony_cells import run_harmony_correction_simple
from simple_code import knn_plot_test_simple

from anndata import AnnData


def run_uce_processing(adata_path, output_dir="../output/", 
                      model_loc="/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch", 
                      nlayers=33, uce_dir="UCE"):
    """
    Run UCE processing on a single AnnData file using command line
    
    Args:
        adata_path (str): Path to the input .h5ad file
        output_dir (str): Directory where UCE output will be saved
        model_loc (str): Path to the UCE model file
        nlayers (int): Number of layers parameter for UCE
        uce_dir (str): Directory containing the UCE eval_single_anndata.py script
    
    Returns:
        str: Path to the generated UCE file
    """
    # Ensure output directory exists
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Get the full path to the UCE script
    uce_script_path = os.path.join(uce_dir, "eval_single_anndata.py")
    
    # Check if the UCE script exists
    if not os.path.exists(uce_script_path):
        print(f"Error: UCE script not found at {uce_script_path}")
        return None
    
    # Construct the UCE command
    python_executable = sys.executable
    uce_command = [
        python_executable, uce_script_path,
        "--adata_path", adata_path,
        "--filter", "False",
        "--dir", output_dir,
        "--nlayers", str(nlayers),
        "--model_loc", model_loc
    ]
    
    try:
        print(f"Running UCE processing for {adata_path}...")
        result = subprocess.run(uce_command, check=True, capture_output=True, text=True)
        print(f"UCE processing completed successfully for {adata_path}")
        print("STDOUT:", result.stdout)
        
        # Generate expected output filename
        input_filename = Path(adata_path).stem
        
        # Convert relative path to absolute path if needed
        if os.path.isabs(output_dir):
            uce_output_path = os.path.join(output_dir, f"{input_filename}_uce_adata.h5ad")
        else:
            abs_output_dir = os.path.abspath(output_dir)
            uce_output_path = os.path.join(abs_output_dir, f"{input_filename}_uce_adata.h5ad")
        
        # Verify the output file was created
        if os.path.exists(uce_output_path):
            print(f"UCE output file created: {uce_output_path}")
            return uce_output_path
        else:
            print(f"Warning: Expected UCE output file not found at {uce_output_path}")
            
            # Additional debugging: try to find the file in the current directory structure
            possible_paths = [
                os.path.join("../output/", f"{input_filename}_uce_adata.h5ad"),
                os.path.join("./output/", f"{input_filename}_uce_adata.h5ad"),
                os.path.join("output/", f"{input_filename}_uce_adata.h5ad"),
                f"{input_filename}_uce_adata.h5ad"
            ]
            
            print("Searching for output file in alternative locations:")
            for path in possible_paths:
                abs_path = os.path.abspath(path)
                print(f"  Checking: {abs_path}")
                if os.path.exists(abs_path):
                    print(f"  Found at: {abs_path}")
                    return abs_path
            
            return None
            
    except subprocess.CalledProcessError as e:
        print(f"Error running UCE processing for {adata_path}: {e}")
        print("STDERR:", e.stderr)
        return None


def process_datasets_with_uce(dataset_paths, uce_dir="UCE", output_dir="../output/", 
                             model_loc="/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch", 
                             nlayers=33):
    """
    Process multiple datasets with UCE before combining them
    
    Args:
        dataset_paths (list): List of paths to dataset (.h5ad files)
        uce_dir (str): Directory containing the UCE eval_single_anndata.py script
        output_dir (str): Directory where UCE output will be saved
        model_loc (str): Path to the UCE model file
        nlayers (int): Number of layers parameter for UCE
        
    Returns:
        list: Paths to the UCE-processed files
    """
    uce_files = []
    
    # Process each dataset with UCE
    for dataset_path in dataset_paths:
        print(f"\n{'='*50}")
        print(f"Processing {dataset_path} with UCE")
        print(f"{'='*50}")
        
        uce_output = run_uce_processing(
            adata_path=dataset_path,
            output_dir=output_dir,
            model_loc=model_loc,
            nlayers=nlayers,
            uce_dir=uce_dir
        )
        
        if uce_output:
            uce_files.append(uce_output)
        else:
            print(f"Failed to process {dataset_path} with UCE")
            # Fallback to original file if UCE processing fails
            uce_files.append(dataset_path)
    
    return uce_files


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
                # Try to infer tissue from filename or other metadata
                tissue = "unknown"
                cell_count = adata.n_obs
                tissue_groups[tissue].append((str(filepath), cell_count))
                
        except Exception as e:
            print(f"Error reading {filepath.name}: {str(e)}")
            continue
    
    # Sort files within each tissue group by cell count (descending)
    for tissue in tissue_groups:
        tissue_groups[tissue].sort(key=lambda x: x[1], reverse=True)
    
    return dict(tissue_groups)


def process_tissue_group(tissue, file_info_list, enable_uce=True, 
                        uce_config=None, batch_key='batch'):
    """
    Process a group of files from the same tissue with integrated UCE processing.
    
    Parameters:
    -----------
    tissue : str
        Tissue name
    file_info_list : list
        List of (filepath, cell_count) tuples sorted by cell count (descending)
    enable_uce : bool
        Whether to enable UCE processing
    uce_config : dict
        UCE configuration parameters
    batch_key : str
        Batch key for harmony correction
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
    
    # Default UCE configuration
    if uce_config is None:
        uce_config = {
            'uce_dir': "/shared/home/christy.jo.manthara/batch-effect-analysis/UCE",
            'output_dir': "../output/",
            'model_loc': "/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch",
            'nlayers': 33
        }
    
    # Process files iteratively: largest as file1, all others as file2
    for i in range(len(file_info_list) - 1):
        file1_path, file1_cells = file_info_list[i]
        
        # For simplicity, process with the next largest file
        file2_path, file2_cells = file_info_list[i+1]
        
        print(f"\nIteration {i+1} for tissue '{tissue}':")
        print(f"File1 (reference): {Path(file1_path).name} ({file1_cells} cells)")
        print(f"File2 (query): {Path(file2_path).name} ({file2_cells} cells)")
        
        try:
            # Step 0: UCE Processing (Optional)
            if enable_uce:
                print(f"\n{'='*40}")
                print("STEP 0: UCE EMBEDDINGS PROCESSING")
                print(f"{'='*40}")
                
                uce_processed_files = process_datasets_with_uce(
                    dataset_paths=[file1_path, file2_path],
                    **uce_config
                )
                
                if len(uce_processed_files) != 2:
                    print("Error: Could not process both datasets with UCE, falling back to original files")
                    processed_file1, processed_file2 = file1_path, file2_path
                else:
                    processed_file1, processed_file2 = uce_processed_files
                    print(f"UCE processed files:")
                    print(f"  File 1: {processed_file1}")
                    print(f"  File 2: {processed_file2}")
            else:
                print("Skipping UCE processing, using original files...")
                processed_file1, processed_file2 = file1_path, file2_path
            
            # Step 1: Loading and preprocessing the datasets
            print(f"\n{'='*40}")
            print("STEP 1: LOADING AND PREPROCESSING DATASETS")
            print(f"{'='*40}")
            
            combined_data = preprocessing.load_and_preprocess_multi_embedder(
                file1=processed_file1,
                file2=processed_file2,
                save=True,
                split_output=False
            )
            
            print(f"📦 Available keys in uns after step1: {list(combined_data.uns.keys())}")
            
            # Step 2: Adding embeddings using scVI, scANVI
            print(f"\n{'='*40}")
            print("STEP 2: ADDING ADDITIONAL EMBEDDINGS (scVI, scANVI)")
            print(f"{'='*40}")
            
            embedded_adata = ce(combined_data)
            
            print(f"📦 Available keys in uns after step2: {list(embedded_adata.uns.keys())}")
            
            # Step 2.5: Run Harmony correction
            print(f"\n{'='*40}")
            print("STEP 2.5: HARMONY CORRECTION")
            print(f"{'='*40}")
            
            adata_harmony = run_harmony_correction_simple(
                embedded_adata,
                batch_key=batch_key,
                theta=2
            )
            
            print(f"📦 Available keys in uns after step2.5: {list(adata_harmony.uns.keys())}")
            
            # Step 3: Run the knn plot test
            print(f"\n{'='*40}")
            print("STEP 3: KNN PLOT TEST")
            print(f"{'='*40}")
            
            knn_plot_test_simple.compute_knn_tsne_simple(adata_harmony)
            
            print(f"Completed iteration {i+1} for tissue '{tissue}'")
            
        except Exception as e:
            print(f"Error processing iteration {i+1} for tissue '{tissue}': {str(e)}")
            continue


def run_simple_pipeline(dataset1_path, dataset2_path, enable_uce=True, 
                       uce_config=None, batch_key="source"):
    """
    Run the simple pipeline for two specific datasets (from paste-2.txt logic)
    
    Parameters:
    -----------
    dataset1_path : str
        Path to first dataset
    dataset2_path : str
        Path to second dataset
    enable_uce : bool
        Whether to enable UCE processing
    uce_config : dict
        UCE configuration parameters
    batch_key : str
        Batch key for harmony correction
    """
    print("Starting simple pipeline...")
    
    # Default UCE configuration
    if uce_config is None:
        uce_config = {
            'uce_dir': "/shared/home/christy.jo.manthara/batch-effect-analysis/UCE",
            'output_dir': "../output/",
            'model_loc': "/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch",
            'nlayers': 33
        }
    
    # Step 0: Process datasets with UCE (Optional)
    if enable_uce:
        print("\n" + "="*60)
        print("STEP 0: UCE EMBEDDINGS PROCESSING")
        print("="*60)
        
        uce_processed_files = process_datasets_with_uce(
            dataset_paths=[dataset1_path, dataset2_path],
            **uce_config
        )
        
        if len(uce_processed_files) != 2:
            print("Error: Could not process both datasets with UCE, falling back to original files")
            file1_path = dataset1_path
            file2_path = dataset2_path
        else:
            print(f"\nUCE processed files:")
            for i, file_path in enumerate(uce_processed_files, 1):
                print(f"  File {i}: {file_path}")
            file1_path = uce_processed_files[0]
            file2_path = uce_processed_files[1]
    else:
        print("\nSkipping UCE processing, using original files...")
        file1_path = dataset1_path
        file2_path = dataset2_path
    
    # Step 1: Loading and preprocessing the datasets
    print("\n" + "="*60)
    print("STEP 1: LOADING AND PREPROCESSING DATASETS")
    print("="*60)
    
    combined_data = preprocessing.load_and_preprocess_multi_embedder(
        file1=file1_path,
        file2=file2_path,
        save=False,
        split_output=False
    )
    
    print(f"📦 Available keys in uns after step1: {list(combined_data.uns.keys())}")
    
    # Step 2: Adding embeddings using scVI, scANVI
    print("\n" + "="*60)
    print("STEP 2: ADDING ADDITIONAL EMBEDDINGS (scVI, scANVI)")
    print("="*60)
    
    embedded_adata = ce(combined_data)
    
    print(f"📦 Available keys in uns after step2: {list(embedded_adata.uns.keys())}")
    
    # Step 2.5: Add harmony embedding
    print("\n" + "="*60)
    print("STEP 2.5: HARMONY CORRECTION")
    print("="*60)
    
    adata_harmony = run_harmony_correction_simple(embedded_adata, batch_key=batch_key)
    
    print(f"📦 Available keys in uns after step2.5: {list(adata_harmony.uns.keys())}")
    
    # Step 3: Run the knn plot test
    print("\n" + "="*60)
    print("STEP 3: KNN PLOT TEST")
    print("="*60)
    
    knn_plot_test_simple.compute_knn_tsne_simple(adata_harmony)
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)


def main():
    """
    Main pipeline function with options for both tissue-based and simple processing
    """
    
    # Configuration
    ENABLE_UCE = True  # Set to False to skip UCE processing
    PROCESSING_MODE = "tissue"  # Options: "tissue", "simple"
    
    # UCE Configuration
    UCE_CONFIG = {
        'uce_dir': "/shared/home/christy.jo.manthara/batch-effect-analysis/UCE",
        'output_dir': "../output/",
        'model_loc': "/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch",
        'nlayers': 33
    }
    
    if PROCESSING_MODE == "simple":
        # Simple mode: Process two specific datasets (from paste-2.txt)
        dataset1_path = "/shared/home/christy.jo.manthara/Datasets/baron_2016h.h5ad"
        dataset2_path = "/shared/home/christy.jo.manthara/Datasets/xin_2016.h5ad"
        
        run_simple_pipeline(
            dataset1_path=dataset1_path,
            dataset2_path=dataset2_path,
            enable_uce=ENABLE_UCE,
            uce_config=UCE_CONFIG,
            batch_key="source"
        )
        
    elif PROCESSING_MODE == "tissue":
        # Tissue mode: Process all datasets grouped by tissue (from paste.txt)
        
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
            process_tissue_group(
                tissue=tissue, 
                file_info_list=file_info_list,
                enable_uce=ENABLE_UCE,
                uce_config=UCE_CONFIG,
                batch_key='batch'
            )
        
        print("\nTissue-based pipeline completed!")
    
    else:
        print(f"Unknown processing mode: {PROCESSING_MODE}")
        print("Available modes: 'simple', 'tissue'")


if __name__ == "__main__":
    main()