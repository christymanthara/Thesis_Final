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
from simple_code.knn_plot_table_integrated import create_results_table
from simple_code.pavlin_preprocess_anndata import process_single_anndata
from simple_code.pavlin_plot_on_top_anndata import transform_tsne_single
from simple_code.knn_plot_test_integrated_plot import compute_knn_tsne_simple_with_transformation_plots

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


def run_simple_pipeline(dataset1_path, dataset2_path,
                        enable_pavlin=False,  # NEW
                       enable_integrated=False,  # NEW
                       analysis_mode='standard',  # NEW
                        enable_uce=True, 
                       uce_config=None, batch_key="source"):
    """
    Run the enhanced simple pipeline for two specific datasets with comprehensive results generation
    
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
        
    Returns:
    --------
    tuple: (results_dict, df_query, df_reference, metadata)
        - results_dict: Dictionary containing all method results
        - df_query: DataFrame with query results
        - df_reference: DataFrame with reference results  
        - metadata: Dictionary with pipeline metadata
    """
    
    print("🚀 Starting Enhanced Simple Pipeline...")
    print(f"Reference dataset: {dataset1_path}")
    print(f"Query dataset: {dataset2_path}")
    
    transform_ref_path = dataset1_path
    transform_new_path = dataset2_path
    
    # Check if files exist
    if not os.path.exists(dataset1_path):
        raise FileNotFoundError(f"Reference file not found: {dataset1_path}")
    
    if not os.path.exists(dataset2_path):
        raise FileNotFoundError(f"Query file not found: {dataset2_path}")
    
    # Default UCE configuration
    if uce_config is None:
        uce_config = {
            'uce_dir': "/shared/home/christy.jo.manthara/batch-effect-analysis/UCE",
            'output_dir': "../output/",
            'model_loc': "/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch",
            'nlayers': 33
        }
    
    try:
        # Step 0: Process datasets with UCE (Optional)
        if enable_uce:
            print("\n" + "="*60)
            print("STEP 0: UCE EMBEDDINGS PROCESSING")
            print("="*60)
            
            try:
                uce_processed_files = process_datasets_with_uce(
                    dataset_paths=[dataset1_path, dataset2_path],
                    **uce_config
                )
                
                if len(uce_processed_files) != 2:
                    print("⚠️  Could not process both datasets with UCE, falling back to original files")
                    file1_path = dataset1_path
                    file2_path = dataset2_path
                else:
                    print(f"✅ UCE processed files:")
                    for i, file_path in enumerate(uce_processed_files, 1):
                        print(f"     File {i}: {file_path}")
                    file1_path = uce_processed_files[0]
                    file2_path = uce_processed_files[1]
            except Exception as e:
                print(f"❌ Error in UCE processing: {str(e)}")
                print("⚠️  Falling back to original files...")
                file1_path = dataset1_path
                file2_path = dataset2_path
        else:
            print("\nℹ️  Skipping UCE processing, using original files...")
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
        
        print(f"📦 Available keys in uns after step 1 (Unstructured Data):")
        print(list(combined_data.uns.keys()) if hasattr(combined_data, 'uns') else "No 'uns' attribute")
        
        # Step 2: Adding embeddings using scVI, scANVI
        print("\n" + "="*60)
        print("STEP 2: ADDING ADDITIONAL EMBEDDINGS (scVI, scANVI, UCE)")
        print("="*60)
        
        embedded_adata = ce(combined_data)
        
        print(f"📦 Available keys in uns after step 2:")
        print(list(embedded_adata.uns.keys()) if hasattr(embedded_adata, 'uns') else "No 'uns' attribute")
        
        # Step 2.5: Add harmony embedding
        print("\n" + "="*60)
        print("STEP 2.5: HARMONY CORRECTION")
        print("="*60)
        
        adata_harmony = run_harmony_correction_simple(embedded_adata, batch_key=batch_key)
        
        print(f"📦 Available keys in uns after step 2.5:")
        print(list(adata_harmony.uns.keys()) if hasattr(adata_harmony, 'uns') else "No 'uns' attribute")
        
        # Step 3: Run the knn plot test and get results
        print("\n" + "="*60)
        print("STEP 3: KNN AND t-SNE ANALYSIS")
        print("="*60)
        
        # results_dict, metadata = knn_plot_test_simple.compute_knn_tsne_simple(adata_harmony)
        results1, metadata1 = compute_knn_tsne_simple_with_transformation_plots(adata_harmony)
        
        print(f"✅ Analysis completed with {len(results1)} methods")
        
        # Step 4: Create comprehensive results tables
        print("\n" + "="*60)
        print("STEP 4: GENERATING RESULTS TABLES")
        print("="*60)
        
        print("\n=== Running Second Pipeline (Pavlin's) ===")
        
        try:
            # Step 1: Process reference data
            print("Step 1: Processing reference data...")
            transformed_ref_adata = process_single_anndata(transform_ref_path)
            
            # Step 2: Transform new data and get results
            print("Step 2: Transforming new data and computing results...")
            transformed_data, results2 = transform_tsne_single(transformed_ref_adata, transform_new_path)
            
        except Exception as e:
            print(f"❌ Error in second pipeline: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            # If second pipeline fails, continue with first pipeline results only
            print("⚠️  Continuing with first pipeline results only...")
            results2 = {}
            
        print("\n=== Integrating Results ===")
        
        # Merge the results tables
        if results2:
            integrated_results = merge_results_tables(results1, results2)
            print(f"✅ Merged results from both pipelines")
            print(f"   - First pipeline methods: {len(results1)}")
            print(f"   - Second pipeline methods: {len(results2)}")
            print(f"   - Total integrated methods: {len(integrated_results)}")
        else:
            integrated_results = results1
            print(f"ℹ️  Using first pipeline results only: {len(integrated_results)} methods")
        
        # Use your existing create_results_table function
        try:
            source1 = metadata1.get('ref_source', 'ref') if metadata1 else 'ref'
            source2 = metadata1.get('query_source', 'query') if metadata1 else 'query'
            base_filename = f"integrated_{source1}_{source2}"
            
            print(f"Creating results table with sources: {source1} vs {source2}")
            
            df_query, df_reference = create_results_table(
                integrated_results,
                source1, 
                source2, 
                base_filename, 
                metadata=metadata1
            )
            
            print(f"✅ Results successfully processed and saved!")
            return integrated_results, df_query, df_reference
            
        except Exception as e:
            print(f"❌ Error in create_results_table: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            # Return raw results even if table creation fails
            return integrated_results, None, None
        
        
        
        # try:
        #     # Extract source information from metadata or use defaults
        #     source1 = metadata.get('ref_source', 'ref') if metadata else 'ref'
        #     source2 = metadata.get('query_source', 'query') if metadata else 'query'
        #     base_filename = f"simple_pipeline_{source1}_{source2}"
            
        #     print(f"Creating results table with sources: {source1} vs {source2}")
            
        #     df_query, df_reference = create_results_table(
        #         results_dict,
        #         source1, 
        #         source2, 
        #         base_filename, 
        #         metadata=metadata
        #     )
            
        #     print(f"✅ Results tables successfully created!")
            
        # except Exception as e:
        #     print(f"❌ Error in create_results_table: {str(e)}")
        #     print(f"Error type: {type(e).__name__}")
        #     # Return raw results even if table creation fails
        #     df_query, df_reference = None, None
 
 
 #==================================================================       
        # print("\n" + "="*60)
        # print("🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        # print("="*60)
        
        # if results_dict:
        #     print(f"📊 Results Summary:")
        #     print(f"   - Total methods analyzed: {len(results_dict)}")
        #     print(f"   - Methods included:")
        #     for method in results_dict.keys():
        #         print(f"     • {method}")
        
        # if df_query is not None:
        #     print(f"   - Query results shape: {df_query.shape}")
        # if df_reference is not None:
        #     print(f"   - Reference results shape: {df_reference.shape}")
            
        # print("\n✅ Results have been saved to:")
        # print("   - knn_results_accumulated.pkl")
        # print("   - CSV files with comprehensive results")
        # print("   - Excel files with metadata")
        # print("   - Enhanced visualizations")
        
        # return results_dict, df_query, df_reference, metadata
        
    except Exception as e:
        print(f"\n❌ PIPELINE FAILED!")
        print(f"Error: {str(e)}")
        print(f"Error type: {type(e).__name__}")
        
        # Print traceback for debugging
        import traceback
        print("\nFull traceback:")
        traceback.print_exc()
        
        # Return None values to indicate failure
        return None, None, None, None


def run_simple_pipeline_safe(dataset1_path, dataset2_path, enable_uce=True, 
                            uce_config=None, batch_key="source"):
    """
    Safe wrapper for run_simple_pipeline with additional error handling
    
    This function ensures that even if the pipeline fails, it returns 
    meaningful information about what went wrong.
    
    Returns:
    --------
    dict: Status dictionary with 'success', 'results', 'error' keys
    """
    
    try:
        results = run_simple_pipeline(
            dataset1_path=dataset1_path,
            dataset2_path=dataset2_path,
            enable_uce=enable_uce,
            uce_config=uce_config,
            batch_key=batch_key
        )
        
        results_dict, df_query, df_reference, metadata = results
        
        if results_dict is not None:
            return {
                'success': True,
                'results': {
                    'results_dict': results_dict,
                    'df_query': df_query,
                    'df_reference': df_reference,
                    'metadata': metadata
                },
                'error': None
            }
        else:
            return {
                'success': False,
                'results': None,
                'error': "Pipeline completed but returned no results"
            }
            
    except Exception as e:
        return {
            'success': False,
            'results': None,
            'error': f"{type(e).__name__}: {str(e)}"
        }


# Example usage function
def main_simple_pipeline():
    """
    Example usage of the enhanced simple pipeline
    """
    
    # Example file paths - modify these for your actual data
    dataset1_path = "/shared/home/christy.jo.manthara/Datasets/baron_2016h.h5ad"
    dataset2_path = "/shared/home/christy.jo.manthara/Datasets/xin_2016.h5ad"
    
    print("🚀 Starting Simple Pipeline Analysis")
    print(f"Dataset 1: {dataset1_path}")
    print(f"Dataset 2: {dataset2_path}")
    
    # Run the safe pipeline
    status = run_simple_pipeline_safe(
        dataset1_path=dataset1_path,
        dataset2_path=dataset2_path,
        enable_uce=True,
        batch_key="source"
    )
    
    if status['success']:
        print("\n✅ Pipeline completed successfully!")
        results = status['results']
        print(f"Methods analyzed: {len(results['results_dict'])}")
        
        if results['df_query'] is not None:
            print(f"Query results available: {results['df_query'].shape}")
        if results['df_reference'] is not None:
            print(f"Reference results available: {results['df_reference'].shape}")
            
    else:
        print(f"\n❌ Pipeline failed: {status['error']}")

def merge_results_tables(table1, table2):
    """
    Merge two results tables, handling potential conflicts.
    
    Args:
        table1 (dict): First results table
        table2 (dict): Second results table
    
    Returns:
        dict: Merged results table
    """
    merged_table = {}
    
    # Copy all entries from first table
    for method_name, metrics in table1.items():
        merged_table[method_name] = metrics.copy() if hasattr(metrics, 'copy') else metrics
    
    # Add entries from second table
    for method_name, metrics in table2.items():
        if method_name in merged_table:
            # If method exists in both, merge the metrics
            if isinstance(merged_table[method_name], dict) and isinstance(metrics, dict):
                merged_table[method_name].update(metrics)
            else:
                # If not dict, create a combined entry
                merged_table[f"{method_name}_pipeline2"] = metrics
        else:
            # If method is new, add it
            merged_table[method_name] = metrics.copy() if hasattr(metrics, 'copy') else metrics
    
    return merged_table

def main():
    """
    Main pipeline function with options for both tissue-based and simple processing
    """
    
    # Configuration
    ENABLE_UCE = True  # Set to False to skip UCE processing
    PROCESSING_MODE = "simple"  # Options: "tissue", "simple"
    
    # UCE Configuration
    UCE_CONFIG = {
        'uce_dir': "/shared/home/christy.jo.manthara/batch-effect-analysis/UCE",
        'output_dir': "../output/",
        'model_loc': "/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch",
        'nlayers': 33
    }
    
    if PROCESSING_MODE == "simple":
        # Simple mode: Process two specific datasets
        dataset1_path = "/shared/home/christy.jo.manthara/Datasets/baron_2016h.h5ad"
        dataset2_path = "/shared/home/christy.jo.manthara/Datasets/xin_2016.h5ad"
        
        print("🚀 Starting Simple Pipeline Analysis")
        print(f"Dataset 1: {dataset1_path}")
        print(f"Dataset 2: {dataset2_path}")
        
        # Check if files exist
        if not os.path.exists(dataset1_path):
            print(f"❌ Dataset 1 not found: {dataset1_path}")
            return
        
        if not os.path.exists(dataset2_path):
            print(f"❌ Dataset 2 not found: {dataset2_path}")
            return
        
        try:
            # Run the enhanced simple pipeline
            # results_dict, df_query, df_reference, metadata = run_simple_pipeline(
            results_dict, df_query, df_reference = run_simple_pipeline(
                dataset1_path=dataset1_path,
                dataset2_path=dataset2_path,
                enable_uce=ENABLE_UCE,
                uce_config=UCE_CONFIG,
                batch_key="source"
            )
            
            # Check if pipeline was successful
            if results_dict is not None:
                print("\n" + "="*50)
                print("🎉 SIMPLE PIPELINE ANALYSIS COMPLETE!")
                print("="*50)
                
                print(f"📊 Results Summary:")
                print(f"   - Total methods analyzed: {len(results_dict)}")
                print(f"   - Methods included:")
                for method in results_dict.keys():
                    print(f"     • {method}")
                
                if df_query is not None:
                    print(f"   - Query results shape: {df_query.shape}")
                if df_reference is not None:
                    print(f"   - Reference results shape: {df_reference.shape}")
                    
                print("\n✅ Results have been saved to:")
                print("   - knn_results_accumulated.pkl")
                print("   - CSV files with comprehensive results")
                print("   - Excel files with metadata")
                print("   - Enhanced visualizations")
            else:
                print("\n❌ Simple pipeline completed but returned no results")
                
        except Exception as e:
            print(f"\n❌ SIMPLE PIPELINE FAILED!")
            print(f"Error: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            
            # Print traceback for debugging
            import traceback
            print("\nFull traceback:")
            traceback.print_exc()
        
    elif PROCESSING_MODE == "tissue":
        # Tissue mode: Process all datasets grouped by tissue
        
        print("🚀 Starting Tissue-Based Pipeline Analysis")
        
        try:
            # Analyze datasets by tissue
            tissue_groups = analyze_datasets_by_tissue("../Datasets/")
            
            if not tissue_groups:
                print("❌ No tissue groups found. Exiting.")
                return
            
            print(f"\n📊 Found tissues: {list(tissue_groups.keys())}")
            
            # Show summary of what will be processed
            total_iterations = 0
            for tissue, file_info_list in tissue_groups.items():
                print(f"\n{tissue.upper()} tissue group:")
                print(f"  - {len(file_info_list)} datasets found")
                if len(file_info_list) >= 2:
                    iterations = len(file_info_list) - 1
                    total_iterations += iterations
                    print(f"  - Will run {iterations} iterations")
                else:
                    print(f"  - ⚠️  Skipped (need at least 2 datasets)")
                for filepath, cell_count in file_info_list:
                    print(f"    • {Path(filepath).name}: {cell_count} cells")
            
            print(f"\n📈 Total iterations planned: {total_iterations}")
            
            # Process each tissue group with enhanced error handling
            successful_tissues = []
            failed_tissues = []
            
            for tissue, file_info_list in tissue_groups.items():
                print(f"\n" + "="*60)
                print(f"PROCESSING {tissue.upper()} TISSUE GROUP")
                print("="*60)
                
                try:
                    # Process tissue group and capture results if your function returns them
                    result = process_tissue_group(
                        tissue=tissue, 
                        file_info_list=file_info_list,
                        enable_uce=ENABLE_UCE,
                        uce_config=UCE_CONFIG,
                        batch_key='batch'
                    )
                    
                    successful_tissues.append(tissue)
                    print(f"✅ {tissue.upper()} tissue group completed successfully!")
                    
                    # If process_tissue_group returns results, you can handle them here
                    if result is not None:
                        print(f"   - Results generated for {tissue} tissue")
                    
                except Exception as e:
                    failed_tissues.append((tissue, str(e)))
                    print(f"❌ {tissue.upper()} tissue group failed!")
                    print(f"   Error: {str(e)}")
                    print(f"   Error type: {type(e).__name__}")
                    
                    # Print traceback for debugging but continue with other tissues
                    import traceback
                    print(f"   Traceback for {tissue}:")
                    traceback.print_exc()
                    print("   Continuing with next tissue group...")
            
            # Final summary
            print("\n" + "="*60)
            print("🎉 TISSUE-BASED PIPELINE ANALYSIS COMPLETE!")
            print("="*60)
            
            print(f"📊 Processing Summary:")
            print(f"   - Total tissue groups found: {len(tissue_groups)}")
            print(f"   - Successfully processed: {len(successful_tissues)}")
            print(f"   - Failed: {len(failed_tissues)}")
            
            if successful_tissues:
                print(f"\n✅ Successfully processed tissues:")
                for tissue in successful_tissues:
                    print(f"   • {tissue}")
            
            if failed_tissues:
                print(f"\n❌ Failed tissues:")
                for tissue, error in failed_tissues:
                    print(f"   • {tissue}: {error}")
            
            print(f"\n📁 Results have been saved to respective tissue directories")
            print(f"   - CSV files with comprehensive results")
            print(f"   - Excel files with metadata")
            print(f"   - Enhanced visualizations")
            print(f"   - Accumulated results files")
            
        except Exception as e:
            print(f"\n❌ TISSUE-BASED PIPELINE FAILED!")
            print(f"Error: {str(e)}")
            print(f"Error type: {type(e).__name__}")
            
            # Print traceback for debugging
            import traceback
            print("\nFull traceback:")
            traceback.print_exc()
    
    else:
        print(f"Unknown processing mode: {PROCESSING_MODE}")
        print("Available modes: 'simple', 'tissue'")


if __name__ == "__main__":
    main()