import sys
import os
import subprocess
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# from plotting_with_knn import compute_tsne_embeddings
from simple_code import preprocessing
# from batch-effect-analysis import UCE.compute_uce_embeddings
from simple_code.compute_embeddings_scvi_scanvi_uce import compute_embeddings_scvi_scanvi_uce as ce
from harmony.test_harmony_cells import run_harmony_correction_simple
from simple_code import knn_plot_test_simple

from anndata import AnnData


def run_uce_processing(adata_path, output_dir="../output/", model_loc="/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch", nlayers=33, uce_dir="UCE"):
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
    # Use sys.executable to get the current Python interpreter path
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
        input_filename = Path(adata_path).stem  # Gets filename without extension
        
        # FIXED: Use the same output_dir that was passed to the UCE script
        # Convert relative path to absolute path if needed
        if os.path.isabs(output_dir):
            uce_output_path = os.path.join(output_dir, f"{input_filename}_uce_adata.h5ad")
        else:
            # Convert relative path to absolute path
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

def process_datasets_with_uce(dataset1, dataset2, uce_dir="UCE", output_dir="../output/", model_loc="/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch", nlayers=33):
    """
    Process both datasets with UCE before combining them
    
    Args:
        dataset1 (str): Path to first dataset (.h5ad file)
        dataset2 (str): Path to second dataset (.h5ad file)
        uce_dir (str): Directory containing the UCE eval_single_anndata.py script
        output_dir (str): Directory where UCE output will be saved
        model_loc (str): Path to the UCE model file
        nlayers (int): Number of layers parameter for UCE
        
    Returns:
        tuple: Paths to the UCE-processed files
    """
    datasets = [dataset1, dataset2]
    uce_files = []
    
    # Process each dataset with UCE
    for dataset_path in datasets:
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

if __name__ == "__main__":
    print("Starting pipeline with UCE processing...")
    
    # Define your dataset paths
    dataset1_path="/shared/home/christy.jo.manthara/Datasets/baron_2016h.h5ad"
    dataset2_path="/shared/home/christy.jo.manthara/Datasets/xin_2016.h5ad"
    
    # Step 0: Process datasets with UCE (Optional - set enable_uce to False to skip)
    enable_uce = True  # Set to False if you want to skip UCE processing
    
    if enable_uce:
        print("\n" + "="*60)
        print("STEP 0: UCE EMBEDDINGS PROCESSING")
        print("="*60)
        
        # You need to update these paths according to your system
        uce_processed_files = process_datasets_with_uce(
            dataset1=dataset1_path,
            dataset2=dataset2_path,
            uce_dir="/shared/home/christy.jo.manthara/batch-effect-analysis/UCE",  # Update this path
            output_dir="../output/",  # Update this path if needed
            model_loc="/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch",  # Update this path
            nlayers=33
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
        save=False,          # Saves all files
        split_output=False   # Getting the combined AnnData object
    )
    
    print(f"📦 Available keys in uns after step1 (Unstructured Data):")
    print(list(combined_data.uns.keys()))
    
    # Step 2: Adding embeddings using scVI, scANVI, and UCE
    print("\n" + "="*60)
    print("STEP 2: ADDING ADDITIONAL EMBEDDINGS (scVI, scANVI)")
    print("="*60)
    
    embedded_adata = ce(combined_data)
    
    print(f"📦 Available keys in uns after step2 (Unstructured Data):")
    print(list(embedded_adata.uns.keys()))
    
    # Step 2.5: Add harmony embedding
    print("\n" + "="*60)
    print("STEP 2.5: HARMONY CORRECTION")
    print("="*60)
    
    adata_harmony = run_harmony_correction_simple(embedded_adata, batch_key="source")
    
    print(f"📦 Available keys in uns after step2.5 (Unstructured Data):")
    print(list(adata_harmony.uns.keys()))
    
    # Step 3: Run the knn plot test
    print("\n" + "="*60)
    print("STEP 3: KNN PLOT TEST")
    print("="*60)
    
    # knn_plot_test.compute_knn_tsne_all(adata_harmony, skip_preprocessing=True, n_jobs=1)
    knn_plot_test_simple.compute_knn_tsne_simple(adata_harmony)
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)