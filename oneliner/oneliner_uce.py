import sys
import os
import subprocess
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# from plotting_with_knn import compute_tsne_embeddings
from preprocessing import preprocessing
# from batch-effect-analysis import UCE.compute_uce_embeddings
from add_embedding.compute_embeddings_scvi_scanvi_uce import compute_embeddings_scvi_scanvi_uce as ce
from plotting_with_knn import knn_plot_test
from harmony.test_harmony_cells import run_harmony_correction_simple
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
    uce_command = [
        "python", uce_script_path,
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

def process_datasets_with_uce(dataset1, dataset2, uce_dir="UCE"):
    """
    Process both datasets with UCE before combining them
    
    Args:
        uce_dir (str): Directory containing the UCE eval_single_anndata.py script
    
    dataset1 (str): Path to first dataset (.h5ad file)
    
    dataset2 (str): Path to second dataset (.h5ad file)
        
    Returns:
        tuple: Paths to the UCE-processed files
    """
    # Define input datasets
    # datasets = [
    #     "/shared/home/christy.jo.manthara/Datasets/baron_2016h.h5ad",
    #     "/shared/home/christy.jo.manthara/Datasets/xin_2016.h5ad"
    # ]
    datasets = [dataset1, dataset2]
    
    
    uce_files = []
    
    # Process each dataset with UCE
    for dataset_path in datasets:
        print(f"\n{'='*50}")
        print(f"Processing {dataset_path} with UCE")
        print(f"{'='*50}")
        
        uce_output = run_uce_processing(
            adata_path=dataset_path,
            output_dir="../output/",
            model_loc="/shared/home/christy.jo.manthara/batch-effect-analysis/UCE/model_files/33l_8ep_1024t_1280.torch",
            nlayers=33,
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
    
    # Step 0: Process datasets with UCE
    print("\n" + "="*60)
    print("STEP 0: UCE EMBEDDINGS PROCESSING")
    print("="*60)
    
    # You can change "UCE" to the correct path to your UCE directory
    # For example: "batch-effect-analysis/UCE" or "./UCE" or "../UCE"
    uce_processed_files = process_datasets_with_uce(dataset1="/shared/home/christy.jo.manthara/Datasets/baron_2016h.h5ad",dataset2="/shared/home/christy.jo.manthara/Datasets/xin_2016.h5ad",uce_dir="/shared/home/christy.jo.manthara/batch-effect-analysis/UCE")
    
    if len(uce_processed_files) != 2:
        print("Error: Could not process both datasets with UCE")
        sys.exit(1)
    
    print(f"\nUCE processed files:")
    for i, file_path in enumerate(uce_processed_files, 1):
        print(f"  File {i}: {file_path}")
    
    # Step 1: Loading and preprocessing the UCE-processed datasets
    print("\n" + "="*60)
    print("STEP 1: LOADING AND PREPROCESSING UCE-PROCESSED DATASETS")
    print("="*60)
    
    combined_data = preprocessing.load_and_preprocess_multi_embedder(
        file1=uce_processed_files[0],
        file2=uce_processed_files[1],
        save=True,          # Saves all files
        split_output=False  # Getting the combined AnnData object
    )
    
    # Step 2: Adding embeddings using scVI, scANVI, and UCE
    print("\n" + "="*60)
    print("STEP 2: ADDING ADDITIONAL EMBEDDINGS (scVI, scANVI)")
    print("="*60)
    
    embedded_adata = ce(combined_data)
    
    # Step 2.1: Run Harmony correction
    print("\n" + "="*60)
    print("STEP 2.1: HARMONY CORRECTION")
    print("="*60)
    
    batch_key = 'batch'
    adata_harmony = run_harmony_correction_simple(
        embedded_adata,
        batch_key=batch_key,
        theta=2
    )
    
    # Step 3: Run the knn plot test
    print("\n" + "="*60)
    print("STEP 3: KNN PLOT TEST")
    print("="*60)
    
    knn_plot_test.compute_knn_tsne_all(adata_harmony, skip_preprocessing=True, n_jobs=1)
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)