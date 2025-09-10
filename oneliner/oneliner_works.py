import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# from UCE import eval_single_anndata
# from plotting_with_knn import compute_tsne_embeddings
from preprocessing import preprocessing
# from batch-effect-analysis import UCE.compute_uce_embeddings
# from add_embedding.compute_embeddings_scvi_scanvi_uce import compute_embeddings_scvi_scanvi_uce as ce
from plotting_with_knn import knn_plot_test
from harmony.test_harmony_cells import run_harmony_correction_simple
from simple_code.compute_embeddings_scvi_scanvi_uce import compute_embeddings_scvi_scanvi_uce as ce
from simple_code.knn_plot_test_integrated_plot import compute_knn_tsne_simple_with_transformation_plots

from anndata import AnnData
if __name__ == "__main__":
    # O join the datasets
    # 0.5 UCE embeddings
    # 1.Loading and preprocessing the datasets
    combined_data = preprocessing.load_and_preprocess_multi_embedder(
        
    # file1="/shared/home/christy.jo.manthara/Datasets/MCA500/mca_output/individual_tissues/Lung1_dge_txt_Lung1_dge.h5ad", 
    # file2="/shared/home/christy.jo.manthara/Datasets/MCA500/mca_output/individual_tissues/Lung2_dge_txt_Lung2_dge.h5ad",
    
    # file1 = "/shared/home/christy.jo.manthara/Datasets/MCA500/mca_output/individual_tissues/Uterus1_dge_txt_Uterus1_dge.h5ad",
    # file2 = "/shared/home/christy.jo.manthara/Datasets/MCA500/mca_output/individual_tissues/Uterus2_dge_txt_Uterus2_dge.h5ad",
    
    # file1 = "/shared/home/christy.jo.manthara/Datasets/baron_2016h.h5ad",
    # file2 = "/shared/home/christy.jo.manthara/Datasets/xin_2016.h5ad",
    
    # file1 = "/shared/home/christy.jo.manthara/Datasets/MCA500/mca_output/individual_tissues/Prostate1_dge_txt_Prostate1_dge.h5ad",
    # file2 = "/shared/home/christy.jo.manthara/Datasets/MCA500/mca_output/individual_tissues/Prostate2_dge_txt_Prostate2_dge.h5ad",
        
    
    file1 = "/shared/home/christy.jo.manthara/Datasets/MCA500/mca_output/individual_tissues/Ovary1_dge_txt_Ovary1_dge.h5ad",
    file2 = "/shared/home/christy.jo.manthara/Datasets/MCA500/mca_output/individual_tissues/Ovary2_dge_txt_Ovary2_dge.h5ad",
        
        
        
    save=True,          # Saves all files
    split_output=False   # Getting the combined AnnData object
)
    # 2.Adding embeddings using scVI, scANVI, and UCE
    embedded_adata = ce(combined_data)
    
    # 2.1 Run Harmony correction 
    batch_key = 'batch'
    adata_harmony = run_harmony_correction_simple(
            embedded_adata, 
            batch_key=batch_key, 
            theta=2
        )
    
    # 3.Runn the knn plot test
    # knn_plot_test.compute_knn_tsne_all(adata_harmony, skip_preprocessing=True, n_jobs=1)
    compute_knn_tsne_simple_with_transformation_plots(adata_harmony, n_jobs=1)
    
    
    
    