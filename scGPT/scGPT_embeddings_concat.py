import scanpy as sc
import matplotlib.pyplot as plt
import os

def concat_preembedded_datasets(
    test_embed_adata,
    ref_embed_adata,
    file1_name="file1",
    file2_name="file2",
    cell_type_key="cell_type",
    output_dir=".",
    pdf_filename=None,
):
    """
    Concatenates two pre-embedded AnnData objects (with X_scGPT), masks query labels,
    runs UMAP, and saves the resulting plot as a PDF.

    Parameters:
    - test_embed_adata: AnnData (query)
    - ref_embed_adata: AnnData (reference)
    - file1_name: str, name identifier for query
    - file2_name: str, name identifier for reference
    - cell_type_key: str, column name in `.obs` for cell type labels
    - output_dir: str, where to save the PDF
    - pdf_filename: str, custom filename (optional)
    """
    # 1. Concatenate
    adata_concat = test_embed_adata.concatenate(
        ref_embed_adata,
        batch_key="dataset",
        batch_categories=["Query", "Reference"],
        index_unique=None
    )

    # 2. Mark reference vs. query
    adata_concat.obs["is_ref"] = ["Query"] * len(test_embed_adata) + ["Reference"] * len(ref_embed_adata)
    adata_concat.obs["is_ref"] = adata_concat.obs["is_ref"].astype("category")

    # 3. Mask the query dataset cell types
    if cell_type_key not in adata_concat.obs.columns:
        raise ValueError(f"'{cell_type_key}' not found in .obs. Columns: {adata_concat.obs.columns.tolist()}")

    adata_concat.obs[cell_type_key] = adata_concat.obs[cell_type_key].astype("category")
    adata_concat.obs[cell_type_key] = adata_concat.obs[cell_type_key].cat.add_categories(["To be predicted"])
    adata_concat.obs[cell_type_key][: len(test_embed_adata)] = "To be predicted"

    # 4. Compute UMAP using scGPT embedding
    sc.pp.neighbors(adata_concat, use_rep="X_scGPT")
    sc.tl.umap(adata_concat)

    # 5. Plot and save UMAP
    if not pdf_filename:
        pdf_filename = f"concat_umap_preembedded{file1_name}_{file2_name}.pdf"
    pdf_path = os.path.join(output_dir, pdf_filename)

    sc.pl.umap(
        adata_concat,
        color=["is_ref", cell_type_key],
        wspace=0.4,
        frameon=False,
        ncols=1,
        show=False
    )

    plt.savefig(pdf_path, bbox_inches="tight")
    print(f"[✓] UMAP plot saved to {pdf_path}")

    return adata_concat


if __name__ == "__main__":
    import anndata
    import os

    file1 = "embedded_baron_2016h.h5ad"
    file2 = "embedded_xin_2016.h5ad"

    test_adata = anndata.read_h5ad(file1)
    ref_adata = anndata.read_h5ad(file2)

    file1_name = os.path.splitext(os.path.basename(file1))[0]
    file2_name = os.path.splitext(os.path.basename(file2))[0]

    concat_preembedded_datasets(
        test_adata,
        ref_adata,
        file1_name=file1_name,
        file2_name=file2_name,
        cell_type_key="labels",  # or "cell_type"
        output_dir="./figures"
    )