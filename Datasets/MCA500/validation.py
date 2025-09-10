import pandas as pd
import logging
logger = logging.getLogger(__name__)

def validate_matching(adata, tissue_name):
    """
    Comprehensive validation of cell matching quality
    Returns True if validation passes, False otherwise
    """
    issues = []
    warnings = []
    
    # 1. Check for missing annotations
    missing_labels = adata.obs['labels'].isna().sum()
    missing_labels_pct = missing_labels / adata.shape[0] * 100
    
    if missing_labels > 0:
        issues.append(f"Missing labels: {missing_labels} cells ({missing_labels_pct:.1f}%)")
    
    # 2. Check for missing batch information
    missing_batch = adata.obs['batch_id'].isna().sum()
    missing_batch_pct = missing_batch / adata.shape[0] * 100
    
    if missing_batch > 0:
        issues.append(f"Missing batch_id: {missing_batch} cells ({missing_batch_pct:.1f}%)")
    
    # 3. Check for missing tissue information
    missing_tissue = adata.obs['Tissue'].isna().sum()
    if missing_tissue > 0:
        issues.append(f"Missing tissue: {missing_tissue} cells")
    
    # 4. Check batch diversity (should have some batch variation)
    unique_batches = adata.obs['batch_id'].nunique()
    if unique_batches < 1:
        issues.append("No batch information available")
    elif unique_batches == 1:
        warnings.append("Only one batch detected - check if this is expected")
    
    # 5. Check cell type diversity
    unique_cell_types = adata.obs['labels'].nunique()
    if unique_cell_types < 1:
        issues.append("No cell type labels available")
    elif unique_cell_types == 1:
        warnings.append("Only one cell type detected - check if this is expected")
    
    # 6. Check for reasonable cell counts per cell type
    if unique_cell_types > 1:
        cell_type_counts = adata.obs['labels'].value_counts()
        min_cells_per_type = cell_type_counts.min()
        if min_cells_per_type < 5:
            warnings.append(f"Some cell types have very few cells (min: {min_cells_per_type})")
    
    # 7. Check for unexpected values in categorical columns
    expected_tissue = tissue_name.replace('_', ' ').replace('-', ' ')
    actual_tissues = adata.obs['Tissue'].unique()
    
    tissue_mismatch = False
    for actual in actual_tissues:
        if pd.notna(actual) and expected_tissue.lower() not in str(actual).lower():
            tissue_mismatch = True
            break
    
    if tissue_mismatch:
        warnings.append(f"Tissue name mismatch: expected '{expected_tissue}', got {list(actual_tissues)}")
    
    # 8. Check expression data quality
    total_counts_per_cell = adata.X.sum(axis=1)
    if hasattr(total_counts_per_cell, 'A1'):  # Handle sparse matrices
        total_counts_per_cell = total_counts_per_cell.A1
    
    zero_expression_cells = (total_counts_per_cell == 0).sum()
    if zero_expression_cells > 0:
        issues.append(f"Cells with zero expression: {zero_expression_cells}")
    
    very_low_expression = (total_counts_per_cell < 100).sum()
    if very_low_expression > adata.shape[0] * 0.1:  # More than 10% of cells
        warnings.append(f"Many cells with very low expression (<100 counts): {very_low_expression}")
    
    # Log results
    logger.info(f"🔍 Validation results for {tissue_name}:")
    logger.info(f"   Cells: {adata.shape[0]}, Genes: {adata.shape[1]}")
    logger.info(f"   Cell types: {unique_cell_types}, Batches: {unique_batches}")
    
    if issues:
        logger.error(f"   ❌ CRITICAL ISSUES:")
        for issue in issues:
            logger.error(f"      • {issue}")
    
    if warnings:
        logger.warning(f"   ⚠️  WARNINGS:")
        for warning in warnings:
            logger.warning(f"      • {warning}")
    
    if not issues and not warnings:
        logger.info(f"   ✅ All validation checks passed!")
    
    # Decision logic
    critical_failure = (
        missing_labels_pct > 50 or  # More than 50% missing labels
        missing_batch_pct > 50 or   # More than 50% missing batch info
        unique_cell_types == 0 or   # No cell types
        zero_expression_cells > adata.shape[0] * 0.1  # More than 10% zero expression
    )
    
    if critical_failure:
        logger.error(f"   🚫 VALIDATION FAILED - tissue will be excluded")
        return False
    else:
        logger.info(f"   ✅ VALIDATION PASSED - tissue will be included")
        return True