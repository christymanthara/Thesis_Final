import numpy as np
from scipy.stats import mode
import scanpy as sc
import warnings
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix
import seaborn as sns
import pandas as pd
import sys
import scgpt as scg
import anndata
import os
from processing import load_and_label_scGPT
import matplotlib.pyplot as plt
from scGpt_embeddings import concat_and_embed
from simple_code.knn_plot_test_integrated_plot_met2 import compute_knn_tsne_simple_with_transformation_plots #for checking the tsne problem




def merge_multiple_results_tables(result_tables_list, pipeline_names=None):
    """
    Merge multiple results tables, handling potential conflicts.
    
    Args:
        result_tables_list (list): List of results tables to merge
        pipeline_names (list): Optional list of pipeline names for conflict resolution
    
    Returns:
        dict: Merged results table
    """
    if not result_tables_list:
        return {}
    
    if len(result_tables_list) == 1:
        return result_tables_list[0].copy() if hasattr(result_tables_list[0], 'copy') else result_tables_list[0]
    
    if pipeline_names is None:
        pipeline_names = [f"pipeline_{i}" for i in range(len(result_tables_list))]
    
    merged_table = {}
    
    # Track which methods come from which pipelines
    method_sources = {}
    
    for pipeline_idx, (table, pipeline_name) in enumerate(zip(result_tables_list, pipeline_names)):
        for method_name, metrics in table.items():
            if method_name in merged_table:
                # Handle conflict: method exists in multiple pipelines
                if isinstance(merged_table[method_name], dict) and isinstance(metrics, dict):
                    # Try to merge metrics if they're dictionaries
                    merged_table[method_name].update(metrics)
                else:
                    # Create pipeline-specific versions
                    new_method_name = f"{method_name}_{pipeline_name}"
                    merged_table[new_method_name] = metrics.copy() if hasattr(metrics, 'copy') else metrics
            else:
                # New method, add it
                merged_table[method_name] = metrics.copy() if hasattr(metrics, 'copy') else metrics
                method_sources[method_name] = pipeline_name
    
    return merged_table


def run_scgpt_pipeline(file1_path, file2_path, 
                       scgpt_config=None,
                       context_name="scgpt_pipeline",
                       enable_core_integration=False,
                       core_pipeline_config=None):
    """
    Enhanced scGPT pipeline that includes table creation and optional integration
    with core pipeline results.
    
    Parameters:
    -----------
    file1_path : str
        Path to first dataset (reference)
    file2_path : str
        Path to second dataset (query)
    scgpt_config : dict
        scGPT configuration parameters
    context_name : str
        Context name for logging
    enable_core_integration : bool
        Whether to also run core pipeline and integrate results
    core_pipeline_config : dict
        Configuration for core pipeline if integration is enabled
        
    Returns:
    --------
    dict: Dictionary containing:
        - 'integrated_results': Final integrated results
        - 'df_query': Query results DataFrame
        - 'df_reference': Reference results DataFrame
        - 'metadata': Pipeline metadata
        - 'pipeline_status': Status of pipeline execution
        - 'individual_results': Dict with scGPT and optionally core pipeline results
        - 'embedded_adata': The embedded concatenated dataset
    """
    print(f"🚀 Starting Enhanced scGPT Pipeline for {context_name}...")
    print(f"Reference dataset: {file1_path}")
    print(f"Query dataset: {file2_path}")
    
    # Default scGPT configuration
    if scgpt_config is None:
        scgpt_config = {
            'model_dir': "/shared/home/christy.jo.manthara/scGPT/model",
            'cell_type_key': "labels",
            'gene_col': "gene_name",
            'batch_size': 64
        }
    
    # Default core pipeline configuration
    if core_pipeline_config is None:
        core_pipeline_config = {
            'enable_uce': True,
            'enable_pavlin': False,
            'enable_integrated': True,
            'batch_key': "source",
            'uce_config': None
        }
    
    # Initialize variables
    pipeline_status = {
        'file_check': False,
        'data_loading': False,
        'scgpt_embedding': False,
        'scgpt_knn_analysis': False,
        'core_pipeline': False,
        'results_integration': False,
        'table_creation': False
    }
    
    individual_results = {'scgpt': {}, 'core': {}}
    integrated_results = {}
    metadata = {}
    embedded_adata = None
    df_query = None
    df_reference = None
    
    # =================================================================
    # STEP 1: FILE EXISTENCE CHECK
    # =================================================================
    print("\n" + "="*60)
    print("STEP 1: FILE EXISTENCE CHECK")
    print("="*60)
    
    try:
        if not os.path.exists(file1_path):
            raise FileNotFoundError(f"Reference file not found: {file1_path}")
        
        if not os.path.exists(file2_path):
            raise FileNotFoundError(f"Query file not found: {file2_path}")
        
        print("✅ Both files exist and are accessible")
        pipeline_status['file_check'] = True
        
    except Exception as e:
        print(f"❌ File check failed: {str(e)}")
        return _return_pipeline_results(pipeline_status, individual_results, 
                                      integrated_results, metadata, embedded_adata,
                                      df_query, df_reference)
    
    # =================================================================
    # STEP 2: LOAD DATA
    # =================================================================
    print("\n" + "="*60)
    print("STEP 2: LOADING DATASETS")
    print("="*60)
    
    try:
        print("🔄 Loading datasets...")
        adata1 = anndata.read_h5ad(file1_path)
        adata2 = anndata.read_h5ad(file2_path)
        
        # Prepare gene names
        adata1.var['gene_name'] = adata1.var.index
        adata2.var['gene_name'] = adata2.var.index
        
        print(f"✅ Data loading successful!")
        print(f"   - Dataset 1 shape: {adata1.shape}")
        print(f"   - Dataset 2 shape: {adata2.shape}")
        
        pipeline_status['data_loading'] = True
        
    except Exception as e:
        print(f"❌ Data loading failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return _return_pipeline_results(pipeline_status, individual_results, 
                                      integrated_results, metadata, embedded_adata,
                                      df_query, df_reference)
    
    # =================================================================
    # STEP 3: scGPT EMBEDDING
    # =================================================================
    print("\n" + "="*60)
    print("STEP 3: scGPT EMBEDDING")
    print("="*60)
    
    try:
        print("🔄 Running scGPT concat_and_embed...")
        
        # Extract filenames for scGPT function
        file1_name = os.path.splitext(os.path.basename(file1_path))[0]
        file2_name = os.path.splitext(os.path.basename(file2_path))[0]
        
        # Call the concat_and_embed function
        embedded_adata = concat_and_embed(
            adata1, adata2, 
            model_dir=scgpt_config['model_dir'],
            file1_name=file1_name,
            file2_name=file2_name,
            cell_type_key=scgpt_config['cell_type_key'],
            gene_col=scgpt_config['gene_col'],
            batch_size=scgpt_config['batch_size']
        )
        
        if embedded_adata is None:
            raise Exception("scGPT embedding returned None")
        
        print(f"✅ scGPT embedding successful!")
        print(f"   - Embedded data shape: {embedded_adata.shape}")
        print(f"   - Available obsm: {list(embedded_adata.obsm.keys())}")
        
        # Store metadata
        metadata = {
            'ref_source': file1_name,
            'query_source': file2_name,
            'embedding_method': 'scGPT',
            'model_dir': scgpt_config['model_dir']
        }
        
        pipeline_status['scgpt_embedding'] = True
        
    except Exception as e:
        print(f"❌ scGPT embedding failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return _return_pipeline_results(pipeline_status, individual_results, 
                                      integrated_results, metadata, embedded_adata,
                                      df_query, df_reference)
    
    # =================================================================
    # STEP 4: scGPT KNN AND t-SNE ANALYSIS
    # =================================================================
    print("\n" + "="*60)
    print("STEP 4: scGPT KNN AND t-SNE ANALYSIS")
    print("="*60)
    
    scgpt_results = {}
    try:
        print("🔄 Running KNN and t-SNE analysis on scGPT embeddings...")
        
        # Use the same analysis function as the main pipeline
        scgpt_results, scgpt_metadata = compute_knn_tsne_simple_with_transformation_plots(embedded_adata)
        
        if not scgpt_results:
            raise Exception("KNN analysis returned empty results")
        
        print(f"✅ scGPT KNN and t-SNE analysis successful!")
        print(f"   - Number of methods analyzed: {len(scgpt_results)}")
        print(f"   - Methods: {list(scgpt_results.keys())}")
        
        # Update metadata with analysis results
        metadata.update(scgpt_metadata)
        individual_results['scgpt'] = scgpt_results
        
        pipeline_status['scgpt_knn_analysis'] = True
        
    except Exception as e:
        print(f"❌ scGPT KNN and t-SNE analysis failed: {str(e)}")
        import traceback
        traceback.print_exc()
        scgpt_results = {}
        pipeline_status['scgpt_knn_analysis'] = False
    
    # =================================================================
    # STEP 5: CORE PIPELINE INTEGRATION (OPTIONAL)
    # =================================================================
    core_results = {}
    if enable_core_integration:
        print("\n" + "="*60)
        print("STEP 5: CORE PIPELINE INTEGRATION")
        print("="*60)
        
        try:
            print("🔄 Running core pipeline for integration...")
            
            # Run the core pipeline
            core_pipeline_output = run_core_pipeline_steps(
                file1_path, file2_path,
                context_name=f"{context_name}_core",
                **core_pipeline_config
            )
            
            if core_pipeline_output and core_pipeline_output.get('integrated_results'):
                core_results = core_pipeline_output['integrated_results']
                individual_results['core'] = core_results
                
                # Merge metadata from core pipeline
                if core_pipeline_output.get('metadata'):
                    metadata.update(core_pipeline_output['metadata'])
                
                print(f"✅ Core pipeline integration successful!")
                print(f"   - Core pipeline methods: {len(core_results)}")
                print(f"   - Core methods: {list(core_results.keys())}")
                
                pipeline_status['core_pipeline'] = True
            else:
                raise Exception("Core pipeline returned empty results")
                
        except Exception as e:
            print(f"❌ Core pipeline integration failed: {str(e)}")
            import traceback
            traceback.print_exc()
            core_results = {}
            pipeline_status['core_pipeline'] = False
    else:
        print("\nℹ️  Core pipeline integration disabled")
        pipeline_status['core_pipeline'] = True  # Mark as successful (skipped)
    
    # =================================================================
    # STEP 6: RESULTS INTEGRATION
    # =================================================================
    print("\n" + "="*60)
    print("STEP 6: RESULTS INTEGRATION")
    print("="*60)
    
    try:
        print("🔄 Integrating results from all pipelines...")
        
        # Collect available results
        available_results = []
        pipeline_names = []
        
        if scgpt_results:
            available_results.append(scgpt_results)
            pipeline_names.append("scgpt")
            print(f"   - scGPT pipeline: {len(scgpt_results)} methods")
        
        if core_results:
            available_results.append(core_results)
            pipeline_names.append("core")
            print(f"   - Core pipeline: {len(core_results)} methods")
        
        # Integration logic
        if len(available_results) == 0:
            raise Exception("No results available from any pipeline")
        elif len(available_results) == 1:
            integrated_results = available_results[0]
            print(f"✅ Using single pipeline results: {len(integrated_results)} methods")
        else:
            # Multiple pipelines - use enhanced merge
            integrated_results = merge_multiple_results_tables(available_results, pipeline_names)
            print(f"✅ Results merged from {len(available_results)} pipelines")
        
        print(f"   - Final integrated methods: {list(integrated_results.keys())}")
        pipeline_status['results_integration'] = True
        
    except Exception as e:
        print(f"❌ Results integration failed: {str(e)}")
        import traceback
        traceback.print_exc()
        
        # Fallback to scGPT results
        integrated_results = scgpt_results
        pipeline_status['results_integration'] = False
    
    # =================================================================
    # STEP 7: TABLE CREATION
    # =================================================================
    print("\n" + "="*60)
    print("STEP 7: CREATING RESULTS TABLES")
    print("="*60)
    
    try:
        if not integrated_results:
            raise Exception("No integrated results available for table creation")
        
        print("🔄 Creating comprehensive results tables...")
        
        # Extract source information
        source1 = metadata.get('ref_source', 'ref')
        source2 = metadata.get('query_source', 'query')
        base_filename = f"{context_name}_{source1}_{source2}"
        
        print(f"   - Source 1: {source1}")
        print(f"   - Source 2: {source2}")
        print(f"   - Base filename: {base_filename}")
        
        # Create tables using the same function as core pipeline
        df_query, df_reference, df_tsne = create_results_table(
            integrated_results,
            source1, 
            source2, 
            base_filename, 
            metadata=metadata
        )
        
        print(f"✅ Results tables created successfully!")
        if df_query is not None:
            print(f"   - Query results shape: {df_query.shape}")
        if df_reference is not None:
            print(f"   - Reference results shape: {df_reference.shape}")
        if df_tsne is not None:
            print(f"   - t-SNE results shape: {df_tsne.shape}")
        
        pipeline_status['table_creation'] = True
        
    except Exception as e:
        print(f"❌ Results table creation failed: {str(e)}")
        import traceback
        traceback.print_exc()
        pipeline_status['table_creation'] = False
    
    # =================================================================
    # PIPELINE SUMMARY
    # =================================================================
    print("\n" + "="*60)
    print(f"🎉 ENHANCED scGPT PIPELINE EXECUTION COMPLETED!")
    print("="*60)
    
    print("📊 Pipeline Status Summary:")
    for step, status in pipeline_status.items():
        status_icon = "✅" if status else "❌"
        print(f"   {status_icon} {step.replace('_', ' ').title()}: {'Success' if status else 'Failed'}")
    
    successful_steps = sum(pipeline_status.values())
    total_steps = len(pipeline_status)
    print(f"\n📈 Overall Success Rate: {successful_steps}/{total_steps} ({successful_steps/total_steps*100:.1f}%)")
    
    return _return_pipeline_results(pipeline_status, individual_results, 
                                  integrated_results, metadata, embedded_adata,
                                  df_query, df_reference)


def _return_pipeline_results(pipeline_status, individual_results, integrated_results, 
                           metadata, embedded_adata, df_query, df_reference):
    """Helper function to return consistent pipeline results structure"""
    return {
        'integrated_results': integrated_results,
        'df_query': df_query,
        'df_reference': df_reference,
        'metadata': metadata,
        'pipeline_status': pipeline_status,
        'individual_results': individual_results,
        'embedded_adata': embedded_adata
    }


def run_scgpt_only_pipeline(file1_path, file2_path, 
                           scgpt_config=None,
                           context_name="scgpt_only"):
    """
    Simplified scGPT-only pipeline that creates tables without core integration.
    
    This is a convenience function for when you only want scGPT results.
    """
    return run_scgpt_pipeline(
        file1_path, file2_path,
        scgpt_config=scgpt_config,
        context_name=context_name,
        enable_core_integration=False
    )


def run_scgpt_with_core_pipeline(file1_path, file2_path,
                                scgpt_config=None,
                                core_pipeline_config=None,
                                context_name="scgpt_with_core"):
    """
    Full integration pipeline that runs both scGPT and core pipelines.
    
    This creates a comprehensive comparison table with results from both approaches.
    """
    return run_scgpt_pipeline(
        file1_path, file2_path,
        scgpt_config=scgpt_config,
        core_pipeline_config=core_pipeline_config,
        context_name=context_name,
        enable_core_integration=True
    )