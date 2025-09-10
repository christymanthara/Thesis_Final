import pandas as pd
import numpy as np

def merge_performance_metadata(performance_csv, metadata_csv, output_csv=None):
    """
    Merge performance metrics CSV with metadata CSV to create a comprehensive table.
    
    Parameters:
    performance_csv (str): Path to the performance metrics CSV file
    metadata_csv (str): Path to the metadata CSV file
    output_csv (str, optional): Path to save the merged CSV file
    
    Returns:
    pandas.DataFrame: Merged dataframe with performance metrics and metadata
    """
    
    # Read the CSV files
    performance_df = pd.read_csv(performance_csv)
    metadata_df = pd.read_csv(metadata_csv)
    
    # Merge on 'Source Comparison' column
    merged_df = pd.merge(performance_df, metadata_df, on='Source Comparison', how='inner')
    
    # Reorder columns for better readability
    # Start with identification columns
    id_columns = ['Source Comparison', 'Reference Source', 'Query Source', 
                  'Reference Tissue', 'Query Tissue', 'Reference Organism', 
                  'Query Organism', 'Reference Cell Count', 'Query Cell Count']
    
    # Performance metric columns
    performance_columns = ['Pavlin t-SNE', 'pca', 'pca_harmony', 'scANVI', 
                          'scVI', 'uce', 'umap']
    
    # Additional metadata columns
    other_columns = ['Metadata Display']
    
    # Combine all columns in the desired order
    column_order = id_columns + performance_columns + other_columns
    
    # Reorder the dataframe
    merged_df = merged_df[column_order]
    
    # Add some computed columns for analysis
    merged_df['Best_Method'] = merged_df[performance_columns].idxmax(axis=1)
    merged_df['Best_Score'] = merged_df[performance_columns].max(axis=1)
    merged_df['Worst_Method'] = merged_df[performance_columns].idxmin(axis=1)
    merged_df['Worst_Score'] = merged_df[performance_columns].min(axis=1)
    merged_df['Score_Range'] = merged_df['Best_Score'] - merged_df['Worst_Score']
    
    # Add tissue type grouping
    merged_df['Tissue_Type'] = merged_df['Reference Tissue'].str.lower()
    
    # Add organism-tissue combination
    merged_df['Organism_Tissue'] = merged_df['Reference Organism'] + '_' + merged_df['Reference Tissue']
    
    # Add cell count ratio (Reference/Query)
    merged_df['Cell_Count_Ratio'] = merged_df['Reference Cell Count'] / merged_df['Query Cell Count']
    
    # Add total cell count
    merged_df['Total_Cell_Count'] = merged_df['Reference Cell Count'] + merged_df['Query Cell Count']
    
    # Round numerical columns to 4 decimal places
    for col in performance_columns + ['Best_Score', 'Worst_Score', 'Score_Range', 'Cell_Count_Ratio']:
        merged_df[col] = merged_df[col].round(4)
    
    # Save to CSV if output path is provided
    if output_csv:
        merged_df.to_csv(output_csv, index=False)
        print(f"Merged CSV saved to: {output_csv}")
    
    return merged_df

def analyze_performance_summary(merged_df):
    """
    Generate a summary analysis of the performance data.
    
    Parameters:
    merged_df (pandas.DataFrame): The merged dataframe
    
    Returns:
    dict: Summary statistics and analysis
    """
    
    performance_columns = ['Pavlin t-SNE', 'pca', 'pca_harmony', 'scANVI', 
                          'scVI', 'uce', 'umap']
    
    summary = {}
    
    # Overall method performance
    method_means = merged_df[performance_columns].mean().sort_values(ascending=False)
    summary['method_ranking'] = method_means.to_dict()
    
    # Best method frequency
    best_method_counts = merged_df['Best_Method'].value_counts()
    summary['best_method_frequency'] = best_method_counts.to_dict()
    
    # Performance by tissue type
    tissue_performance = merged_df.groupby('Tissue_Type')[performance_columns].mean()
    summary['tissue_performance'] = tissue_performance.to_dict()
    
    # Performance by organism
    organism_performance = merged_df.groupby('Reference Organism')[performance_columns].mean()
    summary['organism_performance'] = organism_performance.to_dict()
    
    # Correlation with cell count
    cell_count_correlations = {}
    for col in performance_columns:
        corr_ref = merged_df[col].corr(merged_df['Reference Cell Count'])
        corr_query = merged_df[col].corr(merged_df['Query Cell Count'])
        corr_total = merged_df[col].corr(merged_df['Total_Cell_Count'])
        corr_ratio = merged_df[col].corr(merged_df['Cell_Count_Ratio'])
        
        cell_count_correlations[col] = {
            'reference_count': round(corr_ref, 4),
            'query_count': round(corr_query, 4),
            'total_count': round(corr_total, 4),
            'count_ratio': round(corr_ratio, 4)
        }
    
    summary['cell_count_correlations'] = cell_count_correlations
    
    return summary

# Example usage:
if __name__ == "__main__":
    # Example of how to use the function
    # Replace with your actual file paths
    performance_file = "/shared/home/christy.jo.manthara/final/knn_query_transfer_results_comprehensive.csv"
    metadata_file = "/shared/home/christy.jo.manthara/final/knn_metadata_summary.csv"
    output_file = "merged_results.csv"
    
    # Merge the files
    merged_data = merge_performance_metadata(performance_file, metadata_file, output_file)
    
    # Display basic info
    print("Merged DataFrame Shape:", merged_data.shape)
    print("\nFirst few rows:")
    print(merged_data.head())
    
    # Generate summary analysis
    summary = analyze_performance_summary(merged_data)
    
    print("\n=== PERFORMANCE ANALYSIS SUMMARY ===")
    print("\nMethod Ranking (by average score):")
    for method, score in summary['method_ranking'].items():
        print(f"  {method}: {score:.4f}")
    
    print("\nBest Method Frequency:")
    for method, count in summary['best_method_frequency'].items():
        print(f"  {method}: {count} times")