import pandas as pd
from collections import defaultdict

def process_tissue_data(csv_file_path):
    """
    Process the tissue analysis CSV to create a summary table with tissue pairs and their cell types.
    
    Args:
        csv_file_path (str): Path to the CSV file
    
    Returns:
        pandas.DataFrame: Processed summary table
    """
    # Read the CSV file
    df = pd.read_csv(csv_file_path)
    
    # Group by comparison_id to get tissue pairs
    results = []
    
    for comparison_id, group in df.groupby('comparison_id'):
        # Get tissue information (should be same for all rows in group)
        tissue_info = group.iloc[0]
        
        # Extract reference and query dataset info
        ref_dataset = tissue_info['reference_dataset']
        query_dataset = tissue_info['query_dataset']
        ref_total_cells = tissue_info['reference_total_cells']
        query_total_cells = tissue_info['query_total_cells']
        
        # Collect cell types and their counts for reference and query
        ref_cell_types = []
        query_cell_types = []
        
        for _, row in group.iterrows():
            cell_type = row['cell_type']
            ref_count = row['reference_count']
            query_count = row['query_count']
            
            # Add to reference cell types if count > 0
            if ref_count > 0:
                ref_cell_types.append(f"{cell_type}({ref_count})")
            
            # Add to query cell types if count > 0
            if query_count > 0:
                query_cell_types.append(f"{cell_type}({query_count})")
        
        # Format the cell types strings
        ref_cell_types_str = ", ".join(ref_cell_types)
        query_cell_types_str = ", ".join(query_cell_types)
        
        # Create the row for the summary table
        row_data = {
            'Reference Tissue': f"{ref_dataset}({ref_total_cells})",
            'Reference Cell Types': f"({len(ref_cell_types)}): {ref_cell_types_str}",
            'Query Tissue': f"{query_dataset}({query_total_cells})",
            'Query Cell Types': f"({len(query_cell_types)}): {query_cell_types_str}"
        }
        
        results.append(row_data)
    
    # Create DataFrame from results
    summary_df = pd.DataFrame(results)
    
    return summary_df

def main():
    # Process the data
    csv_file_path = '/shared/home/christy.jo.manthara/output/master_cell_type_counts.csv'  # Update this path as needed
    
    try:
        summary_table = process_tissue_data(csv_file_path)
        
        # Display the results
        print("Tissue Cell Type Summary Table:")
        print("=" * 120)
        
        # Print with better formatting
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        pd.set_option('display.max_colwidth', None)
        
        print(summary_table.to_string(index=False))
        
        # Save to CSV if needed
        summary_table.to_csv('tissue_summary.csv', index=False)
        print(f"\nSummary table saved to 'tissue_summary.csv'")
        
        # Print some statistics
        print(f"\nStatistics:")
        print(f"Total tissue pairs processed: {len(summary_table)}")
        
    except FileNotFoundError:
        print(f"Error: Could not find the file '{csv_file_path}'")
        print("Please make sure the file exists and the path is correct.")
    except Exception as e:
        print(f"An error occurred: {str(e)}")

if __name__ == "__main__":
    main()