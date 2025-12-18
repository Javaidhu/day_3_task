
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def clean_data(file_path):
    """
    Loads, cleans, and processes the air quality data.
    """
    # Load the dataset, the first column is the date
    df = pd.read_csv(file_path, parse_dates=[0])

    # Rename the columns for clarity
    df.columns = ['Date', 'TimestampID', 'Time', 'NoX', 'SoX', 'CO', 'O3', 'pm2.5', 'pm10', 'temp', 'humidity']

    # The 'Time' column is in float hours, so we convert it to a timedelta
    df['DateTime'] = df['Date'] + pd.to_timedelta(df['Time'], unit='h')

    # Drop the original 'Date', 'Time' and 'TimestampID' columns
    df = df.drop(['Date', 'Time', 'TimestampID'], axis=1)

    # Set 'DateTime' as the index
    df = df.set_index('DateTime')

    # Replace 0 values with NaN for numerical columns to avoid misinterpretation
    for col in ['NoX', 'SoX', 'CO', 'O3', 'pm2.5', 'pm10', 'temp', 'humidity']:
        df[col] = df[col].replace(0, pd.NA)

    # Drop rows where all pollutant values are missing
    df = df.dropna(subset=['NoX', 'SoX', 'CO', 'O3', 'pm2.5', 'pm10'], how='all')

    # Drop duplicate rows
    df = df.drop_duplicates()

    return df

def perform_eda(df, graphs_dir='graphs'):
    """
    Performs exploratory data analysis and generates visualizations.
    """
    if not os.path.exists(graphs_dir):
        os.makedirs(graphs_dir)

    # --- Generate Visualizations ---

    # 1. Time series plot for each pollutant
    pollutant_columns = ['NoX', 'SoX', 'CO', 'O3', 'pm2.5', 'pm10']
    for column in pollutant_columns:
        # Check if the column exists and has numeric data
        if column in df.columns and pd.api.types.is_numeric_dtype(df[column]):
            plt.figure(figsize=(12, 6))
            df[column].plot(title=f'Time Series of {column}')
            plt.xlabel('DateTime')
            plt.ylabel('Concentration')
            plt.grid(True)
            plt.savefig(os.path.join(graphs_dir, f'{column}_timeseries.png'))
            plt.close()

    # 2. Correlation Heatmap for numerical columns
    plt.figure(figsize=(10, 8))
    numerical_df = df[pollutant_columns + ['temp', 'humidity']].apply(pd.to_numeric, errors='coerce')
    sns.heatmap(numerical_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Heatmap of Pollutants and Weather')
    plt.savefig(os.path.join(graphs_dir, 'correlation_heatmap.png'))
    plt.close()

    # 3. Boxplots for pollutant distribution
    plt.figure(figsize=(12, 8))
    df[pollutant_columns].boxplot()
    plt.title('Distribution of Pollutants')
    plt.ylabel('Concentration')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(graphs_dir, 'pollutants_boxplot.png'))
    plt.close()

    print(f"EDA complete. All graphs saved to the '{graphs_dir}' directory.")

def generate_dashboard(df, graphs_dir='graphs', dashboard_file='dashboard.html'):
    """
    Generates a dynamic HTML dashboard to display the data and visualizations.
    """
    # Get the list of generated graph files
    graph_files = [f for f in os.listdir(graphs_dir) if f.endswith('.png')]

    # Start building the HTML string
    html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Air Quality Analysis Dashboard</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 0; padding: 20px; background-color: #f4f4f9; }}
            .container {{ max-width: 1200px; margin: auto; background: #fff; padding: 20px; box-shadow: 0 0 10px rgba(0,0,0,0.1); }}
            h1, h2 {{ text-align: center; color: #333; }}
            .table-container {{ overflow-x: auto; margin-bottom: 40px; }}
            table {{ width: 100%; border-collapse: collapse; }}
            th, td {{ padding: 12px; border: 1px solid #ddd; text-align: left; }}
            thead {{ background-color: #007bff; color: white; }}
            .graphs-container {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 20px; }}
            .graph {{ width: 100%; box-shadow: 0 0 5px rgba(0,0,0,0.1); }}
            img {{ max-width: 100%; height: auto; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Air Quality Analysis Dashboard</h1>

            <h2>Cleaned Data Snapshot</h2>
            <div class="table-container">
                {df.head(100).to_html(classes='data-table', border=0)}
            </div>

            <h2>Exploratory Data Analysis</h2>
            <div class="graphs-container">
    """

    # Add image tags for each graph found
    for graph in sorted(graph_files):
        alt_text = graph.replace('_', ' ').replace('.png', '').title()
        html += f"""
                <div class="graph">
                    <h3>{alt_text}</h3>
                    <img src="graphs/{graph}" alt="{alt_text}">
                </div>
        """

    # Close the HTML tags
    html += """
            </div>
        </div>
    </body>
    </html>
    """

    # Write the HTML file
    with open(dashboard_file, 'w') as f:
        f.write(html)
    print(f"Dashboard has been generated as '{dashboard_file}'.")

if __name__ == '__main__':
    # Get the absolute path of the directory where the script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Define file paths relative to the script's directory
    raw_data_file = os.path.join(script_dir, '2023-03-09-data.csv')
    cleaned_data_file = os.path.join(script_dir, 'cleaned_data.csv')
    graphs_directory = os.path.join(script_dir, 'graphs')
    dashboard_file = os.path.join(script_dir, 'dashboard.html')

    # --- Main Execution ---
    print("Starting data processing...")

    # 1. Clean the data
    cleaned_df = clean_data(raw_data_file)
    cleaned_df.to_csv(cleaned_data_file)
    print(f"Data cleaning complete. Cleaned data saved to '{cleaned_data_file}'")

    # 2. Perform EDA
    perform_eda(cleaned_df, graphs_directory)

    # 3. Generate the dashboard
    generate_dashboard(cleaned_df, graphs_directory, dashboard_file)

    print("\nProcessing finished successfully!")
