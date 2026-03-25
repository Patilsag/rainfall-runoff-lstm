import pandas as pd
import os

def load_camels_data(basin_id="01013500"):
    base_path = os.path.join("data", "raw", "basin_dataset_public_v1p2")
    
    flow_path = os.path.join(base_path, "usgs_streamflow", "01", f"{basin_id}_streamflow_qc.txt")
    force_path = os.path.join(base_path, "basin_mean_forcing", "daymet", "01", f"{basin_id}_lump_cida_forcing_leap.txt")

    print("Reading Flow data...")
    flow_df = pd.read_csv(flow_path, sep=r'\s+', header=None, 
                          names=['basin', 'year', 'month', 'day', 'q_cfs', 'flag'])
    flow_df['date'] = pd.to_datetime(flow_df[['year', 'month', 'day']])
    flow_df = flow_df.set_index('date')[['q_cfs']]

    print("Reading Forcing data...")
    # CAMELS forcing files have metadata in the first 3 lines, headers on line 4
    # We read line 4 separately to get column names, then the data
    with open(force_path, 'r') as f:
        for _ in range(3): next(f) # skip metadata
        columns = f.readline().split() # read the actual header line

    force_df = pd.read_csv(force_path, sep=r'\s+', skiprows=4, header=None, names=columns)
    
    # Standardizing column names (some files use 'Mnth', others 'Month')
    force_df = force_df.rename(columns={'Mnth': 'Month'})
    
    force_df['date'] = pd.to_datetime(force_df[['Year', 'Month', 'Day']])
    force_df = force_df.set_index('date')
    force_df = force_df.drop(columns=['Year', 'Month', 'Day', 'Hr'])

    combined = force_df.join(flow_df, how='inner')
    print(f"✅ Success! Merged {len(combined)} rows.")
    return combined

if __name__ == "__main__":
    df = load_camels_data()
    
    if df is not None:
        # Create 'data' folder if it doesn't exist
        os.makedirs("data", exist_ok=True)
        save_path = os.path.join("data", "processed_basin_01013500.csv")
        
        df.to_csv(save_path)
        print(f"🌟 File saved to: {os.path.abspath(save_path)}")
    else:
        print("Model data was empty. Check the paths printed above.")