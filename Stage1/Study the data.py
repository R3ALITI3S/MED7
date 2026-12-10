import glob
import os

import pandas as pd

# Select the folder containing your CSV files
folder_path = r"..\Stage2-data"

# Find all CSV files in the folder
csv_files = glob.glob(os.path.join(folder_path, "*.csv"))

# Import and combine all CSV files into a dataframe
dataframes = []

# Check that CSV files were found - i struggled
if not csv_files:
    raise FileNotFoundError("No CSV files found in the selected folder :(")

print("Files imported:", len(csv_files))

for file in csv_files:
    print(f"\nData from: {os.path.basename(file)}")
    # Import current CSV
    df = pd.read_csv(file)

    # saccade, fixation and unknown, how many of each
    number_of_events = df['event'].value_counts()
    print(number_of_events)

    # blinks yes or no? and how many
    blink = df['blink'].value_counts()
    print(f"\n{blink}")

    # highest blink
    number_of_blinks = df["blink_number"].nunique()
    print("Total accepted blinks:", number_of_blinks)

