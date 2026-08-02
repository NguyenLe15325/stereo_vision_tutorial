import numpy as np

# Load the .npz archive safely using a context manager
with np.load('calibration_data/stereo_params.npz') as data:
    # Print all array names inside the file
    print("Available arrays:", data.files)
    
    # Loop through each array and print its name and content
    for name in data.files:
        print(f"\nArray: {name}")
        print(data[name])
