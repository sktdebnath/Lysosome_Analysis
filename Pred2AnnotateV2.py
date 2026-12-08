###### Huge memory is needed. Use Colab only.

from ultralytics import YOLO
import cv2
import numpy as np
import torch
from scipy.interpolate import splprep, splev
import os

# Load a pretrained YOLOv8 model
model = YOLO("/content/V8_best.pt")

# Load the image and ensure proper memory handling
image_path = "/content/S8_00005.png"  # Path to your uploaded image
image = cv2.imread(image_path)
if image is None:
    raise ValueError(f"Image at {image_path} not found or could not be loaded.")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Get the dimensions of the image for normalization
img_height, img_width = image_rgb.shape[:2]

# Check for CUDA availability and set device accordingly
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Define device

# Run the model on the image with a low confidence threshold
results = model(image_path, conf=0.10, device=device, iou=0.4,
                retina_masks=True, imgsz=image_rgb.shape[0])

# Process results and generate normalized coordinates for Roboflow
output_filename = os.path.splitext(os.path.basename(image_path))[0] + ".txt"
with open(output_filename, "w") as file:
    for result in results:
        masks = result.masks  # Masks object for segmentation masks outputs

        # Get the coordinates of the masks
        xy = masks.xy  # List of arrays with (x, y) coordinates of mask vertices

        for i, polygon in enumerate(xy):
            polygon = polygon.astype(np.float32)  # Ensure coordinates are float for normalization

            # Apply spline smoothing to the polygon coordinates
            tck, u = splprep(polygon.T, s=100.0)  # s is the smoothing factor
            new_points = splev(np.linspace(0, 1, 20), tck)
            new_points = np.stack(new_points, axis=-1)  # Shape (n_points, 2)

            # Normalize the coordinates
            normalized_coords = []
            for point in new_points:
                norm_x = point[0] / img_width
                norm_y = point[1] / img_height
                normalized_coords.append(f"{norm_x} {norm_y}")
            
            # Write the normalized coordinates to the text file
            file.write("0 " + " ".join(normalized_coords) + "\n")

# Explicitly release memory
del image
del image_rgb
del results
torch.cuda.empty_cache()  # Clears cache on the GPU, if being used

print(f"Annotations saved to {output_filename}")
