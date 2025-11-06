import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.cluster import KMeans
from scipy import ndimage as ndi


def save_image(name, image):
    folder = os.path.join(os.path.dirname(__file__), '..', 'images')
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    cv2.imwrite(path, image)
    print(f"Saved {name}")



def kmeans_seg(img, k=3, mode="col+pos"):
    rows, cols, ch = img.shape
    img_flat = img.reshape((-1,3)).astype(np.float32)

    if mode == "intensity":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        features = gray.flatten().reshape(-1, 1)
    elif mode == "col+pos":
        x,y = np.meshgrid(np.arange(cols), np.arange(rows)) #scale coords to similar range as colors (0-255)
        x = (x / cols) * 255.0
        y = (y / rows) * 255.0
        features = np.concatenate([img_flat, x.reshape(-1,1), y.reshape(-1,1)], axis=1)
    else:
        raise ValueError("mode must be 'intensity' or 'col+pos'")
    
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(features)
    label_img = labels.reshape((rows, cols))
    clustered = np.uint8(255 * label_img / (k-1))
    return label_img, clustered
