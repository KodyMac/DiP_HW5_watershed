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


"""convert kmeans label image to binary foreground mask
    choose_darkest: pick cluster with lowest mean intensity
    combine_clusters: list of cluster indices to include"""
"""def get_foreground_mask_from_kmeans(label_img, choose_darkest=True, combine_clusters=None):
    rows, cols = label_img.shape
    mask = np.zeros_like(label_img, dtype=np.uint8)

    if combine_clusters is not None:
        for c in combine_clusters:
            mask[label_img == c] = 255
        return mask
    return mask"""

"""remove connected components smaller than min_area from binary mask"""
def remove_small_objects(mask, min_area=64):
    nb_components, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out_mask = np.zeros_like(mask)
    for i in range(1, nb_components): #skip background
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            out_mask[labels == i] = 255
    return out_mask

