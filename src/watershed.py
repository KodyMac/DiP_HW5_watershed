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

    