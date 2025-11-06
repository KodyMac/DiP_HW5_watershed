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



def kmeans_seg(img, k=3):
    rows, cols, ch = img.shape
    img_flat = img.reshape((-1, 3)) #flatten to [n X 3] array

    #use color features
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels= kmeans.fit_predict(img_flat)

    label_img = labels.reshape(rows, cols)
    clustered = np.uint8(255 * label_img / (k-1)) #scale to 0-255 for visualization
    return label_img, clustered


#convert kmeans label image to binary foreground mask
def get_foreground_mask(label_img):
    mask = np.uint8((label_img == np.argmin(np.bincount(label_img.flatten()))) * 255) #foreground = 255, background = 0
    kernel = np.ones((3,3), np.uint8) #fill small holes
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


#given original color image and binary foreground mask (uint8 0/255), compute markers, run watershed, and return
# markers after watershed and sure foreground/background masks. Alos save overlay images?
def watershed_seg(img, mask):
    #noise removal
    kernel = np.ones((3,3), np.uint8)
    sure_bg = cv2.dilate(mask, kernel, iterations=3)

    #distance transform for sure foreground
    dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg= np.uint8(sure_fg)

    #unknown region
    unknown = cv2.subtract(sure_bg, sure_fg)
    #connected components for markers
    num_markers, markers = cv2.connectedComponents(sure_fg)
    markers = markers+1 #ensure background is 1
    markers[unknown == 255] = 0

    #apply watershed
    img_watershed = img.copy()
    cv2.watershed(img_watershed, markers)

    #boundaries have marker -1
    boundaries = img.copy()
    boundaries[markers == -1] = [0,0,255] #mark boundaries in red

    #return labeled regions and overlay
    labeled = markers.copy()
    labeled[labeled == -1] = 0 #remove boundary from count
    count = np.max(labeled) -1 #subtract 1 for background

    return boundaries, labeled, count

def measure_areas(labeled):
    