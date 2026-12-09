"""
features.py - shared image preprocessing + feature extraction for Part B.

Why a separate file?
    The SAME steps must be applied to every image: in the data notebook,
    in the models notebook, in the K-Means notebook and in the GUI (Part D).
    If each place had its own copy, a small change (e.g. image size) in one
    place would silently break the others. So we write it once here and
    `import` it everywhere.

Pipeline for one image:
    file -> RGB -> resize to IMG_SIZE x IMG_SIZE -> pixels scaled to [0, 1]
         -> HOG features (shape / edges)  +  HSV colour histogram (colour)
         -> one 1-D feature vector
"""

import numpy as np                         
from PIL import Image                      
from skimage.feature import hog            
from skimage.color import rgb2gray, rgb2hsv  

IMG_SIZE = 64          

HOG_ORIENTATIONS = 9   
HOG_PIXELS_PER_CELL = (8, 8)   
HOG_CELLS_PER_BLOCK = (2, 2)   

HIST_BINS = 16         


def load_image(source, size=IMG_SIZE):
    """
    Open an image and return it as a float array of shape (size, size, 3)
    with values between 0 and 1.

    `source` can be a file path OR a file-like object (e.g. an upload in the GUI).
    """
    img = Image.open(source)                
    img = img.convert("RGB")                
    img = img.resize((size, size), Image.BILINEAR)  
    arr = np.asarray(img, dtype=np.float32)  
    return arr / 255.0                       


def hog_features(img):
    """HOG of the greyscale image: describes edges and shapes (lines of buildings, trees...)."""
    gray = rgb2gray(img)                     
    return hog(
        gray,
        orientations=HOG_ORIENTATIONS,
        pixels_per_cell=HOG_PIXELS_PER_CELL,
        cells_per_block=HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",                 
        feature_vector=True,                 
    )


def color_histogram(img, bins=HIST_BINS):
    """
    Colour histogram in HSV space: describes WHICH colours appear (green forest,
    blue sea, grey street) regardless of where they are in the image.
    HSV is used instead of RGB because Hue (the colour itself) is separated
    from Value (brightness), so lighting changes affect it less.
    """
    hsv = rgb2hsv(img)                       
    feats = []
    for channel in range(3):                 
        counts, _ = np.histogram(hsv[:, :, channel], bins=bins, range=(0.0, 1.0))
        feats.append(counts / counts.sum())  
    return np.concatenate(feats)             


def extract_features(img):
    """Full feature vector for one preprocessed image = [HOG | colour histogram]."""
    return np.concatenate([hog_features(img), color_histogram(img)])


def features_from_file(source):
    """Convenience for the GUI: file -> preprocessed image -> feature vector (2-D, one row)."""
    return extract_features(load_image(source)).reshape(1, -1)  


def keep_first_columns(X, n):
    """
    Keep only the first n columns of X.
    Used for KNN: PCA orders its components from most to least important, so the
    first n PCA columns = the n most informative directions. Defined here (not as a
    lambda in the notebook) so the saved model pipeline can be loaded by the GUI.
    """
    return X[:, :n]
