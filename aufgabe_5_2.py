import cv2
import numpy as np
from plotHistogram import plotHistogram

# Bild laden (Graustufen)
img = cv2.imread('schrott.png', cv2.IMREAD_GRAYSCALE)
height, width = img.shape
total_pixels = height * width

# Histogramm & akkumuliert
hist = cv2.calcHist([img], [0], None, [256], [0, 256]).flatten()
cdf = hist.cumsum()
cdf_normalized = cdf / total_pixels

# Mapping-Funktion berechnen
lut = np.floor(255 *cdf_normalized).astype(np.uint8)

# Transformation anwenden
equalized_img = lut[img]
plotHistogram(equalized_img)
plotHistogram(equalized_img,True)

