import cv2
import numpy as np
from plotHistogram import plotHistogram

# Bild einlesen (Graustufen)
img = cv2.imread('schrott.png', cv2.IMREAD_GRAYSCALE)

# Histogramm Originalbild
plotHistogram(img, False)
plotHistogram(img, True)

#Min und Max Grauwert bestimmen
min_val_original = img.min()
max_val_original = img.max()
print(f"Original: min={min_val_original}, max={max_val_original}")

# Kontrast künstlich verringern: skaliere auf Bereich [100,150]
img_low_contrast = ((img - min_val_original) / (max_val_original - min_val_original) * 50 + 100).astype(np.uint8)
cv2.imwrite('schrott_low_contrast.png', img_low_contrast)
cv2.imshow('schrott_low_contrast', img_low_contrast)
cv2.waitKey(0)
cv2.destroyAllWindows()
plotHistogram(img_low_contrast)


min_val_low_contrast = img_low_contrast.min()
max_val_low_contrast = img_low_contrast.max()
print(f"Low Contrast Image: min={min_val_low_contrast}, max={max_val_low_contrast}")
img_high_contrast = ((img_low_contrast - min_val_low_contrast) / (max_val_low_contrast - min_val_low_contrast) * 255).astype(np.uint8)
cv2.imwrite('schrott_high_contrast.png', img_high_contrast)
cv2.imshow('schrott_high_contrast', img_high_contrast)
cv2.waitKey(0)
cv2.destroyAllWindows()
plotHistogram(img_high_contrast)

min_val_high_contrast = img_high_contrast.min()
max_val_high_contrast = img_high_contrast.max()
print(f"High Contrast Image: min={min_val_high_contrast}, max={max_val_high_contrast}")
