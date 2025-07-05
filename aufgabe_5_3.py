import cv2
import numpy as np

# Bild laden (Graustufen)
img = cv2.imread('kante.png', cv2.IMREAD_GRAYSCALE)

# Beispiel-Faltungsmatrix (Gauß Weichzeichner)
kernel = (1/16) * np.array([
    [1,2,1],
    [2,4,2],
    [1,2,1]
])

#Faltung durchführen
blurred = cv2.filter2D(img, -1, kernel)
cv2.imwrite('kante_blurred.png', blurred)

# Beispielkantenfilter
F1 = np.array([[-1,-2,-1],
               [0,0,0],
               [1,2,1]])

# Differenzierende Faltung mit delta=128
edge_y = cv2.filter2D(img, -1, F1,delta=128)
cv2.imwrite('kante_edge_y.png', edge_y)