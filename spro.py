import cv2 as cv
import numpy as np

# Load image
img = cv.imread('image.png')
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# Convert to binary (object is black, background white → use THRESH_BINARY)
_, binary = cv.threshold(gray, 127, 255, cv.THRESH_BINARY_INV)

# --- FIND ALL CONTOURS INCLUDING CHILDREN ---
contours, hierarchy = cv.findContours(binary, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)

# Draw ALL contours on one image
all_contours_img = img.copy()
cv.drawContours(all_contours_img, contours, -1, (0, 255, 0), 2)
    

cv.imshow("Binary", binary)
cv.imshow("All Contours", all_contours_img)

cv.waitKey(0)
cv.destroyAllWindows()
 