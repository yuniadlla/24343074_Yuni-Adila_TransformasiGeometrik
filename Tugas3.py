import cv2
import numpy as np
import time
import math

# ==============================
# 1. LOAD IMAGE (.jpeg)
# ==============================

g1 = cv2.imread("g1.jpeg")
g2 = cv2.imread("g2.jpeg")

if g1 is None or g2 is None:
    print("Pastikan file g1.jpeg dan g2.jpeg ada di folder!")
    exit()

g1_gray = cv2.cvtColor(g1, cv2.COLOR_BGR2GRAY)
g2_gray = cv2.cvtColor(g2, cv2.COLOR_BGR2GRAY)

h, w = g1_gray.shape

# ==============================
# 2. FUNGSI METRIK
# ==============================

def mse(img1, img2):
    return np.mean((img1.astype("float") - img2.astype("float")) ** 2)

def psnr(img1, img2):
    mse_val = mse(img1, img2)
    if mse_val == 0:
        return 100
    return 20 * math.log10(255.0 / math.sqrt(mse_val))

# ==============================
# 3. TRANSFORMASI DASAR (HOMOGEN)
# ==============================

# --- TRANSLASI ---
tx, ty = 50, 30
T = np.array([[1, 0, tx],
              [0, 1, ty],
              [0, 0, 1]], dtype=np.float32)

start = time.time()
translated = cv2.warpPerspective(g1_gray, T, (w, h))
time_trans = time.time() - start

# --- ROTASI ---
angle = 20
center = (w//2, h//2)
R2 = cv2.getRotationMatrix2D(center, angle, 1.0)
R = np.vstack([R2, [0, 0, 1]]).astype(np.float32)

start = time.time()
rotated = cv2.warpPerspective(g1_gray, R, (w, h))
time_rot = time.time() - start

# --- SCALING ---
scale = 1.2
S = np.array([[scale, 0, 0],
              [0, scale, 0],
              [0, 0, 1]], dtype=np.float32)

start = time.time()
scaled = cv2.warpPerspective(g1_gray, S, (w, h))
time_scale = time.time() - start

# ==============================
# 4. TRANSFORMASI AFFINE (3 TITIK)
# ==============================

pts1 = np.float32([[50,50], [200,50], [50,200]])
pts2 = np.float32([[10,100], [200,50], [100,250]])

M_affine = cv2.getAffineTransform(pts1, pts2)

start = time.time()
affine = cv2.warpAffine(g2_gray, M_affine, (w, h))
time_affine = time.time() - start

# ==============================
# 5. TRANSFORMASI PERSPEKTIF (4 TITIK)
# ==============================

pts1_p = np.float32([[0,0], [w,0], [0,h], [w,h]])
pts2_p = np.float32([[50,50], [w-100,30], [80,h-50], [w-50,h-30]])

M_persp = cv2.getPerspectiveTransform(pts1_p, pts2_p)

start = time.time()
perspective = cv2.warpPerspective(g2_gray, M_persp, (w, h))
time_persp = time.time() - start

# ==============================
# 6. INTERPOLASI (Scaling Example)
# ==============================

start = time.time()
nearest = cv2.resize(g1_gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)
time_nearest = time.time() - start

start = time.time()
bilinear = cv2.resize(g1_gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
time_bilinear = time.time() - start

start = time.time()
bicubic = cv2.resize(g1_gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
time_bicubic = time.time() - start

# Resize kembali ke ukuran awal agar bisa dibandingkan
nearest_r = cv2.resize(nearest, (w, h))
bilinear_r = cv2.resize(bilinear, (w, h))
bicubic_r = cv2.resize(bicubic, (w, h))

# ==============================
# 7. EVALUASI METRIK
# ==============================

print("\n=== EVALUASI INTERPOLASI ===")

print("Nearest  -> MSE:", mse(g1_gray, nearest_r),
      "PSNR:", psnr(g1_gray, nearest_r),
      "Time:", time_nearest)

print("Bilinear -> MSE:", mse(g1_gray, bilinear_r),
      "PSNR:", psnr(g1_gray, bilinear_r),
      "Time:", time_bilinear)

print("Bicubic  -> MSE:", mse(g1_gray, bicubic_r),
      "PSNR:", psnr(g1_gray, bicubic_r),
      "Time:", time_bicubic)

print("\n=== WAKTU TRANSFORMASI ===")
print("Translasi :", time_trans)
print("Rotasi    :", time_rot)
print("Scaling   :", time_scale)
print("Affine    :", time_affine)
print("Perspektif:", time_persp)

# ==============================
# 8. VISUALISASI
# ==============================

cv2.imshow("Original g1", g1_gray)
cv2.imshow("Translated", translated)
cv2.imshow("Rotated", rotated)
cv2.imshow("Scaled", scaled)
cv2.imshow("Affine g2", affine)
cv2.imshow("Perspective g2", perspective)

cv2.waitKey(0)
cv2.destroyAllWindows()