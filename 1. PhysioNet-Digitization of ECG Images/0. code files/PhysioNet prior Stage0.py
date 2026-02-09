import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

import os

import cv2
from tqdm import tqdm
import matplotlib.pyplot as plt


BASE_DIR = '/kaggle/input/physionet-ecg-image-digitization'
TRAIN_DIR = os.path.join(BASE_DIR,'train')
WORKING_DIR = '/kaggle/working'
IMG_SIZE = (1152, 1440)
NUM_H_LINES = 44   # horizontal centers
NUM_V_LINES = 57   # vertical centers

# Load IDs
train_df = pd.read_csv(f'{BASE_DIR}/train.csv')
train_ids = train_df['id'].unique()[:100]

def generate_pseudo_gt(img_path, save_path, viz=False):
    """
    HoughLinesP for lines → centers → grid_xy (44x57x2).
    viz=True: plot lines/points (debug)
    """
    # 1. Load & Preprocess Image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Cannot load {img_path}")
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, IMG_SIZE[::-1])    # (W, H) order for cv2.resize
    H, W = gray.shape

    # 2. Detect Horizontal Lines (small y diff)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)  # ✅ more edges  Canny tune: 50/150 → 30/100 for more lines
    h_lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi/180, threshold=100, # rho/theta: line params
        minLineLength=W * 0.8, maxLineGap=10          # Long horizontal lines
    )
    h_centers = []
    if h_lines is not None:
        for line in h_lines:
            x1, y1, x2, y2 = line[0]
            if abs(y2 - y1) < 10:       # horizontal approx(tolerance for tilt)
                center_y = int((y1 + y2) / 2)
                h_centers.append(center_y)
    h_centers = sorted(list(set(h_centers)))  # unique, sorted by y
    h_centers = h_centers[: NUM_H_LINES]      # top 44
    if len(h_centers) < NUM_H_LINES:
        # Pad with linear interp if short (rare)
        h_centers += [h_centers[-1] + (h_centers[-1] - h_centers[-2]) * (NUM_H_LINES - len(h_centers))]
    # print(f"Detected {len(h_centers)} h_centers: {h_centers[:5]}...")

    # 3. Detect Vertical lines (small x diff)
    v_lines = cv2.HoughLinesP(
        edges, rho=1, theta=np.pi/180, threshold=100,
        minLineLength=H * 0.8, maxLineGap=10           # long vertical
    )
    v_centers = []
    if v_lines is not None:
        for line in v_lines:
            x1, y1, x2, y2 = line[0]
            if abs(x2 - x1) < 10:       #vertical approx
                center_x = int((x1 + x2) / 2)
                v_centers.append(center_x)
    v_centers = sorted(list(set(v_centers)))
    v_centers = v_centers[:NUM_V_LINES]    # top 57
    # if len(v_centers) < NUM_V_LINES:
    #     v_centers += [v_centers[-1] + (v_centers[-1] - v_centers[-2]) * (NUM_V_LINES - len(v_centers))]
    if len(v_centers) < NUM_V_LINES:
        if len(v_centers) > 1:
            step = v_centers[-1] - v_centers[-2]
            v_centers += [v_centers[-1] + step * i for i in range(1, NUM_V_LINES - len(v_centers) + 1)]
        else:  # ✅ len <=1
            v_centers = np.linspace(50, W-50, NUM_V_LINES).astype(int).tolist()
    # print(f"Detected {len(v_centers)} v_centers: {v_centers[:5]}...")

    # 4. Create Grid Points: Pair h_y with v_x (approx intersect)
    grid_xy = np.zeros((NUM_H_LINES, NUM_V_LINES, 2), dtype=np.float32)
    for j, hy in enumerate(h_centers):
        for i, vx in enumerate(v_centers):
            grid_xy[j, i] = [vx, hy]
    np.save(save_path, grid_xy)

    # 5. Optional Viz: Plot lines & points
    if viz:
        overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        # Draw Lines
        if h_lines is not None:
            for line in h_lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)  # green h
        if v_lines is not None:
            for line in v_lines:
                x1, y1, x2, y2 = line[0]
                cv2.line(overlay, (x1, y1), (x2, y2), (255, 0, 0), 2)  # blue v
        # Draw points
        for j in range(min(10, NUM_H_LINES)):    # first 10 rows
            for i in range(min(10, NUM_V_LINES)):
                x, y = int(grid_xy[j, i, 0]), int(grid_xy[j, i, 1])
                cv2.circle(overlay, (x, y), 3, (0, 0, 255), -1)       # red points
        
        
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        plt.title('Hough Lines & Grid Points')
        plt.axis('off')
        plt.show()

    return grid_xy


# Run for train IDs
print("Generating Pseudo GT...")
for id_ in tqdm(train_ids, desc='Process IDs'):
    img_path = f'{TRAIN_DIR}/{id_}/{id_}-0001.png'  # use first PNG per ID
    save_path = f'{WORKING_DIR}/{id_}.grid_xy.npy'
    if not os.path.exists(save_path):
        generate_pseudo_gt(img_path, save_path, viz=False)  # viz=True for first 1
        
# Quick check: Load one & print shape
sample_gt = np.load(f'{WORKING_DIR}/{train_ids[0]}.grid_xy.npy')
print(f"Sample grid_xy shape: {sample_gt.shape} (44,57,2)")
print(f"First point: {sample_gt[0,0]}")  # [x,y]