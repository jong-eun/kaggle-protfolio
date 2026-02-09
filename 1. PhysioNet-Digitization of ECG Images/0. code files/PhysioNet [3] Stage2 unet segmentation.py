# HENGCK23 : https://www.kaggle.com/code/hengck23/3-4-stage2-unet-segmentation-for-wave-series/notebook
# Editted in Kaggle notebook 
# input dataset : hengck23-gridpoint-demo
#                 kaggle-physionet-hengck-demo-00
#                          ├─ checkpoint.pth
#                          ├─ config.py
#                          ├─ dataset.py
#                          ├─ kaggle_metric.py
#                          └─ model.py

############################################################################################
#    config.py
############################################################################################
class dotdict(dict):
	__setattr__ = dict.__setitem__
	__delattr__ = dict.__delitem__

	def __getattr__(self, name):
		try:
			return self[name]
		except KeyError:
			raise AttributeError(name)

#grid
NUM_VERTICAL   = 30
NUM_HORIZONTAL = 6
NUM_LEAD = 12

############################################################################################
#    dataset.py
############################################################################################

import pandas as pd
import cv2
import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader, RandomSampler,SequentialSampler

def ROUND(x):
	if isinstance(x, list):
		return [int(round(xx)) for xx in x]
	else:
		return int(round(x))

def show_image(
	image,
	name='image',
	mode=cv2.WINDOW_AUTOSIZE  #WINDOW_NORMAL
):
	cv2.namedWindow(name, mode)
	if image.ndim == 3:
		cv2.imshow(name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
	if image.ndim == 2:
		cv2.imshow(name, image)

KAGGLE_DIR = '/media/hp/8TB-HDD/work/2025/kaggle/physionet-digitization/data/physionet-ecg-image-digitization/'

# dummy train augmentation ....
import albumentations as A
train_transform = A.Compose([
	A.OneOf([
		# Random affine: scale, rotate, translate, shear
		A.Affine(
			scale=(0.9, 1.1),
			rotate=(-10, 10),
			translate_percent=(0.0, 0.05),  # up to 5% shift
			#shear={"x": (-5, 5), "y": (-3, 3)},
			interpolation=cv2.INTER_LINEAR,
			mask_interpolation=cv2.INTER_NEAREST,
			border_mode=cv2.BORDER_CONSTANT,
			fill=(255, 255, 255),  # image fill color if exposed
			fill_mask=0,  # mask fill value for void/background
			fit_output=False,  # stay in original canvas
			p=1
		),

		# Random perspective (local projective warp)
		A.Perspective(
			scale=(0.03, 0.08),
			keep_size=True,
			interpolation=cv2.INTER_LINEAR,
			mask_interpolation=cv2.INTER_NEAREST,
			border_mode=cv2.BORDER_CONSTANT,
			fill=(255, 255, 255),
			fill_mask=0,
			fit_output=False,  # keep same size before resize
			p=1
		),
	],p=1),
	# To torch tensors (image->float32 CHW; masks->long HxW)
	# ToTensorV2(),
],
	additional_targets={
		"horizontal": "mask",
		"vertical": "mask",
	},  # tell A that mask2 behaves like 'mask'
)

GS = 2200 / 56
print('grid_size (GS):', GS)


def make_demo_crop(image):
	# small image for demo
	DX0, DY0 = ROUND([0,       717 - 3 * GS])
	DX1, DY1 = ROUND([30 * GS, 717 + 2 * GS])

	crop = image[DY0:DY1, DX0:DX1]
	# print(crop.shape) # (197, 1179, 3) --> 224 x 1184
	# show_image(crop,'crop')
	# cv2.waitKey(0)

	crop = cv2.copyMakeBorder(
		crop,
		top=13, bottom=14, left=2, right=3,
		borderType=cv2.BORDER_CONSTANT,
		value=(255, 255, 255)  # BGR
	)
	# print(crop.shape) # (197, 1179, 3) --> 224 x 1184
	# show_image(crop,'crop')
	# cv2.waitKey(0)

	return crop


def make_demo_mask(image, truth_df):
	H, W, _ = image.shape
	lead = np.zeros((H, W), np.uint8)
	horizontal = np.zeros((H, W), np.uint8)
	vertical   = np.zeros((H, W), np.uint8)

	#lead
	for l,label in {
		'I'  : 1,
		'aVR': 2,
	}.items():
		#if label==1: continue
		if label == 1:
			x0, y0 = [118+1, 3*GS+13-9]
			x1, y1 = [609+2, 3*GS+13-9]  # x,y
		if label == 2:
			x0, y0 = [609+3, 3*GS+13-9]
			x1, y1 = [1100+3, 3*GS+13-9]  # x,y


		t = truth_df[l].values
		mask = ~np.isnan(t)
		t = t[mask]

		point=[]
		for x in range(0, len(t)):
			px = int(round(x0 + (x / (len(t) - 1)) * (x1 - x0)))
			py = int(round(y0 - t[x] * 2 * GS))
			point.append((px, py))
			#image[py, px] = [0,255,0]

		for i in range(0, len(point)-1):
			px0,py0 = point[i]
			px1,py1 = point[i+1]
			#cv2.line(image, (px0, py0), (px1, py1), (0, 255, 0), 1)
			cv2.line(lead, (px0, py0), (px1, py1), label, 2)


		# show_image(image,'image')
		# cv2.waitKey(0)
	for i in range(6):
		x0, y0 = 2,                  13 + ROUND(i * GS),
		x1, y1 = 2 + ROUND(29 * GS), 13 + ROUND(i * GS)
		cv2.line(horizontal, (x0, y0), (x1, y1), i + 1, 2, cv2.LINE_4)

	for i in range(30):
		x0, y0 = 2 + ROUND(i * GS), 13
		x1, y1 = 2 + ROUND(i * GS), 13 + ROUND(5 * GS)
		cv2.line(vertical, (x0, y0), (x1, y1), i + 1, 2, cv2.LINE_4)


	# show_image(horizontal/horizontal.max(),'horizontal')
	# show_image(vertical/vertical.max(),'vertical')
	# show_image((vertical>0).astype(np.float32),'vertical')
	# show_image(lead/lead.max(),'lead')
	# cv2.waitKey(0)

	return lead, horizontal, vertical


# dummy data
class ECGDataset(Dataset):
	def __init__(self):
		self.length = 1000000

		image_id = 31294838
		image_file = f'{KAGGLE_DIR}/train/{image_id}/{image_id}-0001.png'
		image = cv2.imread(image_file, cv2.IMREAD_COLOR_RGB)
		csv_file = f'{KAGGLE_DIR}/train/{image_id}/{image_id}.csv'
		truth_df = pd.read_csv(csv_file)

		crop = make_demo_crop(image)
		lead, horizontal, vertical = make_demo_mask(crop, truth_df)
		print('crop:', crop.shape)
		print('lead:', lead.shape)
		print('horizontal:', horizontal.shape)
		print('vertical:', vertical.shape)
		self.crop = crop
		self.lead = lead
		self.horizontal = horizontal
		self.vertical = vertical

	def __len__(self):
		return self.length

	def __getitem__(self, index):
		out = train_transform(
			image=self.crop.copy(),
			mask=self.lead.copy(),
			horizontal=self.horizontal.copy(),
			vertical=self.vertical.copy(),
		)
		r = {}
		r['image'     ] = torch.from_numpy(np.ascontiguousarray(out['image'].transpose(2,0,1)))  # float32, normalized, CHW
		r['lead'] = torch.from_numpy(out['mask'])
		r['horizontal'] = torch.from_numpy(out['horizontal'])
		r['vertical'  ] = torch.from_numpy(out['vertical'])
		return r


tensor_key = ['image', 'lead', 'horizontal', 'vertical']
def null_collate(batch):
	d = {}
	key = batch[0].keys()
	for k in key:
		d[k] = [b[k] for b in batch]

	d['image'     ] = torch.stack(d['image']).byte()
	d['lead'] = torch.stack(d['lead']).byte()
	d['horizontal'] = torch.stack(d['horizontal']).byte()
	d['vertical'  ] = torch.stack(d['vertical']).byte()
	return d


def color_horizontal(horizontal):
	H, W = horizontal.shape
	c = horizontal[..., np.newaxis]*[[[1,1,1]]]
	c = c / c.max()
	c[...,2] = 255*c[...,2]
	c[...,0] = 255*(1-c[...,0])*(c[...,2]>0)
	c = c.astype(np.uint8)
	return c


def color_vertical(vertical):
	H, W = vertical.shape
	c = vertical[..., np.newaxis]*[[[1,1,1]]]
	c = c / c.max()
	c[...,2] = 255*c[...,2]
	c[...,0] = 255*(1-c[...,0])*(c[...,2]>0)
	c = c.astype(np.uint8)
	return c


def color_lead(lead):
	H, W = lead.shape
	c = np.zeros((H, W, 3), dtype=np.uint8)
	c[lead==1]=[0,255,0]
	c[lead==2]=[255,255,0]
	return c

def show_record(r, wait=0):
	m = r['image'].permute(1,2,0).data.cpu().numpy()
	h = r['horizontal'].data.cpu().numpy()
	v = r['vertical'].data.cpu().numpy()
	l = r['lead'].data.cpu().numpy()
	h = color_horizontal(h)
	v = color_vertical(v)
	l = color_lead(l)


	# overlay = 255 - (255 - g) * (1 - h / 255)
	# overlay = 255 - (255 - overlay) * (1 - v / 255)
	# overlay = overlay.astype(np.uint8)

	g = cv2.cvtColor(m, cv2.COLOR_RGB2GRAY)
	g = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
	overlay = g.copy()
	overlay[h.sum(-1) != 0] = h[h.sum(-1) != 0]
	overlay[v.sum(-1) != 0] = v[v.sum(-1) != 0]
	overlay[l.sum(-1) != 0] = l[l.sum(-1) != 0]

	all = np.vstack([m, l,h, v])


	cv2.namedWindow('all', cv2.WINDOW_AUTOSIZE)
	cv2.imshow('all', cv2.cvtColor(all, cv2.COLOR_RGB2BGR))


	cv2.namedWindow('overlay', cv2.WINDOW_AUTOSIZE)
	cv2.imshow('overlay', cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

	# cv2.namedWindow('image', cv2.WINDOW_NORMAL)
	# cv2.imshow('image', cv2.cvtColor(m, cv2.COLOR_RGB2BGR))
	# cv2.namedWindow('horizontal', cv2.WINDOW_NORMAL)
	# cv2.imshow('horizontal', cv2.cvtColor(h, cv2.COLOR_RGB2BGR))
	# cv2.namedWindow('vertical', cv2.WINDOW_NORMAL)
	# cv2.imshow('vertical', cv2.cvtColor(v, cv2.COLOR_RGB2BGR))
	cv2.waitKey(wait)


def run_check_data():
	dataset = ECGDataset()
	for i in range(100):
		r = dataset[i]
		show_record(r)


# main #################################################################
if __name__ == '__main__':
	run_check_data()

if 0:
	# load a dummy image
	image_file = f'{KAGGLE_DIR}/train/{image_id}/{image_id}-0001.png'
	image = cv2.imread(image_file, cv2.IMREAD_COLOR_RGB)

	# cv2.circle(image,(DX0, DY0), 20, (255,0,0), -1)
	# cv2.circle(image,(DX1, DY1), 20, (255,0,0), -1)
	crop = make_demo_crop(image)
	print('crop:', crop.shape)
	vertical, horizontal = make_demo_mask()

	print(crop.shape)  # (197, 707, 3)

	cv2.namedWindow('image', cv2.WINDOW_NORMAL)
	cv2.imshow('image', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

	cv2.namedWindow('crop', cv2.WINDOW_AUTOSIZE)
	cv2.imshow('crop', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
	cv2.namedWindow('vertical', cv2.WINDOW_AUTOSIZE)
	# cv2.imshow('vertical', vertical/vertical.max())
	cv2.imshow('vertical', (vertical > 0).astype(np.float32))
	cv2.namedWindow('horizontal', cv2.WINDOW_AUTOSIZE)
	cv2.imshow('horizontal', horizontal / horizontal.max())

	# ---

	cv2.waitKey(0)

############################################################################################
#    kaggle_metric.py
############################################################################################
# https://www.kaggle.com/competitions/physionet-ecg-image-digitization/discussion/612773
# https://www.kaggle.com/code/metric/physionet-ecg-signal-extraction-metric

from typing import Tuple

import numpy as np
import pandas as pd

import scipy.optimize
import scipy.signal

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
MAX_TIME_SHIFT = 0.2
PERFECT_SCORE = 384


class ParticipantVisibleError(Exception):
	pass


def compute_power(label: np.ndarray, prediction: np.ndarray) -> Tuple[float, float]:
	if label.ndim != 1 or prediction.ndim != 1:
		raise ParticipantVisibleError('Inputs must be 1-dimensional arrays.')
	finite_mask = np.isfinite(prediction)
	if not np.any(finite_mask):
		raise ParticipantVisibleError("The 'prediction' array contains no finite values (all NaN or inf).")

	prediction[~np.isfinite(prediction)] = 0
	noise = label - prediction
	p_signal = np.sum(label ** 2)
	p_noise = np.sum(noise ** 2)
	return p_signal, p_noise


def compute_snr(signal: float, noise: float) -> float:
	if noise == 0:
		# Perfect reconstruction
		snr = PERFECT_SCORE
	elif signal == 0:
		snr = 0
	else:
		snr = min((signal / noise), PERFECT_SCORE)
	return snr


def align_signals(label: np.ndarray, pred: np.ndarray, max_shift: float = float('inf')) -> np.ndarray:
	if np.any(~np.isfinite(label)):
		raise ParticipantVisibleError('values in label should all be finite')
	if np.sum(np.isfinite(pred)) == 0:
		raise ParticipantVisibleError('prediction can not all be infinite')

	# Initialize the reference and digitized signals.
	label_arr = np.asarray(label, dtype=np.float64)
	pred_arr = np.asarray(pred, dtype=np.float64)

	label_mean = np.mean(label_arr)
	pred_mean = np.mean(pred_arr)

	label_arr_centered = label_arr - label_mean
	pred_arr_centered = pred_arr - pred_mean

	# Compute the correlation between the reference and digitized signals and locate the maximum correlation.
	correlation = scipy.signal.correlate(label_arr_centered, pred_arr_centered, mode='full')

	n_label = np.size(label_arr)
	n_pred = np.size(pred_arr)

	lags = scipy.signal.correlation_lags(n_label, n_pred, mode='full')
	valid_lags_mask = (lags >= -max_shift) & (lags <= max_shift)

	max_correlation = np.nanmax(correlation[valid_lags_mask])
	all_max_indices = np.flatnonzero(correlation == max_correlation)
	best_idx = min(all_max_indices, key=lambda i: abs(lags[i]))
	time_shift = lags[best_idx]
	start_padding_len = max(time_shift, 0)
	pred_slice_start = max(-time_shift, 0)
	pred_slice_end = min(n_label - time_shift, n_pred)
	end_padding_len = max(n_label - n_pred - time_shift, 0)
	aligned_pred = np.concatenate((np.full(start_padding_len, np.nan), pred_arr[pred_slice_start:pred_slice_end],
	                               np.full(end_padding_len, np.nan)))

	def objective_func(v_shift):
		return np.nansum((label_arr - (aligned_pred - v_shift)) ** 2)

	if np.any(np.isfinite(label_arr) & np.isfinite(aligned_pred)):
		results = scipy.optimize.minimize_scalar(objective_func, method='Brent')
		vertical_shift = results.x
		aligned_pred -= vertical_shift
	return aligned_pred


def _calculate_image_score(group: pd.DataFrame) -> float:
	"""Helper function to calculate the total SNR score for a single image group."""

	unique_fs_values = group['fs'].unique()
	if len(unique_fs_values) != 1:
		raise ParticipantVisibleError('Sampling frequency should be consistent across each ecg')
	sampling_frequency = unique_fs_values[0]
	if sampling_frequency != int(len(group[group['lead'] == 'II']) / 10):
		raise ParticipantVisibleError('The sequence_length should be sampling frequency * 10s')
	sum_signal = 0
	sum_noise = 0
	for lead in LEADS:
		sub = group[group['lead'] == lead]
		label = sub['value_true'].values
		pred = sub['value_pred'].values

		aligned_pred = align_signals(label, pred, int(sampling_frequency * MAX_TIME_SHIFT))
		p_signal, p_noise = compute_power(label, aligned_pred)
		sum_signal += p_signal
		sum_noise += p_noise
	return compute_snr(sum_signal, sum_noise)


def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
	"""
	Compute the mean Signal-to-Noise Ratio (SNR) across multiple ECG leads and images for the PhysioNet 2025 competition.
	The final score is the average of the sum of SNRs over different lines, averaged over all unique images.
	Args:
		solution: DataFrame with ground truth values. Expected columns: 'id' and one for each lead.
		submission: DataFrame with predicted values. Expected columns: 'id' and one for each lead.
		row_id_column_name: The name of the unique identifier column, typically 'id'.
	Returns:
		The final competition score.

	Examples
	--------
	# >>> import pandas as pd
	# >>> import numpy as np
	# >>> row_id_column_name = "id"
	# >>> solution = pd.DataFrame({'id': ['343_0_I', '343_1_I', '343_2_I', '343_0_III', '343_1_III','343_2_III','343_0_aVR', '343_1_aVR','343_2_aVR',\
	# '343_0_aVL', '343_1_aVL', '343_2_aVL', '343_0_aVF', '343_1_aVF','343_2_aVF','343_0_V1', '343_1_V1', '343_2_V1','343_0_V2', '343_1_V2','343_2_V2',\
	# '343_0_V3', '343_1_V3', '343_2_V3','343_0_V4', '343_1_V4', '343_2_V4', '343_0_V5', '343_1_V5','343_2_V5','343_0_V6', '343_1_V6','343_2_V6',\
	# '343_0_II', '343_1_II','343_2_II', '343_3_II', '343_4_II', '343_5_II','343_6_II', '343_7_II','343_8_II','343_9_II','343_10_II','343_11_II'],\
	# 'fs': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],\
	# 'value':[0.1,0.3,0.4,0.6,0.6,0.4,0.2,0.3,0.4,0.5,0.2,0.7,0.2,0.3,0.4,0.8,0.6,0.7, 0.2,0.3,-0.1,0.5,0.6,0.7,0.2,0.9,0.4,0.5,0.6,0.7,0.1,0.3,0.4,\
	# 0.6,0.6,0.4,0.2,0.3,0.4,0.5,0.2,0.7,0.2,0.3,0.4]})
	# >>> submission = solution.copy()
	# >>> round(score(solution, submission, row_id_column_name), 4)
	# 25.8433
	# >>> submission.loc[0, 'value'] = 0.9 # Introduce some noise
	# >>> round(score(solution, submission, row_id_column_name), 4)
	# 13.6291
	# >>> submission.loc[4, 'value'] = 0.3 # Introduce some noise
	# >>> round(score(solution, submission, row_id_column_name), 4)
	# 13.0576
	#
	# >>> solution = pd.DataFrame({'id': ['343_0_I', '343_1_I', '343_2_I', '343_0_III', '343_1_III','343_2_III','343_0_aVR', '343_1_aVR','343_2_aVR',\
	# '343_0_aVL', '343_1_aVL', '343_2_aVL', '343_0_aVF', '343_1_aVF','343_2_aVF','343_0_V1', '343_1_V1', '343_2_V1','343_0_V2', '343_1_V2','343_2_V2',\
	# '343_0_V3', '343_1_V3', '343_2_V3','343_0_V4', '343_1_V4', '343_2_V4', '343_0_V5', '343_1_V5','343_2_V5','343_0_V6', '343_1_V6','343_2_V6',\
	# '343_0_II', '343_1_II','343_2_II', '343_3_II', '343_4_II', '343_5_II','343_6_II', '343_7_II','343_8_II','343_9_II','343_10_II','343_11_II'],\
	# 'fs': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],\
	# 'value':[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]})
	# >>> round(score(solution, submission, row_id_column_name), 4)
	# -384
	# >>> submission = solution.copy()
	# >>> round(score(solution, submission, row_id_column_name), 4)
	# 25.8433
	#
	# >>> # test alignment
	# >>> label = np.array([0, 1, 2, 1, 0])
	# >>> pred = np.array([0, 1, 2, 1, 0])
	# >>> aligned = align_signals(label, pred)
	# >>> expected_array = np.array([0, 1, 2, 1, 0])
	# >>> np.allclose(aligned, expected_array, equal_nan=True)
	# True
	#
	# >>> # Test 2: Vertical shift (DC offset) should be removed
	# >>> label = np.array([0, 1, 2, 1, 0])
	# >>> pred = np.array([10, 11, 12, 11, 10])
	# >>> aligned = align_signals(label, pred)
	# >>> expected_array = np.array([0, 1, 2, 1, 0])
	# >>> np.allclose(aligned, expected_array, equal_nan=True)
	# True
	#
	# >>> # Test 3: Time shift should be corrected
	# >>> label = np.array([0, 0, 1, 2, 1, 0., 0.])
	# >>> pred = np.array([1, 2, 1, 0, 0, 0, 0])
	# >>> aligned = align_signals(label, pred)
	# >>> expected_array = np.array([np.nan, np.nan, 1, 2, 1, 0, 0])
	# >>> np.allclose(aligned, expected_array, equal_nan=True)
	# True
	#
	# >>> # Test 4: max_shift constraint prevents optimal alignment
	# >>> label = np.array([0, 0, 0, 0, 1, 2, 1]) # Peak is far
	# >>> pred = np.array([1, 2, 1, 0, 0, 0, 0])
	# >>> aligned = align_signals(label, pred, max_shift=10)
	# >>> expected_array = np.array([ np.nan, np.nan, np.nan, np.nan, 1, 2, 1])
	# >>> np.allclose(aligned, expected_array, equal_nan=True)
	# True
	#
	# """
	for df in [solution, submission]:
		if row_id_column_name not in df.columns:
			raise ParticipantVisibleError(f"'{row_id_column_name}' column not found in DataFrame.")
		if df['value'].isna().any():
			raise ParticipantVisibleError('NaN exists in solution/submission')
		if not np.isfinite(df['value']).all():
			raise ParticipantVisibleError('Infinity exists in solution/submission')

	submission = submission[['id', 'value']]
	merged_df = pd.merge(solution, submission, on=row_id_column_name, suffixes=('_true', '_pred'))
	merged_df['image_id'] = merged_df[row_id_column_name].str.split('_').str[0]
	merged_df['row_id'] = merged_df[row_id_column_name].str.split('_').str[1].astype('int64')
	merged_df['lead'] = merged_df[row_id_column_name].str.split('_').str[2]
	merged_df.sort_values(by=['image_id', 'row_id', 'lead'], inplace=True)
	image_scores = merged_df.groupby('image_id').apply(_calculate_image_score, include_groups=False)
	return max(float(10 * np.log10(image_scores.mean())), -PERFECT_SCORE)


# >>> import pandas as pd
# >>> import numpy as np

if __name__ == "__main__":
	pass
	#Maximum possible score: +25.84 dB (approximately)

	# truth
	row_id_column_name = "id"

	#solution
	truth_df = pd.DataFrame(
		{'id': ['343_0_I', '343_1_I', '343_2_I', '343_0_III', '343_1_III', '343_2_III', '343_0_aVR',
                '343_1_aVR', '343_2_aVR', \
                '343_0_aVL', '343_1_aVL', '343_2_aVL', '343_0_aVF', '343_1_aVF', '343_2_aVF',
                '343_0_V1', '343_1_V1', '343_2_V1', '343_0_V2', '343_1_V2', '343_2_V2', \
                '343_0_V3', '343_1_V3', '343_2_V3', '343_0_V4', '343_1_V4', '343_2_V4', '343_0_V5',
                '343_1_V5', '343_2_V5', '343_0_V6', '343_1_V6', '343_2_V6', \
                '343_0_II', '343_1_II', '343_2_II', '343_3_II', '343_4_II', '343_5_II', '343_6_II',
                '343_7_II', '343_8_II', '343_9_II', '343_10_II', '343_11_II'], \
         'fs': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], \
         'value': [0.1, 0.3, 0.4, 0.6, 0.6, 0.4, 0.2, 0.3, 0.4, 0.5, 0.2, 0.7, 0.2, 0.3, 0.4, 0.8, 0.6,
                   0.7, 0.2, 0.3, -0.1, 0.5, 0.6, 0.7, 0.2, 0.9, 0.4, 0.5, 0.6, 0.7, 0.1, 0.3, 0.4, \
                   0.6, 0.6, 0.4, 0.2, 0.3, 0.4, 0.5, 0.2, 0.7, 0.2, 0.3, 0.4]})
	print(truth_df)

	submit_df = truth_df.copy()
	s = score(truth_df, submit_df, row_id_column_name)
	print(s) #25.8433122436753

	submit_df.loc[0, 'value'] = 0.9 # Introduce some noise
	submit_df.loc[4, 'value'] = 0.3
	s = score(truth_df, submit_df, row_id_column_name)
	print(s) #13.057634973665667

	if 1:
		#int(sampling_frequency * MAX_TIME_SHIFT)
		MAX_TIME_SHIFT = 0.2
		sampling_frequency = 1
		label = np.array([0.1, 0.1, 0.3, 0.4, 0.7, 0.3, 0.4])
		pred = label.copy()
		pred[0]=0
		#pred = label[1:]
		#pred  = np.array([0.3, 0.4, 0.7, 0.3,0.4 ])
		
		#aligned_pred = align_signals(label, pred, int(sampling_frequency * MAX_TIME_SHIFT))
		aligned_pred = align_signals(label, pred, 10)
		print(aligned_pred)

		p_signal, p_noise = compute_power(label, aligned_pred)
		print(p_signal)
		print(p_noise)

		mask = ~np.isnan(aligned_pred)
		print('check p_signal',(label[mask]**2).sum())
		print('check p_noise',((label[mask]-aligned_pred[mask])**2).sum())

		snr = compute_snr(p_signal, p_noise)
		snr_db =  max(float(10 * np.log10(snr)), -PERFECT_SCORE)
		print(snr, snr_db)
		#print('check snr',  min((p_signal / p_noise), PERFECT_SCORE))
		#return max(float(10 * np.log10(image_scores.mean())), -PERFECT_SCORE)

'''
in db

10 * np.log10(384) ≈ 25.84  # perfect score
10 * np.log10(1) = 0        # equal signal and noise power
10 * np.log10(0.001) = -30  # very noisy
	
	
Worst possible reported score: −384 dB
Best possible: +25.84 dB

'''

############################################################################################
# model.py
############################################################################################
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import timm
from timm.models.convnext import *

from config import *

# unet decoder

class MyDecoderBlock(nn.Module):
	def __init__(
			self,
			in_channel,
			skip_channel,
			out_channel,
	):
		super().__init__()
		self.conv1 = nn.Sequential(
			nn.Conv2d(in_channel + skip_channel, out_channel, kernel_size=3, padding=1, bias=False),
			nn.BatchNorm2d(out_channel),
			nn.ReLU(inplace=True),
		)
		self.attention1 = nn.Identity()
		self.conv2 = nn.Sequential(
			nn.Conv2d(out_channel, out_channel, kernel_size=3, padding=1, bias=False),
			nn.BatchNorm2d(out_channel),
			nn.ReLU(inplace=True),
		)
		self.attention2 = nn.Identity()

	def forward(self, x, skip=None):
		x = F.interpolate(x, scale_factor=2, mode='nearest')
		if skip is not None:
			x = torch.cat([x, skip], dim=1)
			x = self.attention1(x)
		x = self.conv1(x)
		x = self.conv2(x)
		x = self.attention2(x)
		return x


class MyUnetDecoder(nn.Module):
	def __init__(
			self,
			in_channel,
			skip_channel,
			out_channel,
	):
		super().__init__()
		self.center = nn.Identity()

		i_channel = [in_channel, ] + out_channel[:-1]
		s_channel = skip_channel
		o_channel = out_channel
		block = [
			MyDecoderBlock(i, s, o)
			for i, s, o in zip(i_channel, s_channel, o_channel)
		]
		self.block = nn.ModuleList(block)

	def forward(self, feature, skip):
		d = self.center(feature)
		decode = []
		for i, block in enumerate(self.block):
			if 0:
				print(i, d.shape, skip[i].shape if skip[i] is not None else 'none')
				print(block.conv1[0])
				print('')
			s = skip[i]
			d = block(d, s)
			decode.append(d)
		last = d
		return last, decode


def encode_with_convnext(e, x):
	encode = []
	# x 256
	x = e.stem(x)  # 64
	x = e.stages[0](x);
	encode.append(x)  # 64
	x = e.stages[1](x);
	encode.append(x)  # 32
	x = e.stages[2](x);
	encode.append(x)  # 16
	x = e.stages[3](x);
	encode.append(x)  # 8
	return encode


class Net(nn.Module):
	def __init__(self, pretrained=True, cfg=None):
		super(Net, self).__init__()
		self.output_type = ['infer', 'loss']
		self.register_buffer('D', torch.tensor(0))
		self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
		self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

		arch = 'convnext_tiny.fb_in22k' #'convnext_tiny_in22k'
		# seresnext26d_32x4d

		encoder_dim = {
			'convnext_tiny_in22k': [96, 192, 384, 768],
			'convnext_tiny.fb_in22k': [96, 192, 384, 768],
			'resnet50d': [64, 256, 512, 1024, 2048, ],
		}[arch]
		decoder_dim = [256, 128, 64, 32, 32]

		self.stem0 = nn.Sequential(
			nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
			nn.BatchNorm2d(32),
			nn.ReLU(inplace=True),
			nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
			nn.BatchNorm2d(32),
			nn.ReLU(inplace=True),
		)

		self.encoder = timm.create_model(
			model_name=arch, pretrained=pretrained, in_chans=3, num_classes=0, global_pool=''
		)

		self.decoder = MyUnetDecoder(
			in_channel=encoder_dim[-1],
			skip_channel=encoder_dim[:-1][::-1]+[32, 0],
			out_channel=decoder_dim,
		)
		self.lead = nn.Conv2d(decoder_dim[-1], NUM_LEAD + 1, kernel_size=1)
		self.horizontal = nn.Conv2d(decoder_dim[-1], NUM_HORIZONTAL + 1, kernel_size=1)
		self.vertical = nn.Conv2d(decoder_dim[-1], NUM_VERTICAL + 1, kernel_size=1)  # num_level+1

	# todo image level grade ???

	def forward(self, batch):
		device = self.D.device
		image = batch['image'].to(device)

		B, _3_, H, W = image.shape

		x = image.float() / 255
		x = (x - self.mean) / self.std

		# ---------------------------------------

		stem0 = self.stem0(x)
		e = self.encoder
		encode = encode_with_convnext(e, x)
		encode = [stem0]+encode
		#[print(f'encode_{i}', e.shape) for i,e in enumerate(encode)]

		last, decode = self.decoder(
			feature=encode[-1], skip=encode[:-1][::-1]+[None]
		)
		#[print(f'decode_{i}', e.shape) for i,e in enumerate(decode)]
		#print('last', last.shape)

		lead = self.lead(last)
		horizontal = self.horizontal(last)
		vertical = self.vertical(last)

		output = {}
		if 'loss' in self.output_type:
			output['lead_loss'] = F.cross_entropy(
				lead, batch['lead'].long().to(device))
			output['horizontal_loss'] = F.cross_entropy(
				horizontal, batch['horizontal'].long().to(device))
			output['vertical_loss'] = F.cross_entropy(
				vertical, batch['vertical'].long().to(device))

		if 'infer' in self.output_type:
			output['lead'] = torch.softmax(lead, 1)
			output['horizontal'] = torch.softmax(horizontal, 1)
			output['vertical'] = torch.softmax(vertical, 1)

		return output


def run_check_net():
	H, W = 256, 768
	batch_size = 4

	batch = {
		'image': torch.from_numpy(
			np.random.randint(0, 256, (batch_size, 3, H, W))).byte(),
		'lead': torch.from_numpy(
			np.random.choice(NUM_LEAD, (batch_size, H, W))).byte(),
		'horizontal': torch.from_numpy(
			np.random.choice(NUM_HORIZONTAL, (batch_size, H, W))).byte(),
		'vertical': torch.from_numpy(
			np.random.choice(NUM_VERTICAL, (batch_size, H, W))).byte(),
	}

	net = Net(pretrained=True).cuda()
	# print(net)

	with torch.no_grad():
		with torch.amp.autocast('cuda'):
			output = net(batch)
	# ---


	print('batch')
	for k, v in batch.items():
		print(f'{k:>32} : {v.shape} ')

	print('output')
	for k, v in output.items():
		if 'loss' not in k:
			print(f'{k:>32} : {v.shape} ')
	print('loss')
	for k, v in output.items():
		if 'loss' in k:
			print(f'{k:>32} : {v.item()} ')

# main #################################################################
if __name__ == '__main__':
	run_check_net()
############################################################################################
############################################################################################

# 1. Using Unet for pixel label
import sys
sys.path.append('/kaggle/input/kaggle-physionet-hengck-demo-00')

from model import *
from dataset import *
from config import *

import matplotlib
import matplotlib.pyplot as plt   

print('import ok!!!')

net = Net(pretrained=False)
f = torch.load('/kaggle/input/kaggle-physionet-hengck-demo-00/checkpoint.pth', map_location=lambda storage, loc: storage)
state_dict = f['state_dict']
print(net.load_state_dict(state_dict, strict=False))  

net = net.eval()
net.output_type = ['infer']

# dummy data ....
KAGGLE_DIR = '/kaggle/input/physionet-ecg-image-digitization'
class ECGDataset(Dataset):
	def __init__(self):
		self.length = 1000000

		image_id = 31294838
		image_file = f'{KAGGLE_DIR}/train/{image_id}/{image_id}-0001.png'
		image = cv2.imread(image_file, cv2.IMREAD_COLOR_RGB)
		csv_file = f'{KAGGLE_DIR}/train/{image_id}/{image_id}.csv'
		truth_df = pd.read_csv(csv_file)

		crop = make_demo_crop(image)
		lead, horizontal, vertical = make_demo_mask(crop, truth_df)
		print('crop:', crop.shape)
		print('lead:', lead.shape)
		print('horizontal:', horizontal.shape)
		print('vertical:', vertical.shape)
		self.crop = crop
		self.lead = lead
		self.horizontal = horizontal
		self.vertical = vertical

	def __len__(self):
		return self.length

	def __getitem__(self, index):
		out = train_transform(
			image=self.crop.copy(),
			mask=self.lead.copy(),
			horizontal=self.horizontal.copy(),
			vertical=self.vertical.copy(),
		)
		r = {}
		r['image'     ] = torch.from_numpy(np.ascontiguousarray(out['image'].transpose(2,0,1)))  # float32, normalized, CHW
		r['lead'] = torch.from_numpy(out['mask'])
		r['horizontal'] = torch.from_numpy(out['horizontal'])
		r['vertical'  ] = torch.from_numpy(out['vertical'])
		return r

# let's try some image ---------------------------------------------
valid_dataset = ECGDataset()

net = net.cuda()
for trial in range(3):
	print(f'trial:{trial}')
	r = valid_dataset[np.random.choice(len(valid_dataset))]
	batch = {
		'image':r['image'].unsqueeze(0),
	}
	with torch.amp.autocast('cuda', dtype=torch.bfloat16):
		with torch.no_grad():
			output = net(batch)


	if 1:
		image = batch['image'].permute(0,2,3,1).contiguous().data.cpu().numpy()
		horizontal = output['horizontal'].argmax(1).byte().data.cpu().numpy()
		vertical = output['vertical'].argmax(1).byte().data.cpu().numpy()
		lead = output['lead'].argmax(1).byte().data.cpu().numpy()

		B = len(image)
		for b in range(B):
			m = image[b]
			h = horizontal[b]
			v = vertical[b]
			l = lead[b]
			h = color_horizontal(h)
			v = color_vertical(v)
			l = color_lead(l)

			g = cv2.cvtColor(m, cv2.COLOR_RGB2GRAY)
			g = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
			overlay = g.copy()
			overlay[h.sum(-1)!=0] =h[h.sum(-1)!=0]
			overlay[v.sum(-1)!=0] =v[v.sum(-1)!=0]
			overlay[l.sum(-1)!=0] =l[l.sum(-1)!=0]

			all = np.vstack([m,l,h,v])

			plt.imshow(overlay)
			plt.show()
			plt.imshow(all)
			plt.show()


###########################################################################3
# 2. Unwarp Mask to canonical reference 

import numpy as np
import cv2

import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt
import matplotlib


def rectify_image(
	image, gridpoint_xy
):
	H, W = 1700, 2200 #reference size
	H1,W1 = image.shape[:2]
	sparse_map = gridpoint_xy/[[[W1-1,H1-1]]]*2 -1
	sparse_map = torch.from_numpy(np.ascontiguousarray(sparse_map.transpose(2, 0, 1))).unsqueeze(0).float()
	dense_map  = F.interpolate(sparse_map, size=(H, W), mode='bilinear', align_corners=True)
	distort    = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0).float()
	rectified = F.grid_sample(
		distort, dense_map.permute(0, 2, 3, 1), mode='bilinear', padding_mode='border', align_corners=False
	)
	rectified = rectified.data.cpu().numpy()
	rectified = rectified[0].transpose(1, 2, 0).astype(np.uint8)
	return rectified

kaggle_dir = '/kaggle/input/physionet-ecg-image-digitization'
processed_dir = '/kaggle/input/hengck23-gridpoint-demo'

all=[]
image_id ='4211091537'
for type_id in ['0005', '0006', '0012']: 
    print('type_id:', type_id)

    image_file = f'{kaggle_dir}/train/{image_id}/{image_id}-{type_id}.png' 
    image = cv2.imread(image_file, cv2.IMREAD_COLOR_RGB)
    gridpoint_xy = np.load(f'{processed_dir}/{image_id}-{type_id}.gridpoint_xy.npy' ) #detected grid point from unet ,,,
    
    rectified = rectify_image(
    	image, gridpoint_xy
    )
    
    plt.imshow(image)
    plt.show()
    plt.imshow(rectified)
    plt.show()
    all.append(rectified[-1000:, 0:1000])

print('compare all results:')
plt.imshow(np.hstack(all), aspect='equal')
plt.show()

##############################################################################3
# 3. Mask to time series(lead signal)

import pandas as pd
import cv2
import numpy as np


import matplotlib.pyplot as plt
import matplotlib
import torch
import torch.nn.functional as F

import sys
sys.path.append('/kaggle/input/kaggle-physionet-hengck-demo-00')
from kaggle_metric import *
def compute_one_snr(predict, truth, max_shift=100):
	t = truth
	p = predict
	aligned = align_signals(t, p, max_shift)
	p_signal, p_noise = compute_power(t, aligned)
	snr = compute_snr(p_signal, p_noise)
	snr_db = max(float(10 * np.log10(snr)), -PERFECT_SCORE)
	return snr_db


KAGGLE_DIR = '/kaggle/input/physionet-ecg-image-digitization'
GSY = 39.38095238095238 #height of grid 'square'


#load dummy data
image_id = 31294838
image_file = f'{KAGGLE_DIR}/train/{image_id}/{image_id}-0001.png'
image = cv2.imread(image_file, cv2.IMREAD_COLOR_RGB)
csv_file = f'{KAGGLE_DIR}/train/{image_id}/{image_id}.csv'
truth_df = pd.read_csv(csv_file)

H,W, _ = image.shape


#example signal ------
lead = 'I'
y0 = 708  #zero mV
x0,x1 = 118, 610  #start to end of signal


t    = truth_df[lead].values
mask = ~np.isnan(t)
t    = t[mask]
L = len(t)
print('lead:', lead, L)

overlay = image.copy()
point=[]  #ground truth of pixel label
for i in range(0, L):
	px = int(round(x0 + (i / (L-1)) * (x1 - x0-1)))
	py = int(round(y0 - t[i] * 2 * GSY))
	point.append([px, py])
	overlay[py, px] = [0,255,0]

probility=np.zeros((H,W),np.float32) #probability from unet
for i in range(0, L-1):
	x0, y0 = point[i]
	x1, y1 = point[i+1]
	cv2.line(probility,(x0,y0),(x1,y1), 1,1)#, cv2.LINE_AA)

#make a crop
my,mx=np.where(probility>0)
my0 = my.min()
my1 = my.max()+1
mx0 = mx.min()
mx1 = mx.max()+1
print('crop:', my0, my1, mx0, mx1)

crop = probility[my0:my1, mx0:mx1]
plt.title('probability crop')
plt.imshow(crop,cmap='gray')
plt.show()

plt.title('overlay crop')
plt.imshow(overlay[my0:my1, mx0:mx1],)
plt.show()



def mask_to_signal(probility, num_sample, zero_mv,  mV_per_pixel):
	H, W = probility.shape
	m = torch.from_numpy(probility).float() #(mask > 0).float()
	idx = torch.arange(H, device=m.device).view(H, 1).to(m.dtype)  # (H,1)
	num = (m * idx).sum(dim=0)  # sum of indices where mask==1, per column -> (W,)
	den = m.sum(dim=0)  # count of ones per column -> (W,)
	non_zero_signal = num / den.clamp_min(1)  # avoid div-by-0 :
	## todo: use nan for missing instead ... then interpolate

	signal = (zero_mv - non_zero_signal) * mV_per_pixel
	resampled = F.interpolate(
		signal.view(1, 1, W), size=num_sample, mode="linear", align_corners=False
	).view(-1) #todo: align_corners=False ???
	resampled = resampled.data.cpu().numpy()
	return resampled


truth = t
num_sample = L
zero_mv = 708-my0  #708 is the bottom of the dc pulse in image
mV_per_pixel = 1/(2*GSY)

resampled = mask_to_signal(crop, num_sample, zero_mv, mV_per_pixel)

snr = compute_one_snr(resampled, truth, max_shift=100)
print('snr', snr)

plt.plot(resampled, label='resampled')
plt.plot(t, label='truth')
plt.legend()
plt.show()


#another example signal ------
#lead = 'I'
#y0 = 708  #zero mV
#x0,x1 = 118, 610  #start to end of signal

for lead,y0,x0,x1 in [
    ['aVR',708,  610, 1102],
    ['V1', 708, 1102, 1594],
    ['V4', 708, 1594, 2087],
]:

    t    = truth_df[lead].values
    mask = ~np.isnan(t)
    t    = t[mask]
    L = len(t)
    print('lead:', lead, L)
    
    overlay = image.copy()
    point=[]  #ground truth of pixel label
    for i in range(0, L):
    	px = int(round(x0 + (i / (L-1)) * (x1 - x0-1)))
    	py = int(round(y0 - t[i] * 2 * GSY))
    	point.append([px, py])
    	overlay[py, px] = [0,255,0]
    
    probility=np.zeros((H,W),np.float32) #probability from unet
    for i in range(0, L-1):
    	x0, y0 = point[i]
    	x1, y1 = point[i+1]
    	cv2.line(probility,(x0,y0),(x1,y1), 1,1)#, cv2.LINE_AA)
    
    #make a crop
    my,mx=np.where(probility>0)
    my0 = my.min()
    my1 = my.max()+1
    mx0 = mx.min()
    mx1 = mx.max()+1
    print('crop:', my0, my1, mx0, mx1)
    
    crop = probility[my0:my1, mx0:mx1]
    plt.title('probability crop')
    plt.imshow(crop,cmap='gray')
    plt.show()
    
    plt.title('overlay crop')
    plt.imshow(overlay[my0:my1, mx0:mx1],)
    plt.show()
    
    
    truth = t
    num_sample = L
    zero_mv = 708-my0  #708 is the bottom of the dc pulse in image
    mV_per_pixel = 1/(2*GSY)
    
    resampled = mask_to_signal(crop, num_sample, zero_mv, mV_per_pixel)
    
    snr = compute_one_snr(resampled, truth, max_shift=100)
    print('snr', snr)
    
    plt.plot(resampled, label='resampled')
    plt.plot(t, label='truth')
    plt.legend()
    plt.show()