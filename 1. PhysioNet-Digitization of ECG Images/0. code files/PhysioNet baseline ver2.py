import pandas as pd
import numpy as np
import cv2
from glob import glob
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm
from scipy.signal import medfilt     

from typing import Tuple

import numpy as np
import pandas as pd

import scipy.optimize                    #  상관관계(correlation)계산과 최적화(Brent방법으로 vertical shift보정)           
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
    p_signal = np.sum(label**2)
    p_noise = np.sum(noise**2)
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
    aligned_pred = np.concatenate((np.full(start_padding_len, np.nan), pred_arr[pred_slice_start:pred_slice_end], np.full(end_padding_len, np.nan)))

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
    >>> import pandas as pd
    >>> import numpy as np
    >>> row_id_column_name = "id"
    >>> solution = pd.DataFrame({'id': ['343_0_I', '343_1_I', '343_2_I', '343_0_III', '343_1_III','343_2_III','343_0_aVR', '343_1_aVR','343_2_aVR',\
    '343_0_aVL', '343_1_aVL', '343_2_aVL', '343_0_aVF', '343_1_aVF','343_2_aVF','343_0_V1', '343_1_V1', '343_2_V1','343_0_V2', '343_1_V2','343_2_V2',\
    '343_0_V3', '343_1_V3', '343_2_V3','343_0_V4', '343_1_V4', '343_2_V4', '343_0_V5', '343_1_V5','343_2_V5','343_0_V6', '343_1_V6','343_2_V6',\
    '343_0_II', '343_1_II','343_2_II', '343_3_II', '343_4_II', '343_5_II','343_6_II', '343_7_II','343_8_II','343_9_II','343_10_II','343_11_II'],\
    'fs': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],\
    'value':[0.1,0.3,0.4,0.6,0.6,0.4,0.2,0.3,0.4,0.5,0.2,0.7,0.2,0.3,0.4,0.8,0.6,0.7, 0.2,0.3,-0.1,0.5,0.6,0.7,0.2,0.9,0.4,0.5,0.6,0.7,0.1,0.3,0.4,\
    0.6,0.6,0.4,0.2,0.3,0.4,0.5,0.2,0.7,0.2,0.3,0.4]})
    >>> submission = solution.copy()
    >>> round(score(solution, submission, row_id_column_name), 4)
    25.8433
    >>> submission.loc[0, 'value'] = 0.9 # Introduce some noise
    >>> round(score(solution, submission, row_id_column_name), 4)
    13.6291
    >>> submission.loc[4, 'value'] = 0.3 # Introduce some noise
    >>> round(score(solution, submission, row_id_column_name), 4)
    13.0576

    >>> solution = pd.DataFrame({'id': ['343_0_I', '343_1_I', '343_2_I', '343_0_III', '343_1_III','343_2_III','343_0_aVR', '343_1_aVR','343_2_aVR',\
    '343_0_aVL', '343_1_aVL', '343_2_aVL', '343_0_aVF', '343_1_aVF','343_2_aVF','343_0_V1', '343_1_V1', '343_2_V1','343_0_V2', '343_1_V2','343_2_V2',\
    '343_0_V3', '343_1_V3', '343_2_V3','343_0_V4', '343_1_V4', '343_2_V4', '343_0_V5', '343_1_V5','343_2_V5','343_0_V6', '343_1_V6','343_2_V6',\
    '343_0_II', '343_1_II','343_2_II', '343_3_II', '343_4_II', '343_5_II','343_6_II', '343_7_II','343_8_II','343_9_II','343_10_II','343_11_II'],\
    'fs': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],\
    'value':[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]})
    >>> round(score(solution, submission, row_id_column_name), 4)
    -384
    >>> submission = solution.copy()
    >>> round(score(solution, submission, row_id_column_name), 4)
    25.8433

    >>> # test alignment
    >>> label = np.array([0, 1, 2, 1, 0])
    >>> pred = np.array([0, 1, 2, 1, 0])
    >>> aligned = align_signals(label, pred)
    >>> expected_array = np.array([0, 1, 2, 1, 0])
    >>> np.allclose(aligned, expected_array, equal_nan=True)
    True

    >>> # Test 2: Vertical shift (DC offset) should be removed
    >>> label = np.array([0, 1, 2, 1, 0])
    >>> pred = np.array([10, 11, 12, 11, 10])
    >>> aligned = align_signals(label, pred)
    >>> expected_array = np.array([0, 1, 2, 1, 0])
    >>> np.allclose(aligned, expected_array, equal_nan=True)
    True

    >>> # Test 3: Time shift should be corrected
    >>> label = np.array([0, 0, 1, 2, 1, 0., 0.])
    >>> pred = np.array([1, 2, 1, 0, 0, 0, 0])
    >>> aligned = align_signals(label, pred)
    >>> expected_array = np.array([np.nan, np.nan, 1, 2, 1, 0, 0])
    >>> np.allclose(aligned, expected_array, equal_nan=True)
    True
    
    >>> # Test 4: max_shift constraint prevents optimal alignment
    >>> label = np.array([0, 0, 0, 0, 1, 2, 1]) # Peak is far
    >>> pred = np.array([1, 2, 1, 0, 0, 0, 0])
    >>> aligned = align_signals(label, pred, max_shift=10)
    >>> expected_array = np.array([ np.nan, np.nan, np.nan, np.nan, 1, 2, 1])
    >>> np.allclose(aligned, expected_array, equal_nan=True)
    True

    """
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

SCAN_HEIGHT   = 1652
CROP_TOP      = 400
RED_THRESHOLD = 160
MAX_SHIFT     = 0.2

train = pd.read_csv('/kaggle/input/physionet-ecg-image-digitization/train.csv')
test  = pd.read_csv('/kaggle/input/physionet-ecg-image-digitization/test.csv')

def fit_mean_model(train, verbose=False):
    """Compute minima, maxima and means of the time series"""
    mean_dict = defaultdict(list)
    for idx, row in tqdm(train.iterrows(), total=len(train)):
        labels = pd.read_csv(f'/kaggle/input/physionet-ecg-image-digitization/train/{row.id}/{row.id}.csv')
        for lead in labels.columns:
            values = labels[lead]
            values = values[~values.isna()]
            mean_dict[lead].append(values)

    for lead in mean_dict.keys():
        # Resample every time series to 20000 samples
        mean_dict[lead] = [
            np.interp(np.linspace(0, len(values)-1, 20000), np.arange(len(values)), values)
            for values in mean_dict[lead]
        ]

        # Stack all ECGs
        mean_dict[lead] = np.stack(mean_dict[lead])

        # Plot the mean ECG
        if verbose:
            m = mean_dict[lead].mean(axis=0)
            # s = mean_dict[lead].std(axis=0)
            plt.figure(figsize=(12, 2))
            plt.title(f"Mean curve for {lead}")
            plt.plot(m)
            plt.axhline(0, color='gray')
            plt.ylabel('mV')
            plt.show()
    return mean_dict

def validate_mean_model(val, mean_dict):
    snr_list = []
    for idx, row in tqdm(val.iterrows(), total=len(val)):
        labels = pd.read_csv(f'/kaggle/input/physionet-ecg-image-digitization/train/{row.id}/{row.id}.csv')

        # Evaluate the signal-to-noise ratio
        sum_signal = 0
        sum_noise = 0
        for lead in labels.columns:
            label = labels[lead]
            label = label[~label.isna()]
            pred = mean_dict[lead].mean(axis=0)
            pred = np.interp(np.linspace(0, 1, len(label)), np.linspace(0, 1, len(pred)), pred)
            assert len(label) == len(pred)

            aligned_pred = align_signals(label, pred, int(row.fs * MAX_TIME_SHIFT))
            p_signal, p_noise = compute_power(label, aligned_pred)
            sum_signal += p_signal
            sum_noise += p_noise

        snr = compute_snr(sum_signal, sum_noise)
        # print(f"{idx=:4d} id={row.id} SNR: {snr:.2f}") 
        snr_list.append(snr)

    snr = np.array(snr_list).mean()
    val_score = max(float(10 * np.log10(snr)), -PERFECT_SCORE)
    print(f"# Validation SNR for mean prediction: {snr:.2f} {val_score=:.2f}")

# Validate the mean model
train_test_split_loc = int(len(train)*0.8)
mean_dict = fit_mean_model(train.iloc[:train_test_split_loc], verbose=True)
validate_mean_model(train.iloc[train_test_split_loc:], mean_dict)

# Refit the mean model to the full dataset
mean_dict = fit_mean_model(train, verbose=False)

class MarkerFinder:
    """This class finds the 13 markers in scanned ECG images and guesses the 4 line ends."""
    def __init__(self, show_templates=False):
        # Derive the templates from type I images
        # np.max keeps the gridlines and markers and removes the ECG lines
        ima = np.max([
            cv2.imread('/kaggle/input/physionet-ecg-image-digitization/train/4292118763/4292118763-0001.png'),
            cv2.imread('/kaggle/input/physionet-ecg-image-digitization/train/4289880010/4289880010-0001.png'),
            cv2.imread('/kaggle/input/physionet-ecg-image-digitization/train/4284351157/4284351157-0001.png'),
        ], axis=0)

        # Template points in global coordinates of type I images
        absolute_points = np.zeros((17, 2), dtype=int)
        for i in range(3):
            absolute_points[5 * i] = np.array([707 + 284 * i, 118])  # y, x
            for j in range(1, 5):
                absolute_points[5 * i + j] = np.array([707 + 284 * i, 118 + 492 * j])
        absolute_points[5 * 3] = np.array([1535, 118])
        absolute_points[5 * 3 + 1] = np.array([1535, 118 + 492 * 4])

        # Top left corner of template rectangle
        template_positions = [None] * 17
        for i in range(len(absolute_points)):
            if absolute_points[i][1] < 118 + 492 * 4:
                if i % 5 == 0:
                    template_positions[i] = (absolute_points[i][0] - 87, absolute_points[i][1] - 50) # y, x
                else:
                    template_positions[i] = (absolute_points[i][0] - 37, absolute_points[i][1] - 13)

        # Height and width of the templates
        template_sizes = np.array([(105, 60)] * 17) # height, width

        # Convert the points to relative coordinates (inside the template)
        template_points = [np.array([absolute_points[i][0] - template_positions[i][0],
                                     absolute_points[i][1] - template_positions[i][1]])
                           if template_positions[i] is not None
                           else None
                           for i in range(len(absolute_points))]

        # Save the template matrices
        templates = [None] * 17
        for i in range(len(template_positions)):
            if template_points[i] is not None:
                template = (ima[template_positions[i][0]:template_positions[i][0]+template_sizes[i][0],
                            template_positions[i][1]:template_positions[i][1]+template_sizes[i][1]])
                
                templates[i] = template

        # Plot the template matrices
        if show_templates:
            _, axs = plt.subplots(4, 4, figsize=(5, 7))
            for i in range(len(template_positions)):
                if template_points[i] is not None:
                    template = templates[i].copy()
                    cv2.rectangle(template,
                                  (template_points[i][1]-1, template_points[i][0]-1),
                                  (template_points[i][1]+1, template_points[i][0]+1),
                                  [255, 0, 0], 2)
                    axs[i // 5, i % 5].imshow(template)

            for i in range(13, len(axs.ravel())):
                axs.ravel()[i].axis('off')
            plt.tight_layout()
            plt.suptitle('The templates for the 13 markers', y=1.01)
            plt.show()

        self._absolute_points = absolute_points
        self._template_positions = template_positions
        self._template_sizes = template_sizes
        self._template_points = template_points
        self._templates = templates 

    def find_markers(self, ima, warn=False, plot=False, title=''):
        """Return 17 markers as list of size-2 integer arrays (row, column)

        Parameters:
        ima: array of shape (1652, height, 3)
        """
        original_shape = ima.shape
        if ima.shape[0] != SCAN_HEIGHT:
            # raise ValueError("Implemented only for scanned images (image types 3, 4, 11, 12)")
            print(f"Warning: Image height {ima.shape[0]} != {SCAN_HEIGHT}. Resizing..")
            ima_resized = cv2.resize(ima, (int(ima.shape[1] * SCAN_HEIGHT / ima.shape[0]), SCAN_HEIGHT))
            if plot:
                plt.figure(figsize=(12, 8))
                plt.imshow(ima_resized)
                plt.title(f"Resized {title}")
                plt.show()
            ima = ima_resized

        markers = [None] * 17

        try:
            # Find 13 template-based markers
            for j in range(len(self._templates)):
                if self._template_points[j] is not None:
                    t = self._template_positions[j][0]-100
                    l = max(self._template_positions[j][1]-100, 0)
                    search_range = (ima[t:self._template_positions[j][0]+100+self._template_sizes[j][0],
                                    l:self._template_positions[j][1]+250+self._template_sizes[j][0]])
                    res = cv2.matchTemplate(search_range, self._templates[j], cv2.TM_CCOEFF)
                    min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)
    
                    top_left = max_loc
                    if warn and max_val < 3e7:
                        bottom_right = (top_left[0] + self._templates[j].shape[1], top_left[1] + self._templates[j].shape[0])
                        print(j, top_left, max_val)
                        search_range = search_range.copy()
                        cv2.rectangle(search_range, top_left, bottom_right, 0, 2)
                        plt.imshow(search_range)
                        plt.show()
                    markers[j] = np.array((t + top_left[1] + self._template_points[j][0], l + top_left[0] + self._template_points[j][1]))
                    
            # Guess the ends of the first three lines (can be outside the bounding box of the image)
            for i in range(3):
                m = markers[5 * i + 3] * 2 - markers[5 * i + 2]
                markers[5 * i + 4] = m
            # Guess the end of the fourth line (can be outside the bounding box of the image)
            markers[16] = ((markers[14] * (284 + 260) - markers[9] * 260) / 284).astype(int)
                
        except Exception as e:
            print(f"Marker detection failed: {e}. Using default markers")
            markers = [np.array([SCAN_HEIGHT//2, 100*i]) for i in range(17)]
        

        if plot:
            # ima = ima.copy()
            plot_ima = ima if ima.shape == original_shape else cv2.resize(ima, original_shape[:2][::-1])
            plot_ima = plot_ima.copy()
            for m in markers:
                if m is not None:
                    cv2.rectangle(plot_ima, (m[1]-40, m[0]-40), (m[1]+40, m[0]+40), (255, 0, 0), 2)
            # plt.figure(figsize=(12, 8))
            plt.imshow(plot_ima)
            plt.title(title)
            plt.show()
        return markers

    @staticmethod
    def lead_info(lead):
        """Specify which markers mark the begin and the end of a lead."""
        begin, end = {
            'I': (0, 1),
            'II-subset': (5, 6),
            'III': (10, 11),
            'aVR': (1, 2),
            'aVL': (6, 7),
            'aVF': (11, 12),
            'V1': (2, 3),
            'V2': (7, 8),
            'V3': (12, 13),
            'V4': (3, 4),
            'V5': (8, 9),
            'V6': (13, 14),
            'II': (15, 16),
        }[lead]
        return begin // 5, begin, end

    def demo(self, ima, warn=False, title=''):
        """Plot the image with red markers"""
        markers = self.find_markers(ima, warn, plot=True, title=title)

mf = MarkerFinder(show_templates=False)

ima = cv2.imread('/kaggle/input/physionet-ecg-image-digitization/train/1026034238/1026034238-0011.png') # correct
mf.demo(ima, warn=False, title='Scanned ECG with 17 line endpoints')

# 개선: 타입 5/6/9/10용. (find_line_by_topdown_sweep, get_lead_from_top_bottom 등 그대로)
def convert_mobile(ima, markers,n_timesteps, verbose=False):
    """Convert mobile/handheld images (type 5,6,9,10) to 12 leads using line detection."""
    try:
        # 모바일 전용 전처리: 그레이 → B/W + 강한 denoise (블러/노이즈 대응)
        gray  = cv2.cvtColor(ima, cv2.COLOR_BGR2GRAY)
        # Canny 에지 검출로 선 강조 (모바일 블러 보상)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        # Median blur로 노이즈 제거 + 에지 보존
        denoised = cv2.medianBlur(edges, 5)  # kernel=5로 모바일 스팟 제거
        # B/W 변환: 에지 > 128로 threshold (기존 Red 채널 대신)
        ima_bw = denoised > 128  # False=black (선), True=white

        # Crop 상단 (모바일에도 헤더 있을 수 있음)
        crop_top = CROP_TOP   # 400
        ima_bw = ima_bw[crop_top:]

        if verbose:
            plt.figure(figsize=(6, 4))
            plt.imshow(ima_bw, cmap='gray')
            plt.title('Denoised B/W for Mobile Image')
            plt.show()
            
        # 기존 sweep 재사용: 4개선 추출(tops/bottoms)
        tops, bottoms = [], []
        for i in range(4):
            top, bottom = find_line_by_topdown_sweep(ima_bw)
            tops.append(top)
            bottoms.append(bottom)

        # Global 좌표 복원
        tops = [t + crop_top for t in tops]
        bottoms = [b + crop_top for b in bottoms]

        # 12개 리드 추출
        n_timesteps['II-subset'] = n_timesteps['I']
        preds = {}
        for lead in LEADS + ['II-subset']:
            pred = get_lead_from_top_bottom(tops, bottoms, lead, n_timesteps[lead], markers)
            preds[lead] = pred

        # II 평균화
        preds['II'][:len(preds['II-subset'])] = (preds['II'][:len(preds['II-subset'])] + preds['II-subset']) / 2
        del preds['II-subset']

        # Einthoven 적용
        apply_einthoven(preds)

        # 클리핑 (NaN/Inf방지)
        for lead in preds:
            preds[lead] = np.clip(np.nan_to_num(preds[lead], nan=0.0), -1.5, 0.9)

        if verbose:
            plt.figure(figsize=(12, 4))
            plt.plot(preds['II'])
            plt.title('Extracted II from Mobile Image (Sweep-based')
            plt.show()
        return preds

    except Exception as e:
        print(f"Mobile conversion failed: {e}. Falling back to uniform baseline.")
        preds = {lead: np.zeros(n_timesteps[lead]) for lead in LEADS}
        apply_einthoven(preds)
        return preds

def find_line_by_topdown_sweep(ima):
    """Find the topmost black line in an image and remove it.
    
    Parameters:
    ima: 2d boolean image array (False = black, True=white), will be updated

    Return values:
    top: topmost black pixel in every column of the matrix
    bottom: topmost white pixel in every column of the matrix below the topmost black pixel
    """
    # Find the topmost black pixels
    top = np.argmin(ima, axis=0) # topmost black (False) pixel per column; 0 if there are no black pixels

    # Extend into columns without black pixels
    median_top = int(np.median(top))
    top[top == 0] = median_top
    top[top > median_top + 300] = median_top

    # bound from below
    strip_width = 64
    for strip_left in range(0, ima.shape[1], strip_width):
        median_top_strip = int(np.median(top[strip_left:strip_left+strip_width]))
        if median_top_strip > median_top + 300:
            median_top_strip = median_top
        strip = ima[median_top_strip+80:, strip_left:strip_left+strip_width]
        all_white = strip.all(axis=1)
        if all_white.size > 0:
            first_white_row = np.argmax(all_white)
            if first_white_row > 0 or all_white[0]:
                first_white_row += median_top_strip + 80
                mask = top > first_white_row
                mask[:strip_left] = False
                mask[strip_left+strip_width:] = False
                top[mask] = median_top_strip

    # Paint black everything above
    mask = np.tile(np.arange(len(ima)).reshape(-1, 1), reps=(1, ima.shape[1]))
    mask = mask >= top   # True for lower part of image
    ima  &= mask         # paint black whatever is above the line

    # Find the topmost white pixels
    bottom = np.argmax(ima, axis=0)     # topmost white (True) pixel per column; 0 if there are no white pixels

    # Paint white everything above
    bottomx = np.maximum(bottom, np.median(top) + 100)  # overpaints the letters
    mask = np.tile(np.arange(len(ima)).reshape(-1, 1), reps=(1, ima.shape[1]))
    mask = mask < bottomx    # True for upper part of image
    ima |= mask              # paint white whatever is above the line
    ima[:,:-1] |= mask[:, 1:]
    ima[:, 1:] |= mask[:, :-1]

    return top, bottom
    
def get_lead_from_top_bottom(tops, bottoms, lead, number_of_rows, markers):
    """Extract and resample one lead from an ECG line.

    Parameters:
    tops: list of 4 arrays of shape (image_width, )
    bottoms: list of 4 arrays of shape(image_width, )
    lead: one of the 12 lead labels (string)
    number_of_rows: number of samples required (int)
    markers: 17 markers as list of size-2 integer arrays (row, column)
    """

    # Select the markers and determine the baseline
    line, begin, end = mf.lead_info(lead)
    top = tops[line]
    bottom = bottoms[line]
    begin, end = markers[begin], markers[end]
    baseline = np.linspace(begin[0], end[0], end[1] - begin[1])

    pred0 = (top[begin[1]:end[1]] + bottom[begin[1]:end[1]]) / 2
    if len(pred0) < len(baseline):
        print(f"smaller: {len(pred0)} < {len(baseline)}")

    baseline = baseline[:len(pred0)]  # in case end is outside the image
    pred = baseline - pred0

    # Scale
    pred /= 80  # 80 pixels = 1 mV

    # Fix pixels obscured by the markers
    if lead in ['aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']:
        # first four values can be obscured by the marker
        pred[:4][pred[:4] > 0.2] = pred[4]

    if lead in ['I', 'II-subset', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3']:
        # last five pixels can be obscured byt the marker
        pred[:2] = pred[2]

    # Upsample
    pred = np.interp(np.linspace(0, 1, number_of_rows),
                     np.linspace(0, 1, len(pred)),
                     pred)

    # Fix impausible predictions
    pred = np.where((-1.5 <= pred) & (pred <= 0.9), pred, 0)

    # Median filter proposed by  @guntasdhanjal
    pred = medfilt(pred, kernel_size=5)

    # In the last 0.2 s, implausible predictions are more probable
    # because MarkerFinder sometimes doesn't get the end right
    if lead in ['II']:
        n_tail = number_of_rows // 48
        pred[-n_tail:] = np.where(np.abs(pred[-n_tail:]) <= 0.9, pred[-n_tail:], 0)
    if lead in ['V4', 'V5', 'V6']:
        n_tail = number_of_rows // 12
        pred[-n_tail:] = np.where(np.abs(pred[-n_tail:]) <= 0.9, pred[-n_tail:], 0)

    return pred

def convert_scanned_color(ima, markers, n_timesteps, verbose=False):
    """Convert a scanned color image (type 3 or 11) to 12 leads.

    The function first extracts the four lines from the image. As
    the four lines have nonegligible width, we construct two lists:
    - tops = y coordinates of the topmost black pixels in the lines
    - bottoms = y coordinates of the topmost white pixels below the lines
    Either list is a list of 4 aarays of shape (image_width, )

    Parameters:
    ima: 3-channel BGR image with height 1652 and width ≈2200.
    markers: 17 markers as list of size-2 integer arrays (row, column)
    n_timesteps: number of samples required per lead (dict)

    Returns:
    preds: dict with 12 time series
    """
    # Crop the image and convert to black and white
    # We use only the red channel (channel 2) so that the red gridlines disappear
    # False = black, True = white
    # The text at the top of the image is discarded.
    crop_top = 400
    ima = ima[crop_top:, :, 2] > 160

    # Denoise single and double black pixels
    iima = ima.astype(np.uint8)
    ima = (iima[:-2, :-2] + iima[:-2, 1:-1] + iima[:-2, 2:]
           + iima[1:-1, :-2] + iima[1:-1, 1:-1] + iima[1:-1, 2:]
           + iima[2:, :-2] + iima[2:, 1:-1] + iima[2:, 2:]) >= 7

    # Plot the denoised black-and-white image
    if verbose:
        plt.figure(figsize=(6, 4))
        plt.imshow(ima)
        plt.title('Denoised black-and-white')
        # plt.savefig('ima.png')
        plt.show()

    # Find the four lines
    tops, bottoms = [], []
    for i in range(4):
        top, bottom = find_line_by_topdown_sweep(ima)
        tops.append(top)
        bottoms.append(bottom)

    # Transform to global coordinates
    tops = [t + crop_top for t in tops]
    bottoms = [b + crop_top for b in bottoms]

    # Extract the twelve leads from the four lines
    # (as the first part of II is duplicated, we extract it twice
    # and take the average)
    n_timesteps['II-subset'] = n_timesteps['I']
    preds = {}
    for i, lead in enumerate(LEADS + ['II-subset']):
        pred = get_lead_from_top_bottom(tops, bottoms, lead, n_timesteps[lead], markers)
        preds[lead] = pred

    preds['II'][:len(preds['II-subset'])] = (preds['II'][:len(preds['II-subset'])] + preds['II-subset']) / 2
    del preds['II-subset']

    # Apply Einthoven's law
    apply_einthoven(preds)
    return preds

def apply_einthoven(preds):
    """Apply Einthoven's law to improve the predictions.

    The three equalities are
    I + III - II = 0
    aVR + aVL + aVF = 0
    2 * aVR - 2 * aVF + 3 * II = 0

    Parameters:
    pred: dict of time series, will be updated
    """
    residual = preds['I'] + preds['III'] - preds['II'][:len(preds['III'])]
    correction = residual / 3
    preds['I'] -= correction
    preds['III'] -= correction
    preds['II'][:len(preds['III'])] += correction

    residual = preds['aVR'] + preds['aVL'] + preds['aVF']
    correction = residual / 3
    preds['aVR'] -= correction
    preds['aVL'] -= correction
    preds['aVF'] -= correction

    residual = 2 * preds['aVR'] - 2 * preds['aVF'] + 3 * preds['II'][len(preds['I']):len(preds['I'])+len(preds['aVR'])]
    correction = residual / 17
    preds['aVR'] -= 2 * correction
    preds['aVF'] += 2 * correction
    preds['II'][len(preds['I']):len(preds['I'])+len(preds['aVR'])] -= 3 * correction
    
def validate_algorithm(train, image_types):
    """타입별 convert 선택으로 유연성 강화. convert_func은 기본값으로 scanned사용."""
    snr_list = []
    index_list = []
    is_first_ecg = True
    for idx, row in train.iterrows():
        labels = pd.read_csv(f"/kaggle/input/physionet-ecg-image-digitization/train/{row.id}/{row.id}.csv")
        png_paths = sorted(glob(f"/kaggle/input/physionet-ecg-image-digitization/train/{row.id}/{row.id}-*.png"))

        # n_timesteps 계산
        n_timesteps = {lead: (~labels[lead].isna()).sum() for lead in LEADS}

        for path in png_paths:
            img_type = int(path[-8:-4])   # 파일명에서 id를 제외한 숫자를 사용하기 위함
            
            if img_type in image_types:
                ima = cv2.imread(path)

                # 마커 찾기
                markers = mf.find_markers(ima, plot=is_first_ecg, title=f'Type {img_type} with Markers')

                # 타입별 convert 선택 
                if img_type in [5, 6, 9, 10]:
                    preds = convert_mobile(ima, markers, n_timesteps, verbose=is_first_ecg)
                else :
                    preds = convert_scanned_color(ima, markers, n_timesteps, verbose=is_first_ecg)

                if preds is None:
                    print(f"No predictions for {row.id}-{img_type}, skipping")
                    snr_list.append(0)
                    index_list.append([idx, img_type])
                    continue

                # Evaluate the signal-to-noise ratio, plot y_true vs. y_pred
                if is_first_ecg:
                    _, axs = plt.subplots(6, 2, figsize=(12, 18))
                    
                sum_signal = 0
                sum_noise = 0
                for i, lead in enumerate(LEADS):
                    label = labels[lead]
                    label = label[~ label.isna()]
                    pred = preds[lead]

                    aligned_pred = align_signals(label, pred, int(row.fs * MAX_TIME_SHIFT))
                    p_signal, p_noise = compute_power(label, aligned_pred)
                    sum_signal += p_signal
                    sum_noise += p_noise

                    if is_first_ecg:
                        ax = axs.T.ravel()[i]
                        ax.set_title(lead)
                        ax.plot(label.values, label='y_true')
                        ax.plot(pred, label='y_pred')
                        ax.set_xlabel('timestep')
                        ax.set_ylabel('mV')
                        ax.legend()
                if is_first_ecg:
                    plt.tight_layout()
                    plt.suptitle('y_true vs. y_pred', y=1.01)
                    plt.show()

                snr = compute_snr(sum_signal, sum_noise)
                print(f"{idx=:4d} id={row.id:10d} {img_type=:2d} SNR: {snr:5.2f}")
                snr_list.append(snr)
                index_list.append([idx, img_type])

                if is_first_ecg:
                    print('\n')
            else:
                snr_list.append(1)
                index_list.append([idx, img_type])
        is_first_ecg = False

    snr = np.array(snr_list).mean()
    val_score = max(float(10 * np.log10(snr)), -PERFECT_SCORE)
    print(f"# Average SNR: {snr:.2f} {val_score=:.2f}")
    snr_df = pd.DataFrame(index_list, columns=['idx', 'type'])
    snr_df['snr'] = snr_list
    snr_df.to_csv('~snr.csv', index=False)

validate_algorithm(train.iloc[100:110], image_types=[1,3,4,5,6,9,10,11,12])

def is_color_image(ima):
    """ Test if a 3-channel image has colors. """
    return ima.std(axis=2).mean() != 0

submission_data = []
old_id = None
leads = None
for idx, row in test.iterrows():
    if row.id != old_id:
        path = f"/kaggle/input/physionet-ecg-image-digitization/test/{row.id}.png"
        ima = cv2.imread(path)
        shape = ima.shape if ima is not None else (0, 0, 0)
        good_shape = shape[0] == SCAN_HEIGHT  # scanned images have 1652 rows

        preds = None
        if ima is not None:
            markers = mf.find_markers(ima)
            n_timesteps = {lead: row.fs * 10 if lead=='II' else row.fs * 10 //4 for lead in LEADS}

            if good_shape and is_color_image(ima):
                preds = convert_sacnned_color(ima, markers, n_timesteps, verbose=False)
            else:
                preds = convert_mobile(ima, markers, n_timesteps, verbose=False)

            if preds is None:
                print(f"Fallback to mean for {row.id}")

        old_id = row.id

    if row.lead == 'II':
        assert row.number_of_rows == row.fs * 10
    else:
        assert row.number_of_rows == row.fs * 10 //4

    if preds is not None:
        pred = preds[row.lead]
    else:
        pred = mean_dict[row.lead].mean(axis=0)
        pred = np.interp(np.linspace(0, 1, row.number_of_rows),
                         np.linspace(0, 1, len(pred)), pred)
    assert len(pred) == row.number_of_rows

    for timestep in range(row.number_of_rows):
        signal_id = f"{row.id}_{timestep}_{row.lead}"
        submission_data.append({
            'id': signal_id,
            'value': pred[timestep]
        })

submission_df = pd.DataFrame(submission_data)
print(f"Length: {len(submission_df)}")
submission_df.to_csv('submission.csv', index=False)
!head submission.csv
