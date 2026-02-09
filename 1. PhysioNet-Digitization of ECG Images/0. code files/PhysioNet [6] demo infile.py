### Henck23 demo submission input file
###  sample_list.py
#non upright for first 600 image_id in csv
ERROR_ID=[
	'11842146',
	'88853795',
	'144746082',
	'216148309',
	'225208096',
	'295786280',
	'304464693',
	'391670689',
	'404268013',
	'514629128',
	'542384223',
	'587785667',
	'622992199',
	'644745427',
	'695772213',
	'702673935',
	'108599929',
	'309723963',
	'1142668792',
	'1651876816',
	'783542896',
	'786384302',
	'987816877',
	'1006427285',
	'1063816858',
	'1086830824',
	'1151562032',
	'1177153463',
	'1411350094',
	'1436234058',
	'1445349505',
	'1449491391',
	'1531629157',
	'1739475663',
	'1883137811',
	'1886812982',
	'1922265034',
	'1962423499',
	'1972793559',
	'1998779717',
	'2006667321',
	'2013781946',
	'2042290760',
	'2141644780',
	'2191758832',
	'2222328050',
	'2469265231',
	'2543132824',
	'2546276044',
	'2577369712',
	'2589114748',
	'2628830113',
	'2649950499',
	'2695654196',
	'2727522926',
	'2770658095',
	'2844084479',
	'2958306479',
	'3153824105',
	'2179729742',
	'2179729742',
	'2289894144',
	'2334335621',
	'3183930880',

#ver100 ---11 nov
'1732081043',
'1818829830',
#ver101 ---12 nov
'322270944', #rotate
'1617515072', #shift
]


############################################################################
# stage0_common.py
############################################################################
import torch
import cv2
import numpy as np
import cc3d
import os

from stage0_model import Net as Stage0Net
from timeit import default_timer as timer

# Helper 
class dotdict(dict):
	__setattr__ = dict.__setitem__
	__delattr__ = dict.__delitem__

	def __getattr__(self, name):
		try:
			return self[name]
		except KeyError:
			raise AttributeError(name)

def time_to_str(t, mode='min'):
	if mode=='min':
		t  = int(t/60)
		hr = t//60
		min = t%60
		return '%2d hr %02d min'%(hr,min)

	elif mode=='sec':
		t   = int(t)
		min = t//60
		sec = t%60
		return '%2d min %02d sec'%(min,sec)

	else:
		raise NotImplementedError

def ROUND(x):
	if isinstance(x, list):
		return [int(round(xx)) for xx in x]
	else:
		return int(round(x))

# ===========================================
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
print('THIS_DIR:', THIS_DIR)

HEIGHT, WIDTH = 1152, 1440
LEAD_NAME_TO_LABEL = {
	'None': 0,
	'I': 1,
	'aVR': 2,
	'V1': 3,
	'V4': 4,
	'II': 5,
	'aVL': 6,
	'V2': 7,
	'V5': 8,
	'III': 9,
	'aVF': 10,
	'V3': 11,
	'V6': 12,
	'II-rhythm': 13,
}
LABEL_TO_LEAD_NAME = {
	v: k for k, v in LEAD_NAME_TO_LABEL.items()
}

MLUT = np.zeros((256, 1, 3), dtype=np.uint8)
MLUT[1, 0] = MLUT[5, 0] = MLUT[9, 0] = [255, 255, 255]
MLUT[2, 0] = MLUT[6, 0] = MLUT[10, 0] = [0, 255, 255]
MLUT[3, 0] = MLUT[7, 0] = MLUT[11, 0] = [255, 255, 0]
MLUT[4, 0] = MLUT[8, 0] = MLUT[12, 0] = [255, 0, 255]
MLUT[13, 0] = [255, 255, 255]

# visualisation 
def show_image(
		image,
		name='image',
		mode=cv2.WINDOW_AUTOSIZE,  # WINDOW_NORMAL
		resize=None
):
	cv2.namedWindow(name, mode)
	if image.ndim == 3:
		cv2.imshow(name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
	if image.ndim == 2:
		cv2.imshow(name, image)
	if resize is not None:
		H, W = image.shape[:2]
		cv2.resizeWindow(name, int(resize * W), int(resize * H))


# more
def draw_results_stage0(rotated,keypoint):
	overlay = rotated // 2
	for x, y, label, leadname, match in keypoint:
		x = ROUND(x)
		y = ROUND(y)
		color = tuple(map(int, MLUT[label, 0]))

		if match:
			cv2.circle(overlay, (x, y), 10, color, -1)
			cv2.putText(
				overlay,
				text=leadname,  # text string
				org=(x, y),  # bottom-left corner (x, y)
				fontFace=cv2.FONT_HERSHEY_SIMPLEX,  # font type
				fontScale=2,  # text size
				color=(255, 255, 255),  # text color (B, G, R)
				thickness=2,  # line thickness
				lineType=cv2.LINE_AA  # anti-aliased line
			)
		else:
			cv2.circle(overlay, (x, y), 10, color, 2)
	return overlay

# reference
gridpoint0001_xy = np.load(f'{THIS_DIR}/640106434-0001.gridpoint_xy.npy')
def make_ref_point():
	h0001, w0001 = 1700, 2200
	# lead name
	ref_pt = []
	for j, i in [
		[19, 3],
		[26, 3],
		[33, 3],
	]:
		# x, y = gridpoint0001_xy[j, i];
		# ref_pt.append([x, y])  # cv2.circle(marker, (x, y), MTHICKNESS, color,   -1)
		x, y = gridpoint0001_xy[j, i + 13];
		ref_pt.append([x, y])  # cv2.circle(marker, (x, y), MTHICKNESS, color+1, -1)
		x, y = gridpoint0001_xy[j, i + 25];
		ref_pt.append([x, y])  # cv2.circle(marker, (x, y), MTHICKNESS, color+2, -1)
		x, y = gridpoint0001_xy[j, i + 38];
		ref_pt.append([x, y])  # cv2.circle(marker, (x, y), MTHICKNESS, color+3, -1)

	ref_pt = np.array(ref_pt, np.float32)
	scale = 1280 / w0001
	ref_pt = ref_pt * [[scale, scale]]
	shift = (1440 - 1280) / 2
	ref_pt = ref_pt + [[shift, shift]] + [[-6, +10]]
	return ref_pt

REF_PT9 = make_ref_point()
print('REF_PT:', REF_PT9.shape)


def normalise_image(image, pt9, ref_pt9=REF_PT9):
	pt9 = np.array(pt9, np.float32)
	homo, match = cv2.findHomography(pt9, ref_pt9, method=cv2.RANSAC)
	aligned = cv2.warpPerspective(image, homo, (WIDTH, HEIGHT))
	match = match.reshape(-1)
	return aligned, homo, match

def load_net(net, checkpoint_file):
	f = torch.load(checkpoint_file, map_location=lambda storage, loc: storage)
	state_dict = f['state_dict']
	print(net.load_state_dict(state_dict, strict=False))

	net.eval()
	net.output_type = ['infer']
	return net


def image_to_batch(image):
	H, W = image.shape[:2]
	scale = WIDTH / W

	simage = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
	sH, sW = simage.shape[:2]
	pH = int(sH // 32) * 32 + 32
	pW = int(sW // 32) * 32 + 32
	padded = np.pad(simage, [[0, pH - sH], [0, pW - sW], [0, 0]], mode='constant', constant_values=0)

	image0 = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))).unsqueeze(0)
	batch = {
		'image': [image0],
		'tta': [0]
	}

	for tta in [1, 2, 3]:  # range(1): 1,2,3
		if tta == 1:
			image1 = torch.flip(image0, [2]).contiguous()
		if tta == 2:
			image1 = torch.flip(image0, [3]).contiguous()
		if tta == 3:
			image1 = torch.flip(image0, [2, 3]).contiguous()
		batch['image'].append(image1)
		batch['tta'].append(tta)

	batch['image'] = torch.cat(batch['image'])
	batch['scale'] = scale
	batch['sW'] = sW
	batch['sH'] = sH
	batch['W'] = W
	batch['H'] = H
	return batch


def marker_to_keypoint(image, orientation, marker, scale):
	orientation = orientation.data.cpu().numpy().reshape(-1)
	marker = marker.permute(0, 2, 3, 1).float().data.cpu().numpy()[0]

	k = orientation.argmax()
	# print('orientation', orientation, k)
	if k != 0:
		#print('** unrotated **')
		if k <= 3:
			k = -k
		else:
			print(f'k={k}rotation unknown????')

	marker = np.rot90(marker, k, axes=(0, 1))
	keypoint = []
	thresh = marker.argmax(-1)
	for label in [2, 3, 4, 6, 7, 8, 10, 11, 12]:
		cc = cc3d.connected_components(thresh == label)
		stats = cc3d.statistics(cc)
		center = stats['centroids'][1:]
		area = stats['voxel_counts'][1:]
		argsort = np.argsort(area)[::-1]
		center = center[argsort]
		area = area[argsort]

		#default (missing point)
		center = np.append(center, [[0,0]], axis=0)
		area   = np.append(area, [1], axis=0)

		# choose top 1 only
		for (y, x), a in zip(center[:1], area[:1]):
			leadname = LABEL_TO_LEAD_NAME[label]
			x, y = x / scale, y / scale
			keypoint.append([
				x, y, label, leadname
			])
	return keypoint, k


def output_to_predict(image, batch, output):
	marker = 0
	orientation = 0

	num_tta = len(batch['tta'])
	sH, sW = batch['sH'], batch['sW']
	scale = batch['scale']

	for b in range(num_tta):
		tta = batch['tta'][b]

		mk = output['marker'][[b]]
		on = output['orientation'][b]

		if tta == 1:
			mk = torch.flip(mk, [2]).contiguous()
			on = on[[4, 5, 6, 7, 0, 1, 2, 3]]
		elif tta == 2:
			mk = torch.flip(mk, [3]).contiguous()
			on = on[[6, 7, 4, 5, 2, 3, 0, 1]]
		elif tta == 3:
			mk = torch.flip(mk, [2, 3]).contiguous()
			on = on[[2, 3, 0, 1, 6, 7, 4, 5, ]]
		else:
			pass

		orientation += on
		marker += mk[..., :sH, :sW]

	marker = marker / num_tta
	orientation = orientation / num_tta
	keypoint, k = marker_to_keypoint(image, orientation, marker, scale)
	rotated = np.ascontiguousarray(np.rot90(image, k, axes=(0, 1)))
	return rotated, keypoint,

def normalise_by_homography(image, keypoint):
	#[ k[-1] for k in keypoint]
	pt9 = [[ k[0],k[1]] for k in keypoint]
	normalised, homo, match = normalise_image(image, pt9)
	for i in range(len(keypoint)):
		keypoint[i].append(match[i])
	return normalised, keypoint, homo

############################################################################
# stage0_model.py
############################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import timm
from timm.models.resnet import *
#from timm.models.convnext import *

# unet decoder
class MyDecoderBlock(nn.Module):
	def __init__(
			self,
			in_channel,
			skip_channel,
			out_channel,
			scale=2,
	):
		super().__init__()
		self.scale=scale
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
		x = F.interpolate(x, scale_factor=self.scale, mode='nearest')#, align_corners=False) #nearest bilinear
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
			scale=[2,2,2,2]
	):
		super().__init__()
		self.center = nn.Identity()

		i_channel = [in_channel, ] + out_channel[:-1]
		s_channel = skip_channel
		o_channel = out_channel
		block = [
			MyDecoderBlock(i, s, o, sc)
			for i, s, o, sc in zip(i_channel, s_channel, o_channel, scale)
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

#---------------------------------------------------
def encode_with_convnext(e, x):
	encode = []# x 256

	x = e.stem(x)  # 64
	x = e.stages[0](x); encode.append(x)  # 64
	x = e.stages[1](x); encode.append(x)  # 32
	x = e.stages[2](x); encode.append(x)  # 16
	x = e.stages[3](x); encode.append(x)  # 8
	return encode

def encode_with_resnet(e, x):
	encode = []# x 256

	x = e.conv1(x)
	x = e.bn1(x)
	x = e.act1(x)
	#x = e.maxpool(x)

	x = e.layer1(x); encode.append(x)  # 128
	x = e.layer2(x); encode.append(x)  # 64
	x = e.layer3(x); encode.append(x)  # 32
	x = e.layer4(x); encode.append(x)  # 16
	return encode

def F_cross_entropy(logits, truth, ignore_index=255):
	truth = truth.long()
	mask = truth != ignore_index
	if mask.sum() == 0:
		print('all pixels are ignored in bce !!!')
		return logits.sum() * 0

	#class_weights = torch.tensor([1.0, 10.0], device=logits.device)

	ce_loss= F.cross_entropy(
	logits, truth, ignore_index=ignore_index)
	return ce_loss


class Net(nn.Module):
	def __init__(self, pretrained=True, cfg=None):
		super(Net, self).__init__()
		self.output_type = ['infer', 'loss']
		self.register_buffer('D', torch.tensor(0))
		self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
		self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

		#arch = 'convnext_tiny.fb_in22k'  # 'convnext_small.fb_in22k'
		# arch = 'resnet34.a3_in1k'
		arch = 'resnet18d.ra4_e3600_r224_in1k'

		encoder_dim = {
			'resnet18d.ra4_e3600_r224_in1k': [64, 128, 256, 512],
			'resnet34.a3_in1k': [64, 128, 256, 512],
			'convnext_tiny_in22k': [96, 192, 384, 768],
			'convnext_tiny.fb_in22k': [96, 192, 384, 768],
			'convnext_small.fb_in22k': [96, 192, 384, 768], #96, 192, 384, 768
			'convnext_base.fb_in22k': [128, 256, 512, 1024], #96, 192, 384, 768
			'resnet50d': [64, 256, 512, 1024, 2048, ],
		}[arch]
		decoder_dim = [256, 128, 64, 32]

		self.encoder = timm.create_model(
			model_name=arch, pretrained=pretrained, in_chans=3, num_classes=0, global_pool=''
		)
		self.decoder = MyUnetDecoder(
			in_channel=encoder_dim[-1],
			skip_channel=encoder_dim[:-1][::-1]+[0],
			out_channel=decoder_dim,
			scale = [2,2,2,2]
		)
		self.marker = nn.Conv2d(decoder_dim[-1], 13 + 1, kernel_size=1)  # lead name text
		self.orientation = nn.Linear(encoder_dim[-1], 8)

	def forward(self, batch):
		device = self.D.device
		image = batch['image'].to(device)

		B, _3_, H, W = image.shape
		x = image.float() / 255
		x = (x - self.mean) / self.std

		# ---------------------------------------
		e = self.encoder
		encode = encode_with_resnet(e, x)
		pooled = F.adaptive_avg_pool2d(encode[-1],1).reshape(B,-1)
		#[print(f'encode_{i}', e.shape) for i,e in enumerate(encode)]

		last, decode = self.decoder(
			feature=encode[-1], skip=encode[:-1][::-1]+[None]
		)
		#[print(f'decode_{i}', e.shape) for i,e in enumerate(decode)]
		#print('last', last.shape)

		marker = self.marker(last)
		orientation = self.orientation(pooled)

		output = {}
		if 'loss' in self.output_type:
			output['marker_loss'] = F_cross_entropy(
				marker, batch['marker'].to(device))
			output['orientation_loss'] = F_cross_entropy(
				orientation, batch['orientation'].to(device))

		# ----
		if 'infer' in self.output_type:
			output['marker'] = torch.softmax(marker,1)
			output['orientation'] = torch.softmax(orientation,1)

		return output



def run_check_net():
	H, W = 960, 1280
	batch_size = 4

	batch = {
		'image' : torch.from_numpy(np.random.randint(0, 256, (batch_size, 3, H, W))).byte(),
		'marker': torch.from_numpy(np.random.choice(3, (batch_size, H, W))).byte(),
		'orientation': torch.from_numpy(np.random.choice(5, (batch_size))).byte(),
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
   
if __name__ == '__main__':
	run_check_net()
 
############################################################################
# stage1_common.py
############################################################################
import torch
import cv2
import numpy as np
import cc3d
import os

from stage1_model import Net as Stage1Net
from timeit import default_timer as timer

from scipy.interpolate import griddata
import torch
import torch.nn.functional as F

#helper
class dotdict(dict):
	__setattr__ = dict.__setitem__
	__delattr__ = dict.__delitem__

	def __getattr__(self, name):
		try:
			return self[name]
		except KeyError:
			raise AttributeError(name)

def time_to_str(t, mode='min'):
	if mode=='min':
		t  = int(t/60)
		hr = t//60
		min = t%60
		return '%2d hr %02d min'%(hr,min)

	elif mode=='sec':
		t   = int(t)
		min = t//60
		sec = t%60
		return '%2d min %02d sec'%(min,sec)

	else:
		raise NotImplementedError

def ROUND(x):
	if isinstance(x, list):
		return [int(round(xx)) for xx in x]
	else:
		return int(round(x))

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
print(THIS_DIR)

HEIGHT, WIDTH = 1152, 1440
LEAD_NAME_TO_LABEL = {
	'None': 0,
	'I': 1,
	'aVR': 2,
	'V1': 3,
	'V4': 4,
	'II': 5,
	'aVL': 6,
	'V2': 7,
	'V5': 8,
	'III': 9,
	'aVF': 10,
	'V3': 11,
	'V6': 12,
	'II-rhythm': 13,
}
LABEL_TO_LEAD_NAME = {
	v: k for k, v in LEAD_NAME_TO_LABEL.items()
}

GLUT = np.zeros((256, 1, 3), dtype=np.uint8)
pattern = np.array([
	[255, 255, 0],
	[255, 0, 255],
	[0, 255, 255],
	[255, 255, 255],
	[255, 0, 0],  # Red
	[0, 255, 0],  # Green
	[0, 0, 255],  # Blue
], dtype=np.uint8)
pattern = np.tile(pattern, (255 // len(pattern) + 1, 1))[:255]  # (256,3)
GLUT[1:] = pattern.reshape(255, 1, 3)
# cv2.applyColorMap(marker, cv2.COLORMAP_JET)

MLUT = np.zeros((256, 1, 3), dtype=np.uint8)
MLUT[1, 0] = MLUT[5, 0] = MLUT[9, 0] = [255, 255, 255]
MLUT[2, 0] = MLUT[6, 0] = MLUT[10, 0] = [0, 255, 255]
MLUT[3, 0] = MLUT[7, 0] = MLUT[11, 0] = [255, 255, 0]
MLUT[4, 0] = MLUT[8, 0] = MLUT[12, 0] = [255, 0, 255]
MLUT[13, 0] = [255, 255, 255]

#visualisation

def show_image(
	image,
	name='image',
	mode=cv2.WINDOW_AUTOSIZE,  # WINDOW_NORMAL
	resize=None
):
	cv2.namedWindow(name, mode)
	if image.ndim == 3:
		cv2.imshow(name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
	if image.ndim == 2:
		cv2.imshow(name, image)
	if resize is not None:
		H, W = image.shape[:2]
		cv2.resizeWindow(name, int(resize * W), int(resize * H))
  
#more visualisation
def draw_keypoint(image, gridpoint_xy):
	gridpoint_xy = np.round(gridpoint_xy).astype(np.int32)

	label=1
	for j, i in [
		[19, 3],
		[26, 3],
		[33, 3],
	]:
		color = [255,255,255]
		x, y = gridpoint_xy[j, i];
		cv2.circle(image, (x, y), 5, color,   2)
		cv2.putText(
			image,
			text=LABEL_TO_LEAD_NAME[label],  # text string
			org=(x, y),  # bottom-left corner (x, y)
			fontFace=cv2.FONT_HERSHEY_SIMPLEX,  # font type
			fontScale=1,  # text size
			color=(255, 255, 255),  # text color (B, G, R)
			thickness=2,  # line thickness
			lineType=cv2.LINE_AA  # anti-aliased line
		)
		label +=1

		x, y = gridpoint_xy[j, i + 13];
		cv2.circle(image, (x, y), 5, color,   2)
		cv2.putText(
			image,
			text=LABEL_TO_LEAD_NAME[label],  # text string
			org=(x, y),  # bottom-left corner (x, y)
			fontFace=cv2.FONT_HERSHEY_SIMPLEX,  # font type
			fontScale=1,  # text size
			color=(255, 255, 255),  # text color (B, G, R)
			thickness=2,  # line thickness
			lineType=cv2.LINE_AA  # anti-aliased line
		)
		label +=1

		x, y = gridpoint_xy[j, i + 25];
		cv2.circle(image, (x, y), 5, color,   2)
		cv2.putText(
			image,
			text=LABEL_TO_LEAD_NAME[label],  # text string
			org=(x, y),  # bottom-left corner (x, y)
			fontFace=cv2.FONT_HERSHEY_SIMPLEX,  # font type
			fontScale=1,  # text size
			color=(255, 255, 255),  # text color (B, G, R)
			thickness=2,  # line thickness
			lineType=cv2.LINE_AA  # anti-aliased line
		)
		label +=1

		x, y = gridpoint_xy[j, i + 38];
		cv2.circle(image, (x, y), 5, color,   2)
		cv2.putText(
			image,
			text=LABEL_TO_LEAD_NAME[label],  # text string
			org=(x, y),  # bottom-left corner (x, y)
			fontFace=cv2.FONT_HERSHEY_SIMPLEX,  # font type
			fontScale=1,  # text size
			color=(255, 255, 255),  # text color (B, G, R)
			thickness=2,  # line thickness
			lineType=cv2.LINE_AA  # anti-aliased line
		)
		label +=1



def draw_mapping(image, gridpoint_xy):
	overlay = image.copy() // 2
	for x, y in gridpoint_xy.reshape(-1, 2):
		# print(x, y)
		y = ROUND(y)
		x = ROUND(x)
		if (x == 0) | (y == 0): continue
		cv2.circle(overlay, (x, y), 2, [0, 255, 0], -1)
	draw_keypoint(overlay, gridpoint_xy)
	return overlay


def draw_results_stage1(more):
	gvfiltered = more['ghfiltered']
	ghfiltered = more['gvfiltered']
	ghfiltered = cv2.applyColorMap(ghfiltered, GLUT)
	gvfiltered = cv2.applyColorMap(gvfiltered, GLUT)
	return ghfiltered, gvfiltered



def load_net(net, checkpoint_file):
	f = torch.load(checkpoint_file, map_location=lambda storage, loc: storage)
	state_dict = f['state_dict']
	print(net.load_state_dict(state_dict, strict=False))

	net.eval()
	net.output_type = ['infer']
	return net

#rectify
def rectify_image(
	image, gridpoint_xy
):
	H, W = 1700, 2200 #reference size (output size)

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

def interpolate_mapping(gridpoint_xy):
	mx, my = np.meshgrid(np.arange(0, 57), np.arange(0, 44))
	coord = np.stack([mx, my], axis=-1).reshape(-1, 2)
	value = gridpoint_xy.copy()
	value = value.reshape(-1, 2)
	missing = np.all(value == [0, 0], axis=1)
	interpolate_xy = griddata(coord[~missing], value[~missing], (mx, my), method='cubic')
	interpolate_xy[np.isnan(interpolate_xy)] = 0
	return interpolate_xy

## line processing
def segment_to_endpoints_fitline(mask):
	"""
	mask: uint8 binary image (0/255 or 0/1). Non-zero = the segment.
	returns: ((x1, y1), (x2, y2)) as ints, or None if too few pixels.
	"""
	# collect foreground pixels
	ys, xs = np.nonzero(mask)
	if xs.size < 2:
		return None

	pts = np.column_stack([xs, ys]).astype(np.float32)  # (N,2) as (x,y)

	# Optional: subsample for speed if huge
	if pts.shape[0] > 20000:
		idx = np.random.choice(pts.shape[0], 20000, replace=False)
		pts = pts[idx]

	# Fit an infinite line: returns direction (vx,vy) and a point on the line (x0,y0)
	vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01).flatten()

	# Unit direction
	u = np.array([vx, vy], dtype=np.float32)
	u /= (np.linalg.norm(u) + 1e-12)

	p0 = np.array([x0, y0], dtype=np.float32)

	# Project all points onto the line to find extremal parameters
	t = ((pts - p0) @ u)  # (N,)
	t_min, t_max = t.min(), t.max()

	pA = p0 + t_min * u
	pB = p0 + t_max * u

	# Round to integer pixel coords
	return int(round(pA[0])), int(round(pA[1])), int(round(pB[0])), int(round(pB[1]))


def line_params(x1, y1, x2, y2):
	theta = np.arctan2(y2 - y1, x2 - x1)
	nx, ny = -np.sin(theta), np.cos(theta)
	rho = x1 * nx + y1 * ny
	return theta, rho, (nx, ny)


def compare_segment(seg1, seg2, angle_thr=np.deg2rad(3), rho_thr=10, gap_thr=15):
	"""
	seg1 = main
	seg = (x1, y1, x2, y2)
	thresholds in pixels & radians.
	Returns: score in [0,1] or bool
	"""
	x11, y11, x12, y12 = seg1
	x21, y21, x22, y22 = seg2

	theta1, ρ1, n1 = line_params(x11, y11, x12, y12)
	theta2, ρ2, n2 = line_params(x21, y21, x22, y22)

	dtheta = np.abs((theta1 - theta2 + np.pi / 2) % np.pi - np.pi / 2)  # wrapped diff
	dρ = abs(ρ1 - ρ2)

	#if dtheta > angle_thr or dρ > rho_thr:
	#	pass
	# return 0.0  # clearly different lines

	# project segment endpoints onto the unit direction of seg1
	u = np.array([np.cos(theta1), np.sin(theta1)])
	p1 = np.dot([x11, y11], u)
	p2 = np.dot([x12, y12], u)
	q1 = np.dot([x21, y21], u)
	q2 = np.dot([x22, y22], u)

	# compute overlap/gap along the direction
	# min_gap = max(0, max(p1, p2, q1, q2) - min(p1, p2, q1, q2) - (abs(p2 - p1) + abs(q2 - q1)))
	#score = np.exp(-dth eta * 20) * np.exp(-dρ * 0.1) * np.exp(-min_gap / gap_thr)
	dxy = np.min([
		np.abs(x11-x21) + np.abs(y11-y21),
		np.abs(x11-x22) + np.abs(y11-y22),
		np.abs(x12-x21) + np.abs(y12-y21),
		np.abs(x12-x22) + np.abs(y12-y22),
	])

	dtheta = dtheta/np.pi *180
	return dtheta, dρ, dxy  # score


def canonical_order(x1, y1, x2, y2):
	# enforce increasing projection along main direction
	if (x2 < x1) or (x2 == x1 and y2 < y1):
		x1, y1, x2, y2 = x2, y2, x1, y1
	return x1, y1, x2, y2


def canonical_y_order(x1, y1, x2, y2):
	# enforce increasing projection along main direction
	if (y2 < y1):
		x1, y1, x2, y2 = x2, y2, x1, y1
	return x1, y1, x2, y2

def canonical_x_order(x1, y1, x2, y2):
	# enforce increasing projection along main direction
	if (x2 < x1):
		x1, y1, x2, y2 = x2, y2, x1, y1
	return x1, y1, x2, y2

def output_to_predict(image, batch, output):
	marker = output['marker'][0]
	gridpoint = output['gridpoint'][0, 0]
	gridhline = output['gridhline'][0]
	gridvline = output['gridvline'][0]

	marker = marker.argmax(0).byte().data.cpu().numpy()
	gridpoint = gridpoint.float().data.cpu().numpy()
	gridhline = gridhline.float().data.cpu().numpy()
	gridvline = gridvline.float().data.cpu().numpy()

	gridline  = np.stack([1 - gridhline[0], 1 - gridvline[0]])
	gridvline = gridvline.argmax(0).astype(np.uint8)
	gridhline = gridhline.argmax(0).astype(np.uint8)


	# =========================================================
	# point
	cc = cc3d.connected_components(gridpoint > 0.5)
	stats = cc3d.statistics(cc)
	point_yx = stats['centroids'][1:]
	##print('point_yx:', len(point_yx))

	point_yx = np.round(point_yx).astype(np.int32)
	#overlay = image.copy() // 2
	#overlay[point_yx[:, 0], point_yx[:, 1]] = [0, 255, 0]

	# =========================================================
	# vline

	# get main segment
	gvfiltered = np.zeros_like(gridvline)
	cc = cc3d.connected_components(gridvline != 0)
	num_line = cc.max()
	for l in range(1, num_line + 1):
		t = (cc == l)
		bincount = np.bincount(gridvline[t])
		c = bincount.argmax()
		gvfiltered[t] = c

	# link to main segment
	gvreject = np.zeros_like(gridvline)
	for l in range(1, num_line + 1):
		cc = cc3d.connected_components(gvfiltered == l)
		if cc.max() > 1:
			# check if fp or discontinous
			num = cc.max() + 1  # num segment
			stats = cc3d.statistics(cc)
			area = stats['voxel_counts'][1:]
			label = np.arange(1, num)
			assert (len(area) == len(label))

			argsort = np.argsort(area)[::-1]
			area = area[argsort]
			label = label[argsort]

			# main_segment
			if area[0] < 7: continue
			main_segment = segment_to_endpoints_fitline(cc == label[0])
			main_segment = canonical_y_order(*main_segment)

			for j in range(1, len(label)):
				if area[j] < 7: continue

				# mask = cc == label[j]
				segment = segment_to_endpoints_fitline(cc == label[j])
				segment = canonical_y_order(*segment)
				ang_dis, ori_dis, seg_dis = compare_segment(main_segment, segment)

				# todo: refine tis afterward.
				# correct method: if distance is short, just compare distance
				# elase, comaore angle and origin dis

				if ori_dis > 5:
					gvreject[cc == label[j]] = 255
				else:
					# print('accept')
					gvfiltered[cc == label[j]] = l
	vcc = gvfiltered.copy()

	# =========================================================
	# hline
	#get main segment
	ghfiltered = np.zeros_like(gridhline)
	cc = cc3d.connected_components(gridhline != 0)
	num_line = cc.max()
	for l in range(1, num_line + 1):
		t = (cc == l)
		bincount = np.bincount(gridhline[t])
		c = bincount.argmax()
		ghfiltered[t] = c

	# link to main segment
	ghreject = np.zeros_like(gridhline)
	for l in range(1, num_line + 1):
		cc = cc3d.connected_components(ghfiltered == l)
		if cc.max() > 1:
			num = cc.max()+1 #num segment
			stats = cc3d.statistics(cc)
			area = stats['voxel_counts'][1:]
			label = np.arange(1, num)
			assert (len(area) == len(label))

			argsort = np.argsort(area)[::-1]
			area = area[argsort]
			label = label[argsort]

			# main_segment
			if area[0] < 7: continue
			main_segment = segment_to_endpoints_fitline(cc == label[0])
			main_segment = canonical_x_order(*main_segment)

			for j in range(1,len(label)):
				if area[j] <7: continue

				segment = segment_to_endpoints_fitline(cc == label[j])
				segment = canonical_x_order(*segment)
				ang_dis, ori_dis, seg_dis = compare_segment(main_segment, segment)

				if ori_dis > 5:
					ghreject[cc == label[j]] = 255
				else:
					# print('accept')
					ghfiltered[cc == label[j]] = l

	hcc = ghfiltered.copy()
	# =========================================================
	# mapping
	gridpoint_xy = np.zeros((44, 57, 2), np.float32)
	for y, x in point_yx:
		uy = ROUND(y)
		ux = ROUND(x)
		j = hcc[uy, ux]
		i = vcc[uy, ux]
		if (j == 0) | (i == 0): continue
		# print(f'({x},{y}) --> ({j},{i})')
		gridpoint_xy[j - 1, i - 1] = [x, y]

	gridpoint_xy = interpolate_mapping(gridpoint_xy)
	more={ #additional results for debug
		'ghfiltered':ghfiltered,
		'gvfiltered':gvfiltered,
	}
	return gridpoint_xy, more

	pass

############################################################################
# stage1_model.py
############################################################################
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import timm
from timm.models.resnet import *

#from timm.models.convnext import *
#from config import *

# unet decoder
class MyDecoderBlock(nn.Module):
	def __init__(
			self,
			in_channel,
			skip_channel,
			out_channel,
			scale=2,
	):
		super().__init__()
		self.scale=scale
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
		x = F.interpolate(x, scale_factor=self.scale, mode='nearest')#, align_corners=False) #nearest bilinear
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
			scale=[2,2,2,2]
	):
		super().__init__()
		self.center = nn.Identity()

		i_channel = [in_channel, ] + out_channel[:-1]
		s_channel = skip_channel
		o_channel = out_channel
		block = [
			MyDecoderBlock(i, s, o, sc)
			for i, s, o, sc in zip(i_channel, s_channel, o_channel, scale)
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

#---------------------------------------------------
def encode_with_convnext(e, x):
	encode = []# x 256

	x = e.stem(x)  # 64
	x = e.stages[0](x); encode.append(x)  # 64
	x = e.stages[1](x); encode.append(x)  # 32
	x = e.stages[2](x); encode.append(x)  # 16
	x = e.stages[3](x); encode.append(x)  # 8
	return encode

def encode_with_resnet(e, x):
	encode = []# x 256

	x = e.conv1(x)
	x = e.bn1(x)
	x = e.act1(x)
	#x = e.maxpool(x)

	x = e.layer1(x); encode.append(x)  # 128
	x = e.layer2(x); encode.append(x)  # 64
	x = e.layer3(x); encode.append(x)  # 32
	x = e.layer4(x); encode.append(x)  # 16
	return encode

def F_binary_cross_entropy_with_logits(logit, truth, pos_weight=None):
	#support for ignore pixel

	mask = truth >= 0 #negative pixel are ignored
	if mask.sum() == 0:
		print('all pixels are ignored in bce !!!')
		return logit.sum() * 0 # differentiable zero

	bce_loss = F.binary_cross_entropy_with_logits(
		logit, (truth > 0.5).float(),
		pos_weight =pos_weight, reduction='none'
	)
	bce_loss =(bce_loss*mask).sum()/mask.sum()

	return bce_loss

def F_cross_entropy(logits, truth, ignore_index=255):
	truth = truth.long()
	mask = truth != ignore_index
	if mask.sum() == 0:
		print('all pixels are ignored in bce !!!')
		return logits.sum() * 0

	ce_loss= F.cross_entropy(
		logits, truth, ignore_index=ignore_index)
	return ce_loss

class Net(nn.Module):
	def __init__(self, pretrained=True, cfg=None):
		super(Net, self).__init__()
		self.output_type = ['infer', 'loss']
		self.register_buffer('D', torch.tensor(0))
		self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
		self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

		#arch = 'convnext_tiny.fb_in22k'  # 'convnext_small.fb_in22k'
		# arch = 'resnet18d.ra4_e3600_r224_in1k'
		arch = 'resnet34.a3_in1k'

		encoder_dim = {
			'resnet18d.ra4_e3600_r224_in1k': [64, 128, 256, 512],
			'resnet34.a3_in1k': [64, 128, 256, 512],
			'convnext_tiny_in22k': [96, 192, 384, 768],
			'convnext_tiny.fb_in22k': [96, 192, 384, 768],
			'convnext_small.fb_in22k': [96, 192, 384, 768], #96, 192, 384, 768
			'convnext_base.fb_in22k': [128, 256, 512, 1024], #96, 192, 384, 768
			'resnet50d': [64, 256, 512, 1024, 2048, ],
		}[arch]
		decoder_dim = [256, 128, 64, 32]

		self.encoder = timm.create_model(
			model_name=arch, pretrained=pretrained, in_chans=3, num_classes=0, global_pool=''
		)

		self.decoder = MyUnetDecoder(
			in_channel=encoder_dim[-1],
			skip_channel=encoder_dim[:-1][::-1]+[0],
			out_channel=decoder_dim,
			scale = [2,2,2,2]
		)
		self.gridpoint  = nn.Conv2d(decoder_dim[-1], 1, kernel_size=1) #point, sigmoid
		self.gridhline  = nn.Conv2d(decoder_dim[-1], 44+1, kernel_size=1) #hline, vline
		self.gridvline  = nn.Conv2d(decoder_dim[-1], 57+1, kernel_size=1) #hline, vline
		self.marker = nn.Conv2d(decoder_dim[-1], 13+1, kernel_size=1)  #softmax

	def forward(self, batch):
		device = self.D.device
		image = batch['image'].to(device)

		B, _3_, H, W = image.shape
		x = image.float() / 255
		x = (x - self.mean) / self.std

		# ---------------------------------------
		e = self.encoder
		encode = encode_with_resnet(e, x)
		#[print(f'encode_{i}', e.shape) for i,e in enumerate(encode)]
		#pooled = F.adaptive_avg_pool2d(encode[-1],1).reshape(B,-1)

		last, decode = self.decoder(
			feature=encode[-1], skip=encode[:-1][::-1]+[None]
		)
		#[print(f'decode_{i}', e.shape) for i,e in enumerate(decode)]
		#print('last', last.shape)

		marker = self.marker(last)
		gridpoint = self.gridpoint(last)
		gridhline = self.gridhline(last)
		gridvline = self.gridvline(last)


		output = {}
		if 'loss' in self.output_type:
			output['marker_loss'] = F_cross_entropy(
				marker, batch['marker'].to(device))

			output['gridpoint_loss'] = F_binary_cross_entropy_with_logits(
				gridpoint, batch['gridpoint'].to(device),
				pos_weight=torch.tensor([10]).to(device)#.reshape(3,1,1)
			)
			output['gridhline_loss'] = F_cross_entropy(
				gridhline, batch['gridhline'].to(device))
			output['gridvline_loss'] = F_cross_entropy(
				gridvline, batch['gridvline'].to(device))
			output['grid_loss'] = 2*output['gridpoint_loss']+output['gridhline_loss']+output['gridvline_loss']


		# ----
		if 'infer' in self.output_type:
			output['marker'] = torch.softmax(marker,1)
			output['gridpoint'] = torch.sigmoid(gridpoint)
			output['gridhline'] = torch.softmax(gridhline,1)
			output['gridvline'] = torch.softmax(gridvline,1)

		return output



def run_check_net():
	H, W = 1152, 1440
	batch_size = 4

	batch = {
		'image' : torch.from_numpy(np.random.randint(0, 256, (batch_size, 3, H, W))).byte(),
		'gridpoint': torch.from_numpy(np.random.uniform(0,1, (batch_size, 1, H, W))).float(),
		'gridhline': torch.from_numpy(np.random.choice(45, (batch_size, H, W))).byte(),
		'gridvline': torch.from_numpy(np.random.choice(58, (batch_size, H, W))).byte(),
		'marker': torch.from_numpy(np.random.choice(14, (batch_size, H, W))).byte(),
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

############################################################################
# stage2_common.py
############################################################################
import torch
import torch.nn.functional as F

import cv2
import numpy as np
import os
import pandas as pd

# helper
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
print(THIS_DIR)

# visualisation

def show_image(
		image,
		name='image',
		mode=cv2.WINDOW_AUTOSIZE,  # WINDOW_NORMAL
		resize=None
):
	cv2.namedWindow(name, mode)
	if image.ndim == 3:
		cv2.imshow(name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
	if image.ndim == 2:
		cv2.imshow(name, image)
	if resize is not None:
		H, W = image.shape[:2]
		cv2.resizeWindow(name, int(resize * W), int(resize * H))


# more
def draw_lead_pixel(image, pixel):
	overlay = image // 2
	overlay = 255 - (255 - overlay) * (1 - pixel[0][..., np.newaxis] * [[[1, 0, 0]]])
	overlay = 255 - (255 - overlay) * (1 - pixel[1][..., np.newaxis] * [[[0, 1, 0]]])
	overlay = 255 - (255 - overlay) * (1 - pixel[2][..., np.newaxis] * [[[0, 0, 1]]])
	overlay = 255 - (255 - overlay) * (1 - pixel[3][..., np.newaxis] * [[[1, 1, 0]]])
	overlay = overlay.astype(np.uint8)
	return overlay

def load_net(net, checkpoint_file):
	f = torch.load(checkpoint_file, map_location=lambda storage, loc: storage)
	state_dict = f['state_dict']
	print(net.load_state_dict(state_dict, strict=False))

	net.eval()
	net.output_type = ['infer']
	return net


# series processing---------------------------------------
def np_snr(
	predict, truth
):
	eps = 1e-7
	signal = (truth ** 2).sum()
	noise = ((predict - truth) ** 2).sum()
	snr = signal / (noise + eps)
	snr_db = 10 * np.log10(snr + eps)
	snr_loss = -snr_db.mean()
	return snr_loss


def split_to_lead(series, split_length):
	LEAD = [
		'I', 'aVR', 'V1', 'V4',
		'II', 'aVL', 'V2', 'V5',
		'III', 'aVF', 'V3', 'V6',
	]
	index= np.cumsum(split_length)[:-1]

	lead = {}
	for i in range(3):
		split= np.split(series[i], index)
		for (k, s) in zip(LEAD[i], split):
			lead[k]=s
	lead['II-rhythm'] = series[3]
	return lead


def pixel_to_series(pixel, zero_mv, length):
	_, H, W = pixel.shape
	assert (H == 1696)

	series = []
	for j in [0, 1, 2, 3]:
		# j=0
		# p = pixel[j]
		p = pixel[j]

		# find max (upper envolope)
		amax = p.argmax(0)
		amin = H - 1 - p[::-1].argmax(0)  # crop H=1696
		mask = amax >= zero_mv[j]

		s1 = mask * amax + (1 - mask) * amin
		s  = amax

		# find missing
		miss = ((p > 0.1).sum(0) == 0)  # * 100 + zero_mv[j]
		s[miss] = zero_mv[j]
		series.append(s)
	series = np.stack(series).astype(np.float32)

	if length is not None:
		if length!=W:
			series = torch.from_numpy(series).unsqueeze(1)
			series = F.interpolate(series, size=length, mode='linear', align_corners=False)
			series = series.squeeze(1).data.cpu().numpy()

	return series

def filter_series_by_limits(
	series,
	limits=[
		[-2,2,], [-2,2,], [-4,4,],[-4,4,],
	]
):
	_, L = series.shape
	series[3] = np.clip(series[3], -1, 1) #'II-rhythm'
	for j in [0,1,2]:
		for i in range(4):
			i0=i*(L//4)
			i1=(i+1)*(L//4)
			series[j:i0:i1] = np.clip(series[j:i0:i1], *limits[i])

	return series

def read_truth_series(sample_id,KAGGLE_DIR):
	image_id = sample_id.split('-')[0]
	truth_df = pd.read_csv(f'{KAGGLE_DIR}/train/{image_id}/{image_id}.csv')
	truth_df['II-rhythm'] = truth_df['II']
	truth_df.loc[truth_df['I'].isna(), 'II'] = np.nan
	truth_df.fillna(0, inplace=True)

	series0 = (truth_df['I'] + truth_df['aVR'] + truth_df['V1'] + truth_df['V4']).values
	series1 = (truth_df['II'] + truth_df['aVL'] + truth_df['V2'] + truth_df['V5']).values
	series2 = (truth_df['III'] + truth_df['aVF'] + truth_df['V3'] + truth_df['V6']).values
	series3 = (truth_df['II-rhythm']).values
	truth_df['series0']=series0
	truth_df['series1']=series1
	truth_df['series2']=series2
	truth_df['series3']=series3
	return truth_df

############################################################################
# stage2_model.py
############################################################################

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import timm
# from timm.models.convnext import *
from timm.models.resnet import *

import matplotlib.pyplot as plt
import matplotlib
# matplotlib.use('TkAgg')

# from config import *

# unet decoder

class MyCoordDecoderBlock(nn.Module):
	def __init__(
			self,
			in_channel,
			skip_channel,
			out_channel,
			scale=2,
	):
		super().__init__()
		self.scale = scale
		self.conv1 = nn.Sequential(
			nn.Conv2d(in_channel + skip_channel+2, out_channel, kernel_size=3, padding=1, bias=False),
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
		x = F.interpolate(x, scale_factor=self.scale, mode='nearest')  # , align_corners=False) #nearest bilinear
		if skip is not None:
			x = torch.cat([x, skip], dim=1)
			x = self.attention1(x)

		#------------
		b, c, h, w = x.shape
		coordx, coordy = torch.meshgrid(
			torch.linspace(-2, 2, w, dtype=x.dtype, device=x.device),
			torch.linspace(-2, 2, h, dtype=x.dtype, device=x.device),
			indexing='xy'
		)
		coordxy = torch.stack([coordx, coordy], dim=1).reshape(1,2,h,w).repeat(b,1,1,1)
		x = torch.cat([x, coordxy], dim=1)
		#------------

		x = self.conv1(x)
		x = self.conv2(x)
		x = self.attention2(x)
		return x


class MyCoordUnetDecoder(nn.Module):
	def __init__(
			self,
			in_channel,
			skip_channel,
			out_channel,
			scale=[2, 2, 2, 2]
	):
		super().__init__()
		self.center = nn.Identity()

		i_channel = [in_channel, ] + out_channel[:-1]
		s_channel = skip_channel
		o_channel = out_channel
		block = [
			MyCoordDecoderBlock(i, s, o, sc)
			for i, s, o, sc in zip(i_channel, s_channel, o_channel, scale)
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


class UpSampleDeconv(nn.Module):
	def __init__(self, in_ch, mid_ch):
		super().__init__()
		self.up1 = nn.ConvTranspose2d(in_ch, mid_ch, kernel_size=2, stride=2)  # s/4 -> s/2
		self.blk = nn.Sequential(
			nn.Conv2d(mid_ch, mid_ch, 3, padding=1),
			nn.BatchNorm2d(mid_ch),
			nn.ReLU(inplace=True),
		)
		# self.up2 = nn.ConvTranspose2d(mid_ch, mid_ch, kernel_size=2, stride=2)  # s/2 -> s/1

	def forward(self, x):
		x = self.up1(x)
		x = self.blk(x)
		# x = self.up2(x)
		return x


def encode_with_convnext(e, x):
	# x 256
	encode = []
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


def encode_with_resnet(e, x):
	# x 256

	encode = []
	x = e.conv1(x)
	x = e.bn1(x)
	x = e.act1(x)
	# x = e.maxpool(x)
	x = e.layer1(x);
	encode.append(x)  # 128
	x = e.layer2(x);
	encode.append(x)  # 64
	x = e.layer3(x);
	encode.append(x)  # 32
	x = e.layer4(x);
	encode.append(x)  # 16
	return encode


#####################################################
'''
usage:
- one ECG image has 13 lead signal series 
- input image 1x3xHxW
- truth series CxL (C=13)
- truth pixel 1xCxHxW (C=13)
- truth series mask CxL (C=13) (we have missing values from ecg machine)
- truth pixel mask 1xCxHxW (C=13)

coord = torch.arange(H)
y0 = torch.tensor([13 y0 values)] #zero mv line
pixel_to_mV = 1/(2*39.348837209302324)  


probability = UNET(rectified ECG image)  #softmax per pixel for 13+1 class, 1 is for background
#probability is 1x(C+1)xHxW

msel_loss, snr_loss = regression_loss(
	probability, coord, truth_series, truth_series_mask,
	y0,  
	pixel_to_mV
)
js_loss = regularize_loss(probability, truth_pixel, truth_pixel_mask)

'''


# direct regression loss from mask probability
def normalize_prob(x, dim=2, eps=1e-8):
	# Ensure proper distributions that sum to 1 along `dim`
	s = x.sum(dim=dim, keepdim=True)
	return x / (s + eps)


def js_divergence(p, q, dim=-1, eps=1e-8):
	"""
	p, q: probability tensors (already normalized along `dim`)
	Returns JS divergence reduced over `dim` (keeps other dims).
	"""
	m = 0.5 * (p + q)
	kl_pm = (p * (torch.log(p + eps) - torch.log(m + eps))).sum(dim=dim)
	kl_qm = (q * (torch.log(q + eps) - torch.log(m + eps))).sum(dim=dim)
	return 0.5 * (kl_pm + kl_qm)


# Jensen-Shannon divergence
def regularize_loss(probability, truth):
	EPS = 1e-6

	B, C, H, W = probability.shape

	p = normalize_prob(probability, dim=2, eps=EPS)
	q = normalize_prob(truth, dim=2, eps=EPS)
	js = js_divergence(p, q, dim=2, eps=EPS)  # B,C,W summed over `dim`

	#valid = mask.any(dim=2).to(js.dtype)  # (B,C,W)
	#js_loss = (js * valid).sum() / (valid.sum() + EPS)
	js_loss = js.mean()
	return js_loss


# ---------------------------------------------------------



def F_snr(
	predict, truth
):
	eps = 1e-7
	signal = (truth ** 2).sum()
	noise = ((predict - truth) ** 2).sum()
	snr = signal / (noise + eps)
	snr_db = 10 * torch.log10(snr + eps)
	snr_loss = -snr_db.mean()
	return snr_loss

# Right now SNR is per-sample scalar; good for a metric but not a loss.
# total_loss = msel_loss + 0.01 * snr_loss


def prob_to_series(p, L=None):
	# p: (B,1,H,W)  ->  mu_y: (B,1,W) in pixel units [0..H-1]
	B, _, H, W = p.shape
	y = torch.linspace(0, H - 1, H, device=p.device).view(1, 1, H, 1)
	s = (p * y).sum(dim=2, keepdim=True)  # (B,1,1,W)
	series = s.squeeze(2)  # (B,1,W)
	if L is not None:
		series = F.interpolate(series, size=L, mode='linear', align_corners=False)

	return series


def prob_to_series_by_max(p, L=None):
	B, _, H, W = p.shape
	series = p.argmax(dim=2, keepdim=False)
	if L is not None:
		series = F.interpolate(series.float(), size=L, mode='linear', align_corners=False)
	return series

def prob_to_series_by_max1(p, L=None):
	B, _, H, W = p.shape
	#series = p.argmax(dim=2, keepdim=False)
	p = p**5
	y = torch.linspace(0, H - 1, H, device=p.device).view(1, 1, H, 1)
	series = (p * y).sum(dim=2, keepdim=False)/ (p).sum(dim=2, keepdim=False) # (B,1,1,W)

	if L is not None:
		series = F.interpolate(series.float(), size=L, mode='linear', align_corners=False)
	return series

###############################################################################3
NUM_LEAD = 13

#
class Net(nn.Module):
	def __init__(self,pretrained=True):
		super(Net, self).__init__()
		self.max_shift_px = 3

		self.output_type = ['infer', 'loss']
		self.register_buffer('D', torch.tensor(0))
		self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
		self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

		# arch = 'convnext_tiny.fb_in22k' #
		# arch = 'convnext_small.fb_in22k'
		#arch = 'resnet10t.c3_in1k'
		# arch = 'resnet18d.ra4_e3600_r224_in1k'
		arch = 'resnet34.a3_in1k'

		encoder_dim = {
			'resnet18d.ra4_e3600_r224_in1k': [64, 128, 256, 512],
			'resnet10t.c3_in1k': [64, 128, 256, 512],
			'resnet34.a3_in1k': [64, 128, 256, 512],
			'convnext_tiny_in22k': [96, 192, 384, 768],
			'convnext_tiny.fb_in22k': [96, 192, 384, 768],
			'convnext_small.fb_in22k': [96, 192, 384, 768],  # 96, 192, 384, 768
			'convnext_base.fb_in22k': [128, 256, 512, 1024],  # 96, 192, 384, 768
			'resnet50d': [64, 256, 512, 1024, 2048, ],
		}[arch]
		decoder_dim = [256, 128, 64, 32]
		# self.upby2 = UpSampleDeconv(decoder_dim[-1],decoder_dim[-1])

		self.encoder = timm.create_model(
			model_name=arch, pretrained=pretrained, in_chans=3, num_classes=0, global_pool=''
		)

		self.decoder = MyCoordUnetDecoder(
			in_channel=encoder_dim[-1],
			skip_channel=encoder_dim[:-1][::-1] + [0],
			out_channel=decoder_dim,
			scale=[2, 2, 2, 2]
		)
		self.pixel = nn.Conv2d(decoder_dim[-1]+1, 4, 1)

	# self.dc_pluse = nn.Conv2d(decoder_dim[-1], NUM_MARKER + 1, kernel_size=1)  #softmax

	# todo image level grade ???

	def forward(self, batch, L=None):
		device = self.D.device
		# if 'loss' in self.output_type:
		# 	L = batch['series'].shape[-1]

		image = batch['image'].to(device)
		B, _3_, H, W = image.shape
		x = image.float() / 255
		x = (x - self.mean) / self.std

		coordy = torch.arange(H, device=device).reshape(1, 1, H, 1).repeat(B, 1, 1, W)
		coordx = torch.arange(W, device=device).reshape(1, 1, 1, W).repeat(B, 1, H, 1)
		coordy = coordy/(H-1)*2-1
		coordx = coordy/(W-1)*2-1

		# unet ------------------------------------
		e = self.encoder
		encode = encode_with_resnet(e, x)
		last, decode = self.decoder(
			feature=encode[-1], skip=encode[:-1][::-1] + [None]
		)

		# head
		B,_,h,w = last.shape
		last = torch.cat([last, coordy], dim=1)

		pixel = self.pixel(last)
		# p = (6.0 * pixel).softmax(dim=2)
		# p = p.clamp_min(1e-12).pow(2.0);
		# prob = p / (p.sum(dim=2, keepdim=True) + 1e-12)
		#p = batch['pixel'].to(device)  +0*p



		#series = prob_to_series(prob, L)
		output = {}
		if 'loss' in self.output_type:
			# output['pixel_loss'] = regularize_loss(
			# 	prob,
			# 	truth=batch['pixel'].to(device),
			# )
			# output['pixel_loss']=F.cross_entropy(
			# 	pixel.squeeze(1),
			# 	batch['pixel'].to(device).max(2)[1].squeeze(1),
			# )
			output['pixel_loss'] = F.binary_cross_entropy_with_logits(
				pixel,
				batch['pixel'].to(device),
				pos_weight=torch.tensor([10]).to(device),
			)
			#---
			# output['mse_loss'] = F.mse_loss(
			# 	series, batch['series'].to(device)
			# )
			# output['snr_loss'] = F_snr(
			# 	series, batch['series'].to(device)
			# )

		if 'infer' in self.output_type:
			output['pixel'  ] = torch.sigmoid(pixel)


		return output


# todo: should i use 3x3 conv feature at zero scale? add another encode feature?


def run_check_net():
	H, W = 320, 320
	batch_size = 4


	batch = { #dummy data
		'image':  torch.from_numpy(np.random.randint(0, 256, (batch_size, 3, H, W))).byte(),
		'pixel':  torch.from_numpy(np.random.choice(13 + 1, (batch_size, 4, H, W))).float(),
	}


	net = Net(pretrained=True).cuda()
	# print(net)

	with torch.no_grad():
		with torch.amp.autocast('cuda'):
			output = net(batch)
	# ---

	print('batch')
	for k, v in batch.items():
		if k in ['sampling_length','pixel_to_mv']:
			print(f'{k:>32} : {v} ')
		else:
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