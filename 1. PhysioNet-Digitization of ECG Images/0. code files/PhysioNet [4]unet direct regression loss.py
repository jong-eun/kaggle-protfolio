# HENGCK23 : https://www.kaggle.com/code/hengck23/4-4-placeholder-unet-direct-regression-loss
# Editted in Kaggle notebook 
# input dataset : /kaggle/input/kaggle-physionet-hengck-demo-00
#                 checkpoint.pth, config.py, datatset.py, model.py, kaggle_metric.py

## config.py 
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

########################################################

## dataset.py 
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


# main 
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
 
 #################################################################################
 # model.py
 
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

# main  
if __name__ == '__main__':
	run_check_net()
##############################################################################
