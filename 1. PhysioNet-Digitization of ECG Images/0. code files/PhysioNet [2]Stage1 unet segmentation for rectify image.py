# HENGCK23 : https://www.kaggle.com/code/hengck23/2-4-stage1-unet-segmentation-for-rectify-image/notebook
# Editted in Kaggle notebook 
# input dataset : hengck23-rectification-net-demo
#              ├─  00002500.checkpoint.pth(57.4 MB)
#              └─  last.checkpoint.pth(153.86 MB)
#              <> model.py
#              <> post_process.py
#######################################################################
#    model.py
#######################################################################
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import timm
from timm.models.convnext import *

#from config import *


########################################################################################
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



class UpSampleDeconv(nn.Module):
    def __init__(self, in_ch, mid_ch):
        super().__init__()
        self.up1 = nn.ConvTranspose2d(in_ch, mid_ch, kernel_size=2, stride=2)  # s/4 -> s/2
        self.blk = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, 3, padding=1),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
        )
        #self.up2 = nn.ConvTranspose2d(mid_ch, mid_ch, kernel_size=2, stride=2)  # s/2 -> s/1

    def forward(self, x):
        x = self.up1(x)
        x = self.blk(x)
        #x = self.up2(x)
        return x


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

def smoothness_loss(BM):
    """
    BM: (B, 2, H, W)
        BM[:,0] = x displacement (or x_src)
        BM[:,1] = y displacement (or y_src)
    Returns scalar smoothness loss
    """
    Bx = BM[:, 0:1, :, :]  # (B,1,H,W)
    By = BM[:, 1:2, :, :]  # (B,1,H,W)

    # Finite differences (forward differences)
    dx_Bx = Bx[:, :, :, 1:] - Bx[:, :, :, :-1]
    dy_Bx = Bx[:, :, 1:, :] - Bx[:, :, :-1, :]
    dx_By = By[:, :, :, 1:] - By[:, :, :, :-1]
    dy_By = By[:, :, 1:, :] - By[:, :, :-1, :]

    # Pad to keep same size (optional)
    dx_Bx = F.pad(dx_Bx, (0,1,0,0))
    dy_Bx = F.pad(dy_Bx, (0,0,0,1))
    dx_By = F.pad(dx_By, (0,1,0,0))
    dy_By = F.pad(dy_By, (0,0,0,1))

    L_smooth = (
        torch.mean(torch.abs(dx_Bx)) +
        torch.mean(torch.abs(dy_Bx)) +
        torch.mean(torch.abs(dx_By)) +
        torch.mean(torch.abs(dy_By))
    ) / 4.0

    return L_smooth

class Net(nn.Module):
	def __init__(self, pretrained=True, cfg=None):
		super(Net, self).__init__()
		self.output_type = ['infer', 'loss']
		self.register_buffer('D', torch.tensor(0))
		self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
		self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

		arch = 'convnext_tiny.fb_in22k' #'convnext_tiny_in22k'
		#arch = 'convnext_small.fb_in22k'
		#arch = 'convnext_base.fb_in22k'
		# seresnext26d_32x4d

		encoder_dim = {
			'convnext_tiny_in22k': [96, 192, 384, 768],
			'convnext_tiny.fb_in22k': [96, 192, 384, 768],
			'convnext_small.fb_in22k': [96, 192, 384, 768], #96, 192, 384, 768
			'convnext_base.fb_in22k': [128, 256, 512, 1024], #96, 192, 384, 768
			'resnet50d': [64, 256, 512, 1024, 2048, ],
		}[arch]
		decoder_dim = [512, 256, 128, 64]

		self.stem0 = nn.Sequential(
			nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
			nn.BatchNorm2d(32),
			nn.ReLU(inplace=True),
			nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
			nn.BatchNorm2d(32),
			nn.ReLU(inplace=True),
		)

		self.upby2 = UpSampleDeconv(decoder_dim[-1],decoder_dim[-1])

		self.encoder = timm.create_model(
			model_name=arch, pretrained=pretrained, in_chans=3, num_classes=0, global_pool=''
		)

		self.decoder = MyUnetDecoder(
			in_channel=encoder_dim[-1],
			skip_channel=encoder_dim[:-1][::-1]+[0],
			out_channel=decoder_dim,
			scale = [2,2,2,2]
		)
		#self.lead      = nn.Conv2d(decoder_dim[-1], NUM_LEAD + 1, kernel_size=1)  #softmax
		#self.marker    = nn.Conv2d(decoder_dim[-1], NUM_MARKER + 1, kernel_size=1)  #softmax
		self.gpoint = nn.Conv2d(decoder_dim[-1], 1, kernel_size=1) #yx: sigmoid
		self.ghline = nn.Conv2d(decoder_dim[-1], 1, kernel_size=1) #yx: sigmoid
		self.gvline = nn.Conv2d(decoder_dim[-1], 1, kernel_size=1) #yx: sigmoid


	# todo image level grade ???

	def forward(self, batch):
		device = self.D.device
		image = batch['image'].to(device)

		B, _3_, H, W = image.shape

		x = image.float() / 255
		x = (x - self.mean) / self.std

		# ---------------------------------------

		e = self.encoder
		encode = encode_with_convnext(e, x)

		#[print(f'encode_{i}', e.shape) for i,e in enumerate(encode)]

		last, decode = self.decoder(
			feature=encode[-1], skip=encode[:-1][::-1]+[None]
		)
		last = self.upby2(last)

		#last = F.interpolate(last, scale_factor=2, mode='bilinear', align_corners=False)
		#[print(f'decode_{i}', e.shape) for i,e in enumerate(decode)]
		#print('last', last.shape)


		#lead     = self.lead(last)
		#marker   = self.marker(last)
		gpoint = self.gpoint(last)
		ghline = self.ghline(last)
		gvline = self.gvline(last)


		output = {}
		if 'loss' in self.output_type:
			#gridpoint_truth = (batch['gridpoint'].to(device) > 0.5).float()
			#m = (batch['gridmask'].to(device) > 0.5)
			output['gpoint_loss'] = F.binary_cross_entropy_with_logits(
				gpoint, (batch['gpoint'].to(device) > 0.5).float())
			output['ghline_loss'] = F.binary_cross_entropy_with_logits(
				ghline, (batch['ghline'].to(device) > 0.5).float())
			output['gvline_loss'] = F.binary_cross_entropy_with_logits(
				gvline, (batch['gvline'].to(device) > 0.5).float())
			output['grid_loss'] = 2*output['gpoint_loss']+output['ghline_loss']+output['gvline_loss']

		# ----
			#output['signal_loss'] = F.mse_loss(signal, batch['signal'].to(device).float()) #snr
		#todo masked loss ... (invalid point)


		if 'infer' in self.output_type:
			output['gpoint'] = torch.sigmoid(gpoint)
			output['ghline'] = torch.sigmoid(ghline)
			output['gvline'] = torch.sigmoid(gvline)

		return output

#todo: should i use 3x3 conv feature at zero scale? add another encode feature?


def run_check_net():
	H, W = 320, 320
	batch_size = 4

	batch = {
		'image': torch.from_numpy(np.random.randint(0, 256, (batch_size, 3, H, W))).byte(),
		'gpoint': torch.from_numpy(np.random.uniform(0,1, (batch_size, 1, H, W))).float(),
		'ghline': torch.from_numpy(np.random.uniform(0,1, (batch_size, 1, H, W))).float(),
		'gvline': torch.from_numpy(np.random.uniform(0,1, (batch_size, 1, H, W))).float(),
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

#######################################################################
#    post_process.py
#######################################################################
import cv2
import cc3d
import numpy as np
import pandas as pd

from scipy.interpolate import griddata

import torch
import torch.nn.functional as F

import matplotlib.pyplot as plt
import matplotlib
# matplotlib.use('TkAgg')

##############################################################################
def ROUND(x):
	if isinstance(x, list):
		return [int(round(xx)) for xx in x]
	else:
		return int(round(x))

def RESIZE(image, resize=0.1):
	return cv2.resize(image, None, fx=resize, fy=resize, interpolation=cv2.INTER_AREA)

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

##############################################################################
#visualisation
CLUT = np.zeros((256, 1, 3), dtype=np.uint8)
pattern = np.array([
	[255, 0, 0],  # Red
	[0, 255, 0],  # Green
	[0, 0, 255],  # Blue
	[0, 255, 255],
	[255, 0, 255],
	[255, 255, 0],
], dtype=np.uint8)
pattern = np.tile(pattern, (255 // len(pattern) + 1, 1))[:255]  # (256,3)
CLUT[1:] = pattern.reshape(255, 1, 3)  # cv2.COLORMAP_JET



def color_line(g, cmap='repeat'):

	#default
	lut = cv2.COLORMAP_JET

	if cmap == 'repeat':
		zeros = g==0
		g = (g.astype(np.int32) - 1) % 5 + 1
		g = g.astype(np.uint8)
		g[zeros] =0
		lut = CLUT
	if cmap == 'red':
		lut = np.zeros((256, 1, 3), dtype=np.uint8)
		red = (1/(g.max()-g.min()) *254).astype(np.uint8)
		lut[1:, 0, 0] = red
	if cmap == 'green':
		lut = np.zeros((256, 1, 3), dtype=np.uint8)
		green = (1/(g.max()-g.min()) *254).astype(np.uint8)
		lut[1:, 0, 1] = green
	if cmap == 'blue':
		lut = np.zeros((256, 1, 3), dtype=np.uint8)
		blue = (1/(g.max()-g.min()) *254).astype(np.uint8)
		lut[1:, 0, 2] = blue

	gcolor = cv2.applyColorMap(g, lut)
	return gcolor

def draw_probability(
	probability
):
	gp, gh, gv = probability[0], probability[1], probability[2]
	_3_, H, W = probability.shape

	zeros = np.zeros((H, W), dtype=np.uint8)
	mline  = np.dstack([zeros,gh, gv])
	mpoint = np.dstack([gp,zeros, zeros])
	return mline, mpoint

##############################################################################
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

##############################################################################
def probability_to_gridpoint(probability, image=None):
	is_debug = True
	is_ok = True

	gp, gh, gv = probability[0], probability[1], probability[2]
	_3_, H, W = probability.shape

	cc = cc3d.connected_components(gp > 0.7)
	stats = cc3d.statistics(cc)
	pcenter = stats['centroids'][1:]
	print('pcenter:', len(pcenter))  # 2492

	## label horizontal lines
	hcc = np.zeros((H, W), dtype=np.uint8)
	cc = cc3d.connected_components(gh > 0.5)
	stats = cc3d.statistics(cc)
	hcenter = stats['centroids'][1:]
	print('hcenter', len(hcenter))  # 44

	argsort = np.argsort(hcenter[:, 0])
	for j, a in enumerate(argsort):
		y = hcenter[a, 0]
		hcc[cc == a + 1] = j + 1

	## label vertical lines
	vcc = np.zeros((H, W), dtype=np.uint8)
	cc = cc3d.connected_components(gv > 0.5)
	stats = cc3d.statistics(cc)
	vcenter = stats['centroids'][1:]
	print('vcenter', len(vcenter))  # 57

	argsort = np.argsort(vcenter[:, 1])
	for j, a in enumerate(argsort):
		x = vcenter[a, 1]
		vcc[cc == a + 1] = j + 1

	# if is_debug: #visualisation

	## meshing ...
	gridpoint_xy = np.zeros((44, 57, 2), np.float32)

	##--
	## filtering
	#   choose top/longest 44 horizontal lines ...
	#

	# temporary ....
	if (len(pcenter) == 2492) & (len(hcenter) == 44) & (len(vcenter) == 57):
		## gridpoint
		for y, x in pcenter:
			uy = ROUND(y)
			ux = ROUND(x)
			j = hcc[uy, ux]
			i = vcc[uy, ux]
			# print(f'({x},{y}) --> ({j},{i})')
			gridpoint_xy[j - 1, i - 1] = [x, y]
	else:
		print('cleaning method not impelemnted yet ....!')
		#return None


	return {
		'gridpoint_xy': gridpoint_xy,
		'vcc': vcc,
		'hcc': hcc,
	}


def run_check():
	pass
	image = cv2.imread('image.png', cv2.IMREAD_COLOR_RGB)
	probability = np.load('prob.npy')

	out = probability_to_gridpoint(probability, image)
	gridpoint_xy = out['gridpoint_xy']

	vcc = out['vcc']
	hcc = out['hcc']
	hcc1 = color_line(hcc, cmap='repeat')
	vcc2 = color_line(vcc, cmap='repeat')
	show_image(RESIZE(hcc1), 'hcc1', cv2.WINDOW_AUTOSIZE)
	show_image(RESIZE(vcc2), 'vcc2', cv2.WINDOW_AUTOSIZE)

	mline, mpoint = draw_probability(probability)
	show_image(RESIZE(mpoint), 'mpoint', cv2.WINDOW_AUTOSIZE)
	show_image(RESIZE(mline), 'mline', cv2.WINDOW_AUTOSIZE)

	cv2.waitKey(1)


	#---
	#todo interplote gridpoint_xy

	#non robust experimental function
	mx,my = np.meshgrid(np.arange(0, 57), np.arange(0, 44))
	coord = np.stack([mx, my], axis=-1).reshape(-1, 2)
	value = gridpoint_xy.copy()
	x0,y0 = value[0, -5]
	x1,y1 = value[4, -5]
	x2,y2 = value[4, -1]

	value[0,-1]= [x0 + x2-x1,y2 + y0-y1]
	value = value.reshape(-1, 2)
	missing = np.all(value == [0, 0], axis=1)

	interpolate_xy = griddata(coord[~missing], value[~missing], (mx,my), method='cubic')

	plt.imshow(interpolate_xy[..., 0]); #interpolate[-5:,-5:,0]
	plt.show()
	plt.imshow(interpolate_xy[..., 1]);
	plt.show()

	#-------------------------------------------------------

	rectified = rectify_image(
		image, interpolate_xy
		#gridpoint_xy
	)
	show_image(rectified, 'rectified', cv2.WINDOW_NORMAL)
	show_image(image, 'image', cv2.WINDOW_NORMAL)
	cv2.waitKey(0)

# main #################################################################
if __name__ == '__main__':
	run_check()


#######################################################################
#    main
#######################################################################
try:
    import cc3d
except:
    !pip install 'connected-components-3d'


import sys
sys.path.append('/kaggle/input/hengck23-rectification-net-demo')

import numpy as np
import pandas as pd
import cv2
import cc3d

import matplotlib.pyplot as plt
import matplotlib
from scipy.interpolate import griddata

from model import *


print('import ok!')

def encode_with_resnet(e, x):
	encode = []
	# x 256

	x = e.conv1(x)
	x = e.bn1(x)
	x = e.act1(x)
	#x = e.maxpool(x)

	x = e.layer1(x); encode.append(x)  # 128
	x = e.layer2(x); encode.append(x)  # 64
	x = e.layer3(x); encode.append(x)  # 32
	x = e.layer4(x); encode.append(x)  # 16
	return encode


class Net(nn.Module):
	def __init__(self, pretrained=False, cfg=None):
		super(Net, self).__init__()
		self.output_type = ['infer', 'loss']
		self.register_buffer('D', torch.tensor(0))
		self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
		self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

		#arch = 'convnext_tiny.fb_in22k'  
		arch = 'resnet18d.ra4_e3600_r224_in1k'

		encoder_dim = {
			'resnet18d.ra4_e3600_r224_in1k': [64, 128, 256, 512],
			'convnext_tiny_in22k': [96, 192, 384, 768],
			'convnext_tiny.fb_in22k': [96, 192, 384, 768],
			'convnext_small.fb_in22k': [96, 192, 384, 768], #96, 192, 384, 768
			'convnext_base.fb_in22k': [128, 256, 512, 1024], #96, 192, 384, 768
			'resnet50d': [64, 256, 512, 1024, 2048, ],
		}[arch]
		decoder_dim = [256, 128, 64, 32]

		#self.upby2 = UpSampleDeconv(decoder_dim[-1],decoder_dim[-1])

		self.encoder = timm.create_model(
			model_name=arch, pretrained=pretrained, in_chans=3, num_classes=0, global_pool=''
		)

		self.decoder = MyUnetDecoder(
			in_channel=encoder_dim[-1],
			skip_channel=encoder_dim[:-1][::-1]+[0],
			out_channel=decoder_dim,
			scale = [2,2,2,2]
		)
		#self.lead      = nn.Conv2d(decoder_dim[-1], NUM_LEAD + 1, kernel_size=1)  #softmax
		#self.marker    = nn.Conv2d(decoder_dim[-1], NUM_MARKER + 1, kernel_size=1)  #softmax
		self.gpoint = nn.Conv2d(decoder_dim[-1], 1, kernel_size=1) #yx: sigmoid
		self.ghline = nn.Conv2d(decoder_dim[-1], 1, kernel_size=1) #yx: sigmoid
		self.gvline = nn.Conv2d(decoder_dim[-1], 1, kernel_size=1) #yx: sigmoid


	# todo image level grade ???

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

		last, decode = self.decoder(
			feature=encode[-1], skip=encode[:-1][::-1]+[None]
		)
		#last = self.upby2(last) 
		#[print(f'decode_{i}', e.shape) for i,e in enumerate(decode)]
		#print('last', last.shape)


		#lead     = self.lead(last)
		#marker   = self.marker(last)
		gpoint = self.gpoint(last)
		ghline = self.ghline(last)
		gvline = self.gvline(last)


		output = {}
		if 'loss' in self.output_type:
		 
			output['gpoint_loss'] = F.binary_cross_entropy_with_logits(
				gpoint, (batch['gpoint'].to(device) > 0.5).float())
			output['ghline_loss'] = F.binary_cross_entropy_with_logits(
				ghline, (batch['ghline'].to(device) > 0.5).float())
			output['gvline_loss'] = F.binary_cross_entropy_with_logits(
				gvline, (batch['gvline'].to(device) > 0.5).float())
			output['grid_loss'] = 2*output['gpoint_loss']+output['ghline_loss']+output['gvline_loss']

		# ----
			#output['signal_loss'] = F.mse_loss(signal, batch['signal'].to(device).float()) #snr
		#todo masked loss ... (invalid point)


		if 'infer' in self.output_type:
			output['gpoint'] = torch.sigmoid(gpoint)
			output['ghline'] = torch.sigmoid(ghline)
			output['gvline'] = torch.sigmoid(gvline)

		return output


def run_check_net():
	H, W = 320, 320
	batch_size = 4

	batch = {
		'image': torch.from_numpy(np.random.randint(0, 256, (batch_size, 3, H, W))).byte(),
		'gpoint': torch.from_numpy(np.random.uniform(0,1, (batch_size, 1, H, W))).float(),
		'ghline': torch.from_numpy(np.random.uniform(0,1, (batch_size, 1, H, W))).float(),
		'gvline': torch.from_numpy(np.random.uniform(0,1, (batch_size, 1, H, W))).float(),
	}

	net = Net(pretrained=True)#.cuda()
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
run_check_net()


KAGGLE_DIR='/kaggle/input/physionet-ecg-image-digitization'
DEVICE = 'cuda'

image_id = '31294838'  
type_id  = '0005'  

image = cv2.imread(f'{KAGGLE_DIR}/train/{image_id}/{image_id}-{type_id}.png', cv2.IMREAD_COLOR_RGB)
H, W = image.shape[:2]
print('image:', H, W)

pH = int(H // 32) * 32 + 32
pW = int(W // 32) * 32 + 32
padded = np.pad(image, [[0, pH - H], [0, pW - W], [0, 0]], mode='constant', constant_values=0)


def run_infer_demo():
    net = Net(pretrained=False) 
    #f = torch.load(f'/kaggle/input/hengck23-rectification-net-demo/last.checkpoint.pth', map_location=lambda storage, loc: storage)
    f = torch.load(f'/kaggle/input/hengck23-rectification-net-demo/00002500.checkpoint.pth', map_location=lambda storage, loc: storage)

    state_dict = f['state_dict']
    print(net.load_state_dict(state_dict, strict=False))  # True
    net = net.to(DEVICE)
    net = net.eval()
    net.output_type = ['infer']

    prob = 0
    count = 0
    print('padded', padded.shape)
    for trial in range(4):
        print('trial', trial)
        crop = torch.from_numpy(np.ascontiguousarray(padded.transpose(2, 0, 1))).unsqueeze(0)

        # augment
        if trial == 1:
            crop = torch.flip(crop, [2]).contiguous()
        if trial == 2:
            crop = torch.flip(crop, [3]).contiguous()
        if trial == 3:
            crop = torch.flip(crop, [2, 3]).contiguous()

        batch = {
            'image': crop,
        }
        #with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        with torch.no_grad():
            output = net(batch)
        

        #print('g1', output['gridpoint'].max())
        p = torch.cat([
            output['gpoint'],output['ghline'],output['gvline']
        ],1)
        if trial == 1:
            p = torch.flip(p, [2]).contiguous()
        if trial == 2:
            p = torch.flip(p, [3]).contiguous()
        if trial == 3:
            p = torch.flip(p, [2, 3]).contiguous()

        p = p.float().data.cpu().numpy()[0]
        prob += p
        count +=1
        torch.cuda.empty_cache()
        

    prob = prob/count
    prob = prob[..., :H, :W]

    #save
    np.save(f'prob.npy', prob)
    cv2.imwrite(f'image.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

run_infer_demo()
print('infer ok!') 


from post_process import *

def probability_to_gridpoint(probability, image=None):
	is_debug = True
	is_ok = True

	gp, gh, gv = probability[0], probability[1], probability[2]
	_3_, H, W = probability.shape

	cc = cc3d.connected_components(gp > 0.7)
	stats = cc3d.statistics(cc)
	pcenter = stats['centroids'][1:]
	print('pcenter:', len(pcenter))  # 2492

	## label horizontal lines
	hcc = np.zeros((H, W), dtype=np.uint8)
	cc = cc3d.connected_components(gh > 0.5)
	cc = cc3d.dust(
        cc, threshold=1000,
        connectivity=26, in_place=False
    ) 
	stats = cc3d.statistics(cc)
	hcenter = stats['centroids'][1:]
	print('hcenter', len(hcenter))  # 44

	argsort = np.argsort(hcenter[:, 0])
	for j, a in enumerate(argsort):
		y = hcenter[a, 0]
		hcc[cc == a + 1] = j + 1

	## label vertical lines
	vcc = np.zeros((H, W), dtype=np.uint8)
	cc = cc3d.connected_components(gv > 0.5)
	cc = cc3d.dust(
        cc, threshold=1000,
        connectivity=26, in_place=False
    ) 
	stats = cc3d.statistics(cc)
	vcenter = stats['centroids'][1:]
	print('vcenter', len(vcenter))  # 57

	argsort = np.argsort(vcenter[:, 1])
	for j, a in enumerate(argsort):
		x = vcenter[a, 1]
		vcc[cc == a + 1] = j + 1
 

	## meshing ...
	gridpoint_xy = np.zeros((44, 57, 2), np.float32)

	##--
	## filtering
	#   choose top/longest 44 horizontal lines ...
 
	# temporary ....
	if (len(pcenter) == 2492) & (len(hcenter) == 44) & (len(vcenter) == 57):
		## gridpoint
		for y, x in pcenter:
			uy = ROUND(y)
			ux = ROUND(x)
			j = hcc[uy, ux]
			i = vcc[uy, ux]
			# print(f'({x},{y}) --> ({j},{i})')
			gridpoint_xy[j - 1, i - 1] = [x, y]
	else:
		print('filtering method not impelemnted yet ....!') 
		#return None


	return {
		'gridpoint_xy': gridpoint_xy,
		'vcc': vcc,
		'hcc': hcc,
	}

def draw_probability_point(probability, image):
    gp = probability[0]
    
    threshed = gp > 0.7
    cc = cc3d.connected_components(threshed)
    stats = cc3d.statistics(cc)
    centroid = stats['centroids'][1:]
    print('centroid', len(centroid)) #2492
    
    overlay1= image//3
    for y1,x1 in centroid:
    	y1 = ROUND(y1)
    	x1 = ROUND(x1)
    	cv2.circle(overlay1, (x1, y1), 10, color=[0, 255, 0], thickness=-1)
        
    return overlay1
    
######################################################################

image = cv2.imread('image.png', cv2.IMREAD_COLOR_RGB)
probability = np.load('prob.npy')

#convert from unet probability into recification grid
out = probability_to_gridpoint(probability, image)
gridpoint_xy = out['gridpoint_xy']

rectified = rectify_image(
	image, 
    gridpoint_xy
    #interpolate_xy 
)
plt.imshow(image); plt.show()
print('rectified')
plt.imshow(rectified); plt.show()
print('rectified (zoom)')
plt.imshow(rectified[-800:,:800]); plt.show()



#option: these are for visualisation only
print('unet lines probability')
mline, mpoint = draw_probability(probability) 
plt.imshow(RESIZE(mline)); plt.show()

mpoint = draw_probability_point(probability, image) 
print('unet points probability')
plt.imshow(mpoint); plt.show()



vcc = out['vcc']
hcc = out['hcc']
hcc1 = color_line(hcc, cmap='repeat')
vcc2 = color_line(vcc, cmap='repeat')
print('clustered horizontal lines using connected component analysis cca')
plt.imshow(RESIZE(hcc1)); plt.show()
print('clustered vertical lines using connected component analysis cca')
plt.imshow(RESIZE(vcc2)); plt.show()

##  ================================
# 