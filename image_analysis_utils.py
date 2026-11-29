
#exec(open(r'D:\BCF\people\amal\scripts\amal_functions.py').read())

import czifile
import tifffile
import napari
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import gaussian_filter, white_tophat, distance_transform_edt
from skimage.morphology import disk, remove_small_objects, label, binary_erosion, erosion
from skimage.feature import blob_dog, peak_local_max
from skimage.exposure import equalize_hist
from skimage.measure import regionprops
from cellpose import models
import numpy as np
import pandas as pd 
import os
from scipy.signal import convolve2d
from skimage.filters import threshold_otsu
import time
import cv2
from torch.cuda import empty_cache
from skimage.exposure import rescale_intensity

def spots2df(spots):
	df_spots = pd.DataFrame(data = spots)
	df_spots.columns = ['x','y','size']
	df_spots['x'] = df_spots['x'].values.astype('uint16')
	df_spots['y'] = df_spots['y'].values.astype('uint16')
	return(df_spots)

def spots2image(spots, shape, dot = bool):
	x = spots['x'].values.astype(int)
	y = spots['y'].values.astype(int)
	r = spots['size'].values.astype(int)
	im_spots = np.zeros(shape)
	if dot:
		im_spots[x,y] = 1
	else:
		print('hi')
		for i in range(len(x)):
			d = disk(np.floor(r[i]))
			xc,yc = np.nonzero(d)
			xc = (xc - np.floor(r[i])).astype('int16')
			yc = (yc - np.floor(r[i])).astype('int16')
			im_spots[x[i] + xc, y[i] + yc] = 1
	return(im_spots)

def filter_df(df, measurement, th):
	a = df[df[measurement].values>th]
	return(a)

def measure_spot_center(df_spots, im, measurement):
	x = df_spots['x'].values.astype(int)
	y = df_spots['y'].values.astype(int)
	df_spots[measurement] = im[x, y]
	return(df_spots)

def im_measurement2image(df_spots,measurement,shape):
	im_measurement = np.zeros(shape)
	x = df_spots['x'].values.astype(int)
	y = df_spots['y'].values.astype(int)
	im_measurement[x,y] = df_spots[measurement]
	return(im_measurement)

def mask2coords_df(mask):
	regions = regionprops(mask)
	coords = []
	lbl    = []
	for prop in regions:
		c = (prop.coords[:,0],prop.coords[:,1])
		coords.append(np.array(c).T)
		lbl.append(mask[c[0][0],c[1][0]])
	df = pd.DataFrame(data={'label':lbl,'coords':coords})
	df = df.set_index('label')
	return(df)

def generate_score_mask(coords, shape, score):
    mask_score = np.zeros(shape).astype('float32')
    for i in range(len(coords)):
        x,y = coords[i][:,0],coords[i][:,1]
        mask_score[x,y] = score[i]
    return(mask_score)

def coords2mask_df(coords,shape):
	mask = np.zeros(shape).astype('uint16')
	for i in coords.index:
		coord = coords.loc[i]	
		if type(coord) == float:
			continue
		mask[coord[:,0],coord[:,1]] = i
	return(mask)

def coords_sum(df, im, exception):
	summ = []
	for i in df.index:
		entry = df.loc[i]
		if type(entry) == float:
			summ.append(exception)
			continue
		if type(entry) == np.float64:
			summ.append(exception)
			continue
		x,y = entry[:,0], entry[:,1]
		summ.append(np.sum(im[x,y]))
	return(summ)

def coords_f(df, im, function, exception, mask = 'default'):
	if type(mask) == str:
		mask = np.ones(im.shape)
	values = []
	for i in df.index:
		entry = df.loc[i]
		if type(entry) == float:
			values.append(exception)
			continue
		if type(entry) == np.float64:
			values.append(exception)
			continue
		x,y = entry[:,0], entry[:,1]
		in_mask = mask[x,y] > 0
		x = x[in_mask]
		y = y[in_mask]
		values.append(function(im[x,y]))
	return(values)

def mask_otsu_per_cell(coords, im):
	mask = np.zeros(im.shape).astype('uint8')
	for coord in coords:
		x,y = coord[:,0],coord[:,1]
		pixels = im[x,y]
		th = threshold_otsu(pixels) / 1.2
		pixels_positive = pixels > th
		x_th,y_th = x[pixels_positive],y[pixels_positive]
		mask[x_th,y_th] = 1
	return(mask>0)

def measure_area(df_cells, im, im_spots, mask, area_name):
	df_cells['coords ' + area_name]              = mask2coords_df(mask)['coords']
	df_cells['area ' + area_name]                = coords_sum(df_cells['coords ' + area_name], np.ones(shape), 0)
	df_cells['purple sum ' + area_name]          = coords_sum(df_cells['coords ' + area_name], im, 0) 
	df_cells['purple mean ' + area_name]         = df_cells['purple sum ' + area_name]  / df_cells['area ' + area_name]
	df_cells['N spots ' + area_name]             = coords_sum(df_cells['coords ' + area_name], im_spots, 0)
	df_cells['spots purple sum' + area_name]     = coords_f(df_cells['coords ' + area_name], im, np.sum, 0, im_spots)
	df_cells['spots purple mean ' + area_name]   = coords_f(df_cells['coords ' + area_name], im, np.mean, 0, im_spots)
	df_cells['spots purple median ' + area_name] = coords_f(df_cells['coords ' + area_name], im, np.median, 0, im_spots)
	df_cells['spots purple std ' + area_name]    = coords_f(df_cells['coords ' + area_name], im, np.std, 0, im_spots)
	return(df_cells)

def drop_coords(df):
	for column in df.columns:
		if column[:6] == 'coords':
			df = df.drop(columns = {column})
	return(df)

def get_treatment(name):
	if 'SiBAG3' in name:
		treatment = 'SiBAG3'
	if 'Control' in name:
		treatment = 'Control'
	if 'MG' in name:
		treatment = 'MG123'
	if 'DMSO' in name:
		treatment = 'DMSO'
	return(treatment)
	
def group_measurements(folder, project):
	files = os.listdir(folder)
	df_all = pd.DataFrame()
	for file in files:
		df = pd.read_csv(folder + '\\' + file)
		treatment = get_treatment(file)
		df['treatment'] = treatment
		df['image'] = file[:-4]
		df_all = pd.concat([df_all, df])
	return(df_all)

def DoG(im,sigma1,sigma2):
	g1  = gaussian_filter(im.astype('float32'),sigma1)
	g2  = gaussian_filter(im.astype('float32'),sigma2)
	DoG = g2 - g1
	return(DoG)	
	
def get_bg(array):
        th1 = threshold_otsu(array)
        b = array[array<=th1]    
        th = np.mean(b)
        return(th)

def filter_blobs_by_size(size_th):
    blobs = []
    size  = []
    for blob in blobs3:
        if blob[2] > size_th:
            blobs.append(blob)
            size.append(blob[2])
    return (blobs,size)

def get_blob_intensity(im_circles,ch1_smooth):
    #average intensity in a 3x3 area around the blob
    blob_expand = im_circles
    footprint   = np.ones((5,5)).astype('uint8')
    blob_expand = binary_dilation(blob_expand,footprint)
    blob_expand = label(blob_expand)
    regions     = regionprops(blob_expand, ch1_smooth)
    blob_intensity = [region.intensity_mean for region in regions]
    coords = mask2coords(blob_expand)
    blob_intensity_score_mask = generate_score_mask(coords, ch1.shape, blob_intensity)
    return(blob_intensity, blob_intensity_score_mask)

def rescale_intensity_per_cell(mask_cyto,ch1_smooth):
	coords          = mask2coords_df(mask_cyto)['coords']
	ch1_rescaled    = np.zeros(mask_cyto.shape)
	for coord in coords:
		x,y      = coord[:,0],coord[:,1]
		cell_ch1 = ch1_smooth[x,y]
		th_otsu  = threshold_otsu(cell_ch1) * 1.3
		cell_ch1_bg_mean = np.mean(cell_ch1[cell_ch1 < th_otsu])
		cell_ch1 = (cell_ch1 - cell_ch1_bg_mean) * ((2**16-1) / np.max(cell_ch1))
		cell_ch1[cell_ch1<0] = 0
		ch1_rescaled[x,y] = cell_ch1
	return(ch1_rescaled)

def filter_blobs_per_cell_otsu(coords,ch1_smooth, im_circles):
    th_otsu         = []
    mean_above_otsu = []
    mean_below_otsu = []
    percentile      = []
    mean            = []
    th_hybrid       = []
    for i in range(len(coords)):
        x,y = coords[i][:,0],coords[i][:,1]
        th_otsu.append(threshold_otsu(ch1_smooth[x,y]))
        mean_above_otsu.append(np.mean(ch1_smooth[x,y][ch1_smooth[x,y]>th_otsu[-1]]))
        mean_below_otsu.append(np.mean(ch1_smooth[x,y][ch1_smooth[x,y]<th_otsu[-1]]))
        otsu_mean_high = ch1_smooth
        percentile.append(np.percentile(ch1_smooth[x,y],60))
        mean.append(np.mean(ch1_smooth[x,y]) * 1.2)

    score_mask_otsu_mean_low   = generate_score_mask(coords, ch1.shape, mean_below_otsu)
    score_mask_otsu_mean_low = score_mask_otsu_mean_low * 2.5
    im_circles_filtered = blob_intensity_score_mask * im_circles 
    im_circles_filtered[im_circles_filtered < score_mask_otsu_mean_low] = 0
    return(im_circles_filtered)

def unsharp(mask):
    kernel = [[-1,-1,-1,],[-1,8,-1],[-1,-1,-1]]
    mask2 = convolve2d(mask,kernel,'same')!=0
    return(mask2)

def separate_channels(im, project):
	if project == '24-11-2025':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '7-12-2025':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '9-12-2025':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-04-12 SiBAG3 LC3':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-01-26 HTT (lsm 900)':
		ch1 = im[0,:,:]
		ch2 = im[2,:,:]
		ch3 = im[1,:,:]
	if project == '2026-01-27 HTT (lsm 900)':
		ch1 = im[0,:,:]
		ch2 = im[2,:,:]
		ch3 = im[1,:,:]
	if project == '2026-01-26 TDP43 (lsm 900)':
		ch1 = im[0,:,:]
		ch2 = im[2,:,:]
		ch3 = im[1,:,:]
	if project == '2026-01-27 TDP43 (lsm 900)':
		ch1 = im[0,:,:]
		ch2 = im[2,:,:]
		ch3 = im[1,:,:]
	if project == '2026-04-28 siBAG3 LC3 set of 23.4':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2025-12-14 set of 27.9.25':
		ch1 = im[0,:,:]
		ch2 = im[2,:,:]
		ch3 = im[1,:,:]
	if project == '2026-01-05 mut TDP43 and lc3B':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-01-05 mut HTT and lc3B':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-04-30 Set of FUS 9.11 NEW':
		ch1 = im[0,:,:]
		ch2 = im[2,:,:]
		ch3 = im[1,:,:]
	if project == '2026-05-03 TDP43 and HTT134Q and lc3B st 1 700':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-05-03 HTT134Q and lc3B sSET 2':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-05-05 TDP43 second set':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-05-05 HTT First set':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-05-10 TDP43 Set 1 rep1':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-05-10 set 1 tdp43 rep2':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-05-14 set 1 rep2':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-05-14 tdp43 set 2':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-06-01 HTT first set':
		ch1 = im[1,:,:]
		ch2 = im[3,:,:]
		ch3 = im[0,:,:]
	if project == '2026-06-1 FUSX20LC3':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
	if project == '2026-06-10 LC3-MG132-DMSO':
		ch1 = im[0,:,:]
		ch2 = im[3,:,:]
		ch3 = im[2,:,:]
		ch4 = im[1,:,:]
	return([ch1,ch2,ch3,ch4])

def set_blob_th(project, th_default):
	print('detecting blobs')
	th = th_default
	if project == '2026-01-26 TDP43 (lsm 900)':
		th = 0.003
	if project == '2026-01-27 TDP43 (lsm 900)':
		th = 0.003
	if project == '2026-01-27 HTT (lsm 900)':
		th = 0.01
	if project == '2026-01-26 HTT (lsm 900)':
		th = 0.003
	if project == '12-11-2025':
		th = 0.00035
	if project == '7-12-2025':
		th = 0.00025
	if project == '9-12-2025':
		th = 0.00065
	if project == '24-11-2025':
		th = 0.0002
	if project == '2026-04-12 SiBAG3 LC3':
		th = 0.0006
	if project == '2026-04-28 siBAG3 LC3 set of 23.4':
		th = 0.00125
	if project == '2025-12-14 set of 27.9.25':
		th = 0.005
	if project == '2026-01-05 mut TDP43 and lc3B':
		th = 0.002
	if project == '2026-01-05 mut HTT and lc3B':
		th = 0.003
	if project == '2026-04-30 Set of FUS 9.11 NEW':
		th = 0.0001
	if project == '2026-05-03 TDP43 and HTT134Q and lc3B st 1 700':
		th = 0.0015
	if project == '2026-05-03 HTT134Q and lc3B sSET 2':
		th = 0.0025
	if project == '2026-05-05 TDP43 second set':
		th = 0.001
	if project == '2026-05-05 HTT First set':
		th = 0.0004	
	if project == '2026-05-10 TDP43 Set 1 rep1':
		th = 0.0014
	if project == '2026-05-10 set 1 tdp43 rep2':
		th = 0.0006
	if project == '2026-05-14 set 1 rep2':
		th = 0.0005
	if project == '2026-05-14 tdp43 set 2':
		th = 0.0006
	if project == '2026-06-01 HTT first set':
		th = 0.0004
	if project == '2026-06-1 FUSX20LC3':
		th = 0.0008
	if project == '2026-06-10 LC3-MG132-DMSO':
		th = 0.0009
	return(th)
	