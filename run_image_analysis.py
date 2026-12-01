#D:\python\cellpose_venv\Scripts\activate.ps1
#python D:\amal\scripts\amal_main_transmitted_light.py
#exec(open(r'D:\BCF\people\amal\scripts\amal otsu - Copy.py').read())
print('hi')
exec(open(r'D:\amal\scripts\image_analysis_utils.py').read())

def add_image_number(df):
	number = []
	df['index'] = range(len(df))
	df = df.set_index('index')
	for i in df.index:
		entry = df.loc[i]
		name = entry['image']
		number.append(name[-9:-7])	
	df['image number'] = number
	return(df)

#%% start viewer
viewer = napari.Viewer()

#start timer
time_start = time.time()

# choose projects and iterate through them
folder     = r'D:\amal\projects'
projects   = os.listdir(folder)
projects   = ['2026-01-05 mut HTT and lc3B','2026-01-05 mut TDP43 and lc3B']
projects   = ['2026-04-30 Set of FUS 9.11 NEW']
projects   = ['2026-06-10 LC3-MG132-DMSO']

for project in projects:
	print(project)
	#define directories
	path    =  folder + '\\' + project + '\\' + 'images'
	folder_evaluation_1   = folder + '\\' + project + '\\' + 'evaluation spots original'
	folder_evaluation_2   = folder + '\\' + project + '\\' + 'evaluation spots streched intensity'
	folder_evaluation_3   = folder + '\\' + project + '\\' + 'evaluation colocalization'
	folder_cellpose       = folder + '\\' + project + '\\' + 'cellpose'
	folder_cellpose_nuc   = folder_cellpose + '\\' + 'nuc'
	folder_cellpose_cyto  = folder_cellpose +  '\\' + 'cyto'
	folder_spots_csv      = folder + '\\' + project + '//' + 'csv spots'
	folder_cells_csv      = folder + '\\' + project + '//' + 'csv cells'
	folder_spots_seg      = folder + '\\' + project + '//' + 'spots seg tiff'

	#make directories
	os.makedirs(folder_evaluation_1  , exist_ok = True)
	os.makedirs(folder_evaluation_2  , exist_ok = True)
	os.makedirs(folder_evaluation_3  , exist_ok = True)
	os.makedirs(folder_cellpose      , exist_ok = True)
	os.makedirs(folder_cellpose_nuc  , exist_ok = True)
	os.makedirs(folder_cellpose_cyto , exist_ok = True)
	os.makedirs(folder_cellpose_cyto , exist_ok = True)
	os.makedirs(folder_spots_csv     , exist_ok = True)
	os.makedirs(folder_cells_csv     , exist_ok = True)
	os.makedirs(folder_spots_seg     , exist_ok = True)

	#iterate through images
	images = os.listdir(path)
	image = images[1]
	
	for image in images:
		print(image[:-4])
		#read image
		im = czifile.imread(path + '\\' + image)

		# separate channels
		ch1,ch2,ch3,ch4 = separate_channels(im, project)
		shape = ch1.shape

		# smooth image
		ch1_smooth = gaussian_filter(ch1,1)
		ch2_smooth = gaussian_filter(ch2,1)
		ch3_smooth = gaussian_filter(ch3,1)

		#remove noise from transimtted light
		a = ch4.astype('float32')
		b = gaussian_filter(a, 1)
		c = gaussian_filter(a, 5)
		ch4_smooth = b - c 

		#resize for faster segmentation
		scale = shape[0] // 1024
		ch1_smooth_resized = cv2.resize(ch1_smooth, (shape[1] // scale, shape[0]//scale), interpolation=cv2.INTER_CUBIC)
		ch2_smooth_resized = cv2.resize(ch2_smooth, (shape[1] // scale, shape[0]//scale), interpolation=cv2.INTER_CUBIC)
		ch4_smooth_resized = cv2.resize(ch4_smooth, (shape[1] // scale, shape[0]//scale), interpolation=cv2.INTER_CUBIC)
		ch1_smooth_resized = gaussian_filter(ch1_smooth_resized,1)

		try:
			#load mask
			mask_cell_resized = tifffile.imread(folder_cellpose_cyto + '\\' + image[:-3] + 'tif')
			mask_nuc_resized  = tifffile.imread(folder_cellpose_nuc  + '\\' + image[:-3] + 'tif')
		except:
				#cellopose segmentation (cytoplasm)
				diameter          = 50
				flow_threshold    = 0.7
				nuclei_model      = models.CellposeModel(gpu = True)
				mask_cell,_,_     = nuclei_model.eval(ch4_smooth_resized, flow_threshold = flow_threshold)
				mask_cell_resized = label(remove_small_objects(mask_cell,500))
				
				#cellpose segmentation (nuclei)
				flow_threshold = 0.4
				mask_nuc,_,_ = nuclei_model.eval(ch2_smooth_resized, flow_threshold = flow_threshold)
				mask_nuc_resized = label(remove_small_objects(mask_nuc,1000))
				empty_cache()
				#save mask
				tifffile.imwrite(folder_cellpose_cyto + '\\' + image[:-3] + 'tif', mask_cell_resized)
				tifffile.imwrite(folder_cellpose_nuc  + '\\' + image[:-3] + 'tif', mask_nuc_resized)
		
		#resize mask
		mask_cell = cv2.resize(mask_cell_resized, (shape[1],shape[0]), interpolation = cv2.INTER_NEAREST)
		mask_nuc  = cv2.resize(mask_nuc_resized,  (shape[1],shape[0]), interpolation = cv2.INTER_NEAREST)

		#stretch histogram per cell
		ch1_rescaled = rescale_intensity_per_cell(mask_cell, ch1_smooth)

		#define regions
		df_cells = mask2coords_df(mask_cell)
		mask_nuc      			      = mask_cell * (mask_nuc>0)
		mask_cyto     			      = mask_cell * (mask_nuc == 0)
		mask_purple   			      = mask_cell * (ch1_smooth > threshold_otsu(ch1_smooth))
		mask_purple_otsu_per_cell     = mask_otsu_per_cell(df_cells['coords'].values, ch1_smooth)
		mask_green    			      = mask_cell * (ch3_smooth > threshold_otsu(ch3_smooth))
		mask_not_green 			      = mask_cell * ~(mask_green>0)
		mask_not_green_not_nuc        = mask_cell * ~(mask_green>0) * (mask_nuc==0)
		mask_purple_not_green_not_nuc = mask_cell * ~(mask_green>0) * (mask_nuc==0) * mask_purple

		#make contours
		contours_cyto  = unsharp(mask_cell)
		contours_nuc   = unsharp(mask_nuc)
		contours_green = unsharp(mask_green)

		#DoG spot detection
		th = set_blob_th(project, 0.06)
		spots = blob_dog(ch1_smooth, max_sigma=7, threshold= th)

		#create spots dataframe
		df_spots = spots2df(spots)

		#filter spots by sizes
		df_spots = filter_df(df_spots,'size',1)

		#measure spots intensities
		df_spots = measure_spot_center(df_spots, ch1_smooth, 'purple intensity')
		df_spots = measure_spot_center(df_spots, ch3_smooth, 'green intensity')

		#assign spots to cells
		df_spots = measure_spot_center(df_spots, mask_cell, 'cell label')

		#filter spots outside of cells
		df_spots = filter_df(df_spots,'cell label',0)

		#assign spots to compartments
		df_spots = measure_spot_center(df_spots, mask_nuc    > 0, 'in nuc')
		df_spots = measure_spot_center(df_spots, mask_green  > 0, 'in green')
		df_spots = measure_spot_center(df_spots, mask_purple > 0, 'in purple')

		#draw spots
		im_spots = spots2image(df_spots, shape)
		np.sum(im_spots)
		

		#segment spots using DoG
		im_DoG = DoG(ch1,4,4.1)
		mask_DoG = label(im_DoG<-0.3)
		
		#filter objects that are not spots
		df_DoG = mask2coords_df(mask_DoG)
		is_spot = np.array(coords_sum(df_DoG['coords'], im_spots, 0))
		score_spots = generate_score_mask(df_DoG['coords'].values, shape, is_spot) > 0 
		contours_DoG = unsharp(score_spots)
		contours_DoG = erosion(contours_DoG)

		ch1_big = cv2.resize(ch1_smooth, (shape[1]*2, shape[0]*2), interpolation = cv2.INTER_CUBIC)
		score_spots_big = cv2.resize(score_spots*1, (shape[1]*2, shape[0]*2), interpolation = cv2.INTER_NEAREST)
		mask_cell_big = cv2.resize(mask_cell, (shape[1]*2, shape[0]*2), interpolation = cv2.INTER_NEAREST)
		contours_DoG_big = unsharp(score_spots_big)

		#save spot segmentation image
		# viewer.layers.clear()
		# viewer.add_image(ch1_big, colormap='purple', blending = 'additive', contrast_limits = [0, np.percentile(ch1_smooth,99.9)] )
		# viewer.add_image(contours_DoG_big, colormap='white', blending = 'additive')
		# viewer.add_image(mask_cell_big, colormap='white', blending = 'additive')
		im_spot_seg = np.stack((ch1_big,mask_cell_big,contours_DoG_big))
		tifffile.imwrite(folder_spots_seg + '//' + image[:-3] + 'tif', im_spot_seg)

		#measure regions
		df_cells = pd.DataFrame()
		df_cells = measure_area(df_cells, ch1_smooth, im_spots, mask_cell*1                  , 'cell')
		df_cells = measure_area(df_cells, ch1_smooth, im_spots, mask_nuc                     , 'nuc')
		df_cells = measure_area(df_cells, ch1_smooth, im_spots, mask_cyto                    , 'cyto')
		df_cells = measure_area(df_cells, ch1_smooth, im_spots, mask_purple                  , 'purple')
		df_cells = measure_area(df_cells, ch1_smooth, im_spots, mask_purple                  , 'purple_otsu_per_cell')
		df_cells = measure_area(df_cells, ch1_smooth, im_spots, mask_green                   , 'green')
		df_cells = measure_area(df_cells, ch1_smooth, im_spots, mask_not_green               , 'not green')
		df_cells = measure_area(df_cells, ch1_smooth, im_spots, mask_not_green_not_nuc       , 'not green not nuc')
		df_cells = measure_area(df_cells, ch1_smooth, im_spots, mask_purple_not_green_not_nuc, 'purple not green not nuc')

		#colocalization analysis
		mask_purple = ch1_smooth > np.min(ch1_smooth[im_spots == 1])
		mask_overlap = (mask_green > 0) * (mask_purple > 0)
		df_cells['area overlap']  = coords_sum(df_cells['coords cell'], mask_overlap*1, -1)
		df_cells['manders coeff'] = df_cells['area overlap'] / df_cells['area green']

		#save spots to csv
		df_spots.to_csv(folder_spots_csv + '//' + image[:-3] + 'csv')

		#save cells to csv
		df_cells = drop_coords(df_cells)
		df_cells['spots threshold'] = th
		df_cells.to_csv(folder_cells_csv + '//' + image[:-3] + 'csv')

		# segementation evaluation image
		viewer.layers.clear()
		_ = viewer.add_image(ch1_smooth             , blending = 'additive', colormap = 'purple', contrast_limits = [0, np.percentile(ch1_smooth,99.9)])
		_ = viewer.add_image(contours_cyto          , blending = 'additive', colormap = 'red')
		_ = viewer.add_image(im_spots * 2**16-1     , blending = 'additive', colormap = 'white')
		rgb = viewer.export_figure()
		plt.imsave(folder_evaluation_1 + '\\' + image[:-3] + 'png',rgb)

		viewer.layers.clear()
		_ = viewer.add_image(ch1_rescaled , blending = 'additive', colormap = 'purple', contrast_limits = [0, 30000])
		_ = viewer.add_image(contours_cyto, blending = 'additive', colormap = 'red')
		_ = viewer.add_image(im_spots * 2**16-1     , blending = 'additive', colormap = 'white')
		rgb = viewer.export_figure()
		plt.imsave(folder_evaluation_2 + '\\' + image[:-3] + 'png',rgb)

		viewer.layers.clear()
		_ = viewer.add_image(ch1_smooth, 				blending = 'additive', colormap = 'purple')
		_ = viewer.add_image(mask_purple>0, blending = 'additive', colormap = 'purple')
		_ = viewer.add_image(ch3_smooth,                blending = 'additive', colormap = 'green')
		_ = viewer.add_image(ch2_smooth,                blending = 'additive', colormap = 'blue')
		_ = viewer.add_image(mask_green,                blending = 'additive', colormap = 'green')
		_ = viewer.add_image(contours_cyto,			    blending = 'additive', colormap = 'red')
		rgb = viewer.export_figure()
		plt.imsave(folder_evaluation_3 + '\\' + image[:-3] + 'png',rgb)


for project in projects:
	folder_csv_cells = folder + '\\' + project + '\\' + 'csv cells'
	folder_csv_spots = folder + '\\' + project +  '\\' + 'csv spots'

	files = os.listdir(folder_csv_cells)
	for file in files:
		print(len(file))

	#group data
	df_cells  = group_measurements(folder_csv_cells, project)
	#df_spots = group_measurements(folder_csv_spots, project)

	#spot count in area
	df_cells['N spots cell'] = df_cells['N spots cell'].replace(0,1)
	df_cells['N spots green'] = df_cells['N spots green'].replace(0,1)
	df_cells['N spots not green'] = df_cells['N spots not green'].replace(0,1)
	df_cells['N spots green not green ratio'] = df_cells['N spots green'] / df_cells['N spots not green']

	#save excel
	df = df_cells[['image','treatment', 'spots threshold', 'area cell', 'area purple','area green','area overlap', 'N spots cell','N spots green','N spots green not green ratio','purple mean cell','manders coeff']]
	df.to_excel(folder + '//' +  project + '//' + project +  ' results.xlsx')

	a = df['manders coeff'].values
	a =~ np.isnan(a)
	df = df[a]

	df['dmso manders average']       = np.mean(df[df['treatment'] == 'DMSO']['manders coeff'])
	df['mg123 manders average']      = np.mean(df[df['treatment'] == 'MG123']['manders coeff'])
	df['dmso N spots cell average']  = np.mean(df[df['treatment'] == 'DMSO']['N spots cell'])
	df['mg123 N spots cell average'] = np.mean(df[df['treatment'] == 'MG123']['N spots cell'])

	# df['Control manders average']       = np.mean(df[df['treatment'] == 'Control']['manders coeff'])
	# df['SiBAG3 manders average']      = np.mean(df[df['treatment'] == 'SiBAG3']['manders coeff'])
	# df['Control N spots cell average']  = np.mean(df[df['treatment'] == 'Control']['N spots cell'])
	# df['SiBAG3 N spots cell average'] = np.mean(df[df['treatment'] == 'SiBAG3']['N spots cell'])

	df = add_image_number(df)
	df.to_excel(folder + '//' + project + '//' + project + ' results clean.xlsx')
	df = pd.read_excel(folder + '//' + project + '//' + project + ' results clean.xlsx')
	

#plot manders coeff per image
sns.barplot(df, x = 'treatment', y = 'manders coeff', hue = 'image number')
plt.show(block = 0)
plt.savefig(folder + '//' + project + '//' + 'plots' + '//' + 'manders barplot per image.png')
plt.close()

#plot manders coeff
os.makedirs(folder + '//' + project + '//' + 'plots', exist_ok = True)
df = df_cells.dropna(subset = ['manders coeff'])
sns.barplot(df, x = 'treatment', y = 'manders coeff')
plt.show(block = 0)
plt.savefig(folder + '//' + project + '//' + 'plots' + '//' + 'manders batplot.png')
plt.close()

os.makedirs(folder + '//' + project + '//' + 'plots', exist_ok = True)
df = df_cells.dropna(subset = ['manders coeff'])
sns.stripplot(df, x = 'treatment', y = 'manders coeff')
plt.show(block = 0)
plt.savefig(folder + '//' + project + '//' + 'plots' + 'manders.png')
plt.close()

#plot manders vs green area
sns.scatterplot(df, x = 'area green' , y = 'manders coeff', hue = 'treatment')
plt.show(block = 0)
plt.savefig(folder + '//' + project + '//' + 'plots' + '//' + 'manders green scatter.png')
plt.close()

#plot spots number ratio in green vs in not green
sns.stripplot(df_cells, x = 'treatment', y = 'N spots green not green ratio', hue = 'treatment')
plt.show(block = 0)
plt.savefig(folder + '//' + project + '//' + 'plots' + '//' + 'Nspots green ratio.png')
plt.close()

#plot overlap area 
sns.stripplot(data = df, x = 'treatment', y = 'area overlap')
plt.show(block=0)
plt.savefig(folder + '//' + project + '//' + 'plots' + '//' + 'area overlap.png')
plt.close()

#plot green area vs overlap area
sns.scatterplot(data = df, x = 'area green', y = 'area overlap', hue = 'treatment')
plt.show(block=0)
plt.savefig(folder + '//' + project + '//' + 'plots' + '//' + 'area green.png')
plt.close()

time_end = time.time()
time_total = (time_end - time_start)/60
print('finished')
print('total analysis time = ' + str(time_total) + ' minutes')

print(np.mean(df[df['treatment'] == 'DMSO']['manders coeff']))
print(np.mean(df[df['treatment'] == 'MG123']['manders coeff']))
