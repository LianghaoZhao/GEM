#!/usr/bin/env python3
# -*- coding: utf-8 -*-

'''Find closest positive pixel in segmentation given refined particle coordinates

Search for segmentation (MRC format) in specified directory for each tomogram in STAR file.
Find closest positive pixel in segmentation for each refined particle coordinate
Output CSV tabulating particle and closest pixel coordinates and distance in Angstroms

Contact Rasmus K Jensen for the Python module star_tools for STAR file parsing

Copyright (C) 2023  EMBL/Herman Fung, EMBL/Julia Mahamid

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <https://www.gnu.org/licenses/>.
'''

import os, glob, re, csv
import numpy as np
import pandas as pd
import argparse
from math import floor
from scipy.spatial.distance import cdist

import mrcfile
import starfile
import warnings



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Calculate distance for a single tomogram')
    parser.add_argument('--star',type=str,help='Particle coordinate from pytom-particle-pick ')
    parser.add_argument('--seg',type=str,help='Tomogram file path')
    parser.add_argument('--pixel',type=float,help='Pixel size of tomogram')
    args = parser.parse_args()
    star_path = args.star
    seg_path = args.seg
    outcsv = star_path+'.csv'
    stardf = starfile.read(star_path)  # Open star file
    neighbourlist = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mrcfile.open(seg_path, mode='r', permissive=True) as mrc:
            segmem = mrc.data.copy()
    nz,ny,nx = segmem.shape
    pd.set_option('display.max_columns', None)
    if segmem.min() == -128:
        segmem = segmem + 128
    if segmem.max() != 1:
        print(f'Segmentation not binary. Change every label instead 0 into 1')
        segmem[segmem != 0] = 1
    memb_coords = np.transpose(np.nonzero(segmem)) + 0.5  # all labelled pixels, take center of pixels
    print(f'Number of nonzero pixels: {memb_coords.size}')
    for _,p in stardf.iterrows():
        x, y, z = p['rlnCoordinateX'], p['rlnCoordinateY'], p['rlnCoordinateZ']
        if memb_coords.size != 0:
            distances = cdist(memb_coords,[[z,y,x]])
            min_dist = np.amin(distances)
            closest_px = memb_coords[np.argmin(distances)]
        else:
            min_dist = np.nan
            closest_px = [np.nan, np.nan, np.nan]

        neighbourlist.append([ x, y, z, closest_px[2], closest_px[1], closest_px[0], min_dist*args.pixel ])


    with open(outcsv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['#_rlnMicrographName', 'PixelSize', 'gemCoordX', 'gemCoordY', 'gemCoordZ', 'membCoordX', 'membCoordY', 'membCoordZ','distAngst'])
        writer.writerows(neighbourlist)

