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
from scipy import stats
import matplotlib.pyplot as plt
import mrcfile
import starfile
import warnings

def plot_segmented_histogram(distances, output_path, pixel_size):
    """
    Generate segmented histogram: focus on <100nm and show >100nm separately

    Parameters:
    distances: list or array of distance values in Angstroms
    output_path: path to save the histogram image (without extension)
    pixel_size: pixel size for reference
    """
    # Remove NaN values
    distances_clean = np.array([d for d in distances if not np.isnan(d)])

    if len(distances_clean) == 0:
        print("Warning: No valid distance values to plot histogram")
        return

    # Convert to nanometers (assuming input is in Angstroms)
    distances_nm = distances_clean / 10.0  # 10 Angstroms = 1 nm

    # Split data
    focus_data = distances_nm[distances_nm <= 100]
    remaining_data = distances_nm[distances_nm > 100]

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), height_ratios=[3, 1])

    # Top subplot: Focus area (0-100nm)
    if len(focus_data) > 0:
        # Determine number of bins for focus area
        focus_bins = min(30, max(10, len(focus_data) // 10))
        ax1.hist(focus_data, bins=focus_bins, alpha=0.7, color='steelblue',
                edgecolor='black', density=True)

        # Add KDE curve for focus area
        if len(focus_data) > 1:
            kde_focus = stats.gaussian_kde(focus_data)
            x_focus = np.linspace(0, 100, 100)
            ax1.plot(x_focus, kde_focus(x_focus), 'r-', linewidth=2, label='Density Curve')
            ax1.legend()
    else:
        ax1.text(50, 0.5, 'No data in 0-100nm range', ha='center', va='center', transform=ax1.transAxes)

    ax1.set_xlim(0, 100)
    ax1.set_xlabel('Distance (nm)', fontsize=10)
    ax1.set_ylabel('Density', fontsize=10)
    ax1.set_title('Particle-to-Membrane Distances: Focus Area (0-100nm)', fontsize=12)
    ax1.grid(True, alpha=0.3)

    # Bottom subplot: Remaining area (>100nm)
    if len(remaining_data) > 0:
        # Use log scale for x-axis if data spans wide range
        if len(remaining_data) > 1 and (remaining_data.max() / remaining_data.min()) > 10:
            # Log scale
            remaining_bins = np.logspace(np.log10(remaining_data.min()),
                                       np.log10(remaining_data.max()),
                                       min(20, max(5, len(remaining_data) // 5)))
            ax2.hist(remaining_data, bins=remaining_bins, alpha=0.7, color='orange',
                    edgecolor='black', density=True)
            ax2.set_xscale('log')
            ax2.set_xlabel('Distance (nm) - Log Scale', fontsize=10)
        else:
            # Linear scale
            remaining_bins = min(20, max(5, len(remaining_data) // 5))
            ax2.hist(remaining_data, bins=remaining_bins, alpha=0.7, color='orange',
                    edgecolor='black', density=True)
            ax2.set_xlabel('Distance (nm)', fontsize=10)

        # Add KDE curve for remaining area
        if len(remaining_data) > 1:
            kde_remaining = stats.gaussian_kde(remaining_data)
            if ax2.get_xscale() == 'log':
                x_remaining = np.logspace(np.log10(remaining_data.min()),
                                        np.log10(remaining_data.max()), 100)
            else:
                x_remaining = np.linspace(remaining_data.min(), remaining_data.max(), 100)
            ax2.plot(x_remaining, kde_remaining(x_remaining), 'r-', linewidth=2)
    else:
        ax2.text(0.5, 0.5, 'No data > 100nm', ha='center', va='center', transform=ax2.transAxes)

    ax2.set_ylabel('Density', fontsize=10)
    ax2.set_title('Remaining Data (>100nm)', fontsize=12)
    ax2.grid(True, alpha=0.3)

    # Add statistics summary in top-right corner of the first subplot
    stats_text = f'Total particles: {len(distances_clean)}\n'
    stats_text += f'≤100nm: {len(focus_data)} ({len(focus_data)/len(distances_clean)*100:.1f}%)\n'
    stats_text += f'>100nm: {len(remaining_data)} ({len(remaining_data)/len(distances_clean)*100:.1f}%)'

    if len(focus_data) > 0:
        stats_text += f'\nFocus area stats:\nMean: {focus_data.mean():.2f} nm\nMedian: {np.median(focus_data):.2f} nm'

    # Position the stats box in the top-right corner of the first subplot
    ax1.text(0.98, 0.95, stats_text, fontsize=9,
             transform=ax1.transAxes,  # Use axes coordinates (0-1)
             verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))

    plt.tight_layout()
    plt.savefig(output_path + '_segmented_histogram.jpg', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Segmented histogram saved as: {output_path}_segmented_histogram.jpg")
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
    all_distances = []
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
        all_distances.append(min_dist * args.pixel) # for plotting

    with open(outcsv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['#_rlnMicrographName', 'PixelSize', 'gemCoordX', 'gemCoordY', 'gemCoordZ', 'membCoordX', 'membCoordY', 'membCoordZ','distAngst'])
        writer.writerows(neighbourlist)
    # Generate histogram with density curve
    plot_segmented_histogram(all_distances, star_path, args.pixel)
