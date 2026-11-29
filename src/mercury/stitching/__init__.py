# -*- coding: utf-8 -*-

"""Top-level package for stitching."""

from mercury.stitching import rastering

__author__ = """Jonathan Zhang"""
__email__ = ""
__version__ = "1.3.0"

import yaml
import shutil
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage import io, filters, transform
from pathlib import Path
from typing import Tuple, Union, List, Optional
import matplotlib.pyplot as plt
import warnings
import fnmatch
from concurrent.futures import ProcessPoolExecutor, as_completed

# Tile edge length (px) assumed by stitch_images; stitch_raster (test stitches) uses the same.
TILE_SIZE = 1600

# load config with defaults, if exists
config_path = Path(__file__).parent / "config.yaml"
if config_path.exists():
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)


def _get_grid_angle(image_path: Path, debug=False) -> float:
    """Helper function to find the grid rotation angle of a single raw image."""
    img = io.imread(image_path)
    
    # We only care about the center part to speed up and avoid edge effects
    h, w = img.shape
    crop = img[h//4:3*h//4, w//4:3*w//4]
    
    # Normalize the crop to handle different exposures
    crop = crop.astype(float)
    ptp = crop.max() - crop.min()
    
    if ptp < 1000:
        raise ValueError("Image lacks sufficient contrast/features (basically flat)")
        
    # make a plot of the raw crop
    if debug:
        plt.figure()
        plt.imshow(crop)
        plt.title("Raw Crop")
        plt.show()
    
    crop = (crop - crop.min()) / ptp
        
    ## We can consider doing edge detection on smoothed crop to suppress high-frequency noise
    ## Instead, to filter out images that are nearly all noise, we're requiring an absolute contrast of 1000 above.
    #blurred = filters.gaussian(crop, sigma=5.0)
    #edges = filters.sobel(blurred)
    edges = filters.sobel(crop)

    # make a plot of the edges
    if debug:
        plt.figure()
        plt.imshow(edges)
        plt.title("Edges")
        plt.show()

    # Does our image have structured edges? Or is it mostly featureless/noise?
    # Here, we check that at least 1% of the image has edges
    if np.mean(edges > 0.05) < 0.01:
        raise ValueError("No edges detected in image")
    
    # Test angles from -5 to 5 degrees
    angles = np.linspace(-5, 5, 200, endpoint=False)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", 
            category=UserWarning, 
            message="Radon transform: image must be zero outside the reconstruction circle"
        )
        sinogram = transform.radon(edges, theta=angles, circle=True)
    
    variances = np.var(sinogram, axis=0)

    # # Plot sinogram:
    # if debug:
    #     plt.figure()
    #     plt.imshow(sinogram, extent=[angles.min(), angles.max(), 0, sinogram.shape[0]], aspect="auto")
    #     plt.title("Sinogram")
    #     plt.xlabel("Angle (degrees)")
    #     plt.ylabel("Projection")
    #     plt.show()
    
    # Check if a clear dominant grid line angle was found
    peak_prominence = np.max(variances) / (np.median(variances) + 1e-8)
    if peak_prominence < 1.1:
        raise ValueError(f"No distinct grid angle detected (prominence: {peak_prominence:.3f})")

    # Make a plot of prominance vs angle
    if debug:
        plt.figure()
        plt.plot(angles, variances)
        plt.xlabel("Angle (degrees)")
        plt.ylabel("Prominence")
        plt.title("Prominence vs Angle")
        plt.show()
        
    best_angle = angles[np.argmax(variances)]

    if best_angle < -4.9 or best_angle > 4.9:
        raise ValueError(f"Failed to find a valid rotation angle between -5, 5 degrees. This could be because the real rotation is too large, or because auto-rotation finding failed on your images.")
    
    # Return negative angle because of rotation sign convention
    return -best_angle


def stitch_single_raster(
    raster: List[Path],
    raster_params: rastering.RasterParams,
    stitched_image_path: Path,
    method: str = "cut",
) -> Tuple[bool, Path, Optional[str]]:
    """Process and stitch a single raster group of image tiles into a composite TIF file.

    Args:
        raster (list of Path): List of input tile image file paths.
        raster_params (RasterParams): Raster geometry and acquisition parameters.
        stitched_image_path (Path): Output TIF file destination path.
        method (str, optional): Stitching algorithm ('cut' or 'blend'). Default is 'cut'.

    Returns:
        tuple[bool, Path, str | None]: Tuple containing:
            - bool: Success status flag.
            - Path: Output stitched image file path.
            - str | None: Error message string if failed, else None.
    """
    stitched_image_path = Path(stitched_image_path)
    try:
        n_raster = int(raster_params.dims[0] * raster_params.dims[1])
        assert len(raster) == n_raster

        raster_obj = rastering.FlatRaster(
            image_refs=[str(p) for p in raster],
            params=raster_params,
        )
        stitched_image = raster_obj.stitch(method=method)

        stitched_image_path.parent.mkdir(parents=True, exist_ok=True)
        io.imsave(stitched_image_path, stitched_image, check_contrast=False)

        # Release large arrays promptly (helps serial loops and pool workers)
        raster_obj._images = None
        del stitched_image
        del raster_obj

        return True, stitched_image_path, None
    except Exception as e:
        return False, stitched_image_path, str(e)


def _available_ram_bytes() -> Optional[int]:
    """Best-effort available RAM in bytes (Linux sysconf), else None."""
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        avail_pages = os.sysconf("SC_AVPHYS_PAGES")
        if page_size > 0 and avail_pages > 0:
            return int(page_size) * int(avail_pages)
    except (ValueError, OSError, AttributeError):
        pass
    return None


def _estimate_bytes_per_worker(
    tile_size: int,
    max_cols: int,
    max_rows: int,
    max_overlap: float,
    max_tiles: int,
    any_auto_ff: bool,
) -> int:
    """Estimate peak RSS contribution per stitch worker (uint16 tiles/canvas)."""
    margin = int(tile_size * max_overlap / 2)
    retained = tile_size - 2 * margin
    # canvas is (rows * retained, cols * retained)
    canvas_bytes = max_rows * retained * max_cols * retained * 2
    tile_bytes = tile_size * tile_size * 2
    if any_auto_ff:
        return canvas_bytes + max_tiles * tile_bytes
    return canvas_bytes + tile_bytes


def _auto_n_workers(
    bytes_per_worker: int,
    n_jobs: int,
    ram_fraction: float = 0.5,
) -> int:
    """Choose process count from CPU count and a fraction of available RAM."""
    cpu = os.cpu_count() or 1
    if n_jobs <= 1:
        return 1
    avail = _available_ram_bytes()
    if avail is None or bytes_per_worker <= 0:
        return max(1, min(2, cpu, n_jobs))
    by_ram = max(1, int((avail * ram_fraction) // bytes_per_worker))
    return max(1, min(cpu, n_jobs, by_ram))


class ImageStitcher:
    """High-level workflow coordinator for finding tile rotations, overlaps, and stitching rasters.

    Args:
        root_path (str or Path): Experiment root directory containing `imaging.csv` and `raw_images/`.
    """

    def __init__(
            self,
            root_path: Union[str, Path],
            ):
        """Initializes the ImageStitcher with an experiment root path.

        Args:
            root_path (str or Path): Experiment root directory path.
        """
        self.root_path = Path(root_path) if isinstance(root_path, str) else root_path
        self._raw_images_path = self.root_path / 'raw_images'
        self._stitched_images_path = self.root_path / 'stitched_images'

        self.raster_data = self.load_raster_data()
        self.stitched_image_data = None
        self.setup = set(self.raster_data['setup'].tolist()).pop()
        
    def load_raster_data(self) -> pd.DataFrame:
        """Loads and parses `imaging.csv` manifest data from root directory.

        Returns:
            pd.DataFrame: Formatted DataFrame of tile raster metadata.
        """
        raster_data = pd.read_csv(self.root_path / 'imaging.csv')
    
        # make absolute image paths
        raster_data['image_path'] = raster_data['image_path'].apply(Path)
        raster_data['image_path'] = raster_data['image_path'].apply(lambda p: self.root_path / p)
        raster_data['image_path_parent'] = raster_data['image_path'].apply(lambda p: p.parent)

        # force integer type for width and height of rasters
        raster_data['raster_width'] = raster_data['raster_width'].astype(int)
        raster_data['raster_height'] = raster_data['raster_height'].astype(int)

        # configure flat-field correction (default is False)
        # TODO: add methods to help override defaults
        raster_data['apply_ff_correction'] = [False] * len(raster_data)

        # sort
        raster_data.sort_values(by=['image_path_parent', 'raster_col_index', 'raster_row_index'], inplace=True)

        return raster_data

    def find_optimal_rotation(self, raster_path: Union[Path, str], max_samples: int = 5) -> float:
        """Determines the optimal tile rotation angle using Radon transform grid detection.

        Args:
            raster_path (Path or str): Path to raster directory.
            max_samples (int, optional): Number of sample images to evaluate. Default is 5.

        Returns:
            float: Median detected rotation angle in degrees.
        """
        raster_path = Path(raster_path) if not isinstance(raster_path, Path) else raster_path
        mask = self.raster_data['image_path_parent'] == raster_path
        df = self.raster_data[mask]
        
        if df.empty:
            raise ValueError(f"No raster data found for {raster_path}")
            
        # Try to sample from the center of the raster to avoid edge artifacts
        try:
            width = df['raster_width'].iloc[0]
            height = df['raster_height'].iloc[0]
            center_df = df[
                (df['raster_col_index'] > 0) & (df['raster_col_index'] < width - 1) &
                (df['raster_row_index'] > 0) & (df['raster_row_index'] < height - 1)
            ]
            if not center_df.empty:
                # Use all center images, shuffled
                sample_images = center_df['image_path'].sample(frac=1.0, random_state=42).to_list()
            else:
                sample_images = df['image_path'].sample(frac=1.0, random_state=42).to_list()
        except KeyError:
            # Fallback if raster_col_index or width aren't present
            sample_images = df['image_path'].sample(frac=1.0, random_state=42).to_list()
        
        angles = []
        for img_path in sample_images:
            try:
                angle = _get_grid_angle(img_path)
                angles.append(angle)
                if len(angles) >= max_samples:
                    break
            except Exception as e:
                print(f"Warning: Failed to compute grid angle for {img_path.name}: {e}")
                
        if not angles:
            raise ValueError(f"Failed to auto-detect rotation from any sample in {raster_path}")
            
        return float(np.median(angles))

    def find_optimal_rotation_from_overlaps(
        self,
        raster_path: Union[Path, str],
        acqui_origin: Tuple[bool, bool] = (True, False),
        search_range: Tuple[float, float] = (-4.0, 4.0)
    ) -> float:
        """Determines the optimal tile rotation angle by registering overlapping tile boundaries.

        Args:
            raster_path (Path or str): Path to raster directory.
            acqui_origin (tuple[bool, bool], optional): Tile acquisition origin flags.
            search_range (tuple[float, float], optional): (min_deg, max_deg) search range.

        Returns:
            float: Optimal rotation angle in degrees.
        """
        raster_path = Path(raster_path) if not isinstance(raster_path, Path) else raster_path
        mask = self.raster_data['image_path_parent'] == raster_path
        df = self.raster_data[mask]
        
        if df.empty:
            raise ValueError(f"No raster data found for {raster_path}")
            
        overlap_csv, width, height, ff_correction = df[['raster_overlap', 'raster_width', 'raster_height', 'apply_ff_correction']].iloc[0]
        width, height = int(width), int(height)
        raster = df['image_path'].to_list()
        
        # Use the overlap from the csv, or fallback to 0.1
        overlap = overlap_csv if (0.0 < overlap_csv < 1.0) else 0.1
        
        # Instantiate a temporary raster with rotation=0.0 to load raw images
        temp_params = rastering.RasterParams(
            overlap=overlap,
            size=1600,
            acqui_ori=acqui_origin,
            rotation=0.0,
            dims=(width, height),
            auto_ff=ff_correction,
            ff_type='BaSiC'
        )
        
        raster_obj = rastering.FlatRaster(image_refs=raster, params=temp_params)
        return raster_obj.detect_rotation(search_range=search_range)

    def check_stitching_params(
        self,
        raster_path: Union[Path, str],
        rotation: float,
        overlap: Optional[float] = None,
        acqui_origin: Tuple[bool, bool] = (True, False),
        n_seams: int = 20,
        max_residual_px: float = 1.0,
        min_inliers: int = 5,
        save_seams: bool = True,
    ) -> Tuple[dict, pd.DataFrame]:
        """Scores (rotation, overlap) on one test raster by its seam residuals, without stitching.

        Registers the overlapping strips of the highest-contrast neighbouring tiles
        (raw, unrotated) and reports how far apart they would land in a cut stitch
        with these parameters. See rastering.measure_seams / score_seams.

        Args:
            raster_path (Path or str): Raster directory under raw_images/.
            rotation (float): Candidate rotation in degrees.
            overlap (float, optional): Candidate overlap fraction. Defaults to the raster's
                raster_overlap in imaging.csv (what stitch_images would use).
            acqui_origin (tuple[bool, bool], optional): Acquisition origin flags.
            n_seams (int, optional): Number of highest-contrast seams to register.
            max_residual_px (float, optional): Pass if the median |residual| along and across
                the seams are both <= this many pixels.
            min_inliers (int, optional): Fewer consistent seams than this -> 'unmeasurable'.
            save_seams (bool, optional): Write the per-seam table to
                <root>/qc/seams/<raster name>.csv (kept out of raw/stitched/bgsub dirs).

        Returns:
            (summary dict, per-seam DataFrame). summary['status'] is 'pass', 'fail', or
            'unmeasurable'; it also carries rotation_estimate / overlap_estimate fitted
            from the same seams (NaN if unmeasurable).
        """
        raster_path = Path(raster_path) if not isinstance(raster_path, Path) else raster_path
        df = self.raster_data[self.raster_data['image_path_parent'] == raster_path]
        if df.empty:
            raise ValueError(f"No raster data found for {raster_path}")

        overlap_csv, width, height = df[['raster_overlap', 'raster_width', 'raster_height']].iloc[0]
        overlap0 = float(overlap_csv) if (0.0 < float(overlap_csv) < 1.0) else 0.1
        overlap = overlap0 if overlap is None else float(overlap)

        seams = rastering.measure_seams(
            df['image_path'].to_list(),
            dims=(int(width), int(height)),
            acqui_ori=acqui_origin,
            overlap0=overlap0,
            n_seams=n_seams,
        )
        score = rastering.score_seams(seams, rotation, overlap)

        try:
            rot_est, ov_est = rastering.estimate_from_seams(seams, min_inliers=min_inliers)
        except ValueError:
            rot_est, ov_est = float('nan'), float('nan')

        if score['n_inliers'] < min_inliers:
            status = 'unmeasurable'
        elif max(score['along_median_abs'], score['across_median_abs']) <= max_residual_px:
            status = 'pass'
        else:
            status = 'fail'

        seams_csv = None
        if save_seams:
            seams_csv = self.root_path / 'qc' / 'seams' / f"{raster_path.name}.csv"
            seams_csv.parent.mkdir(parents=True, exist_ok=True)
            seams.to_csv(seams_csv, index=False)

        summary = {
            'raster': str(raster_path),
            'rotation': float(rotation),
            'overlap': overlap,
            'overlap_imaging_csv': overlap0,
            **score,
            'rotation_estimate': rot_est,
            'overlap_estimate': ov_est,
            'max_residual_px': max_residual_px,
            'status': status,
            'seams_csv': None if seams_csv is None else str(seams_csv),
        }
        return summary, seams

    def stitch_raster(
        self,
        raster_path: Union[Path, str],
        rotation: float,
        outpath: Union[Path, str],
        overlap: Optional[float] = None,
        acqui_origin: Tuple[bool, bool] = (True, False),
        method: str = "cut",
    ) -> Tuple[bool, Path, Optional[str]]:
        """Stitch one raster to `outpath` exactly as stitch_images would.

        Uses this stitcher's raster_data for tile order, dims and apply_ff_correction
        (set that column first to match a run's flat-field selection).

        Args:
            raster_path (Path or str): Raster directory (absolute, as in raster_data).
            rotation (float): Tile rotation in degrees.
            outpath (Path or str): Output TIF path.
            overlap (float, optional): Overlap fraction. Defaults to the raster's
                raster_overlap in imaging.csv, as stitch_images uses.
            acqui_origin (tuple[bool, bool], optional): Acquisition origin flags.
            method (str, optional): Stitching method. Default 'cut'.

        Returns:
            (success, output path, error message or None), as stitch_single_raster.
        """
        raster_path = Path(raster_path)
        df = self.raster_data[self.raster_data['image_path_parent'] == raster_path]
        if df.empty:
            raise ValueError(f"No raster data found for {raster_path}")
        overlap_csv, width, height, ff = df[
            ['raster_overlap', 'raster_width', 'raster_height', 'apply_ff_correction']].iloc[0]
        params = rastering.RasterParams(
            float(overlap_csv) if overlap is None else float(overlap),
            size=TILE_SIZE,
            acqui_ori=tuple(acqui_origin),
            rotation=float(rotation),
            dims=(int(width), int(height)),
            auto_ff=bool(ff),
            ff_type='BaSiC',
        )
        return stitch_single_raster([str(p) for p in df['image_path']], params, Path(outpath), method=method)

    # TODO: consider implementing stitch_images as a dispatcher
    # to appropriate serial or parallel method based on n_workers
    # rotation and job extraction logic would be shared
    def stitch_images(self, 
        rotation: Optional[float] = None, 
        get_rotation_from: str = '*', 
        acqui_origin: Tuple[bool] = (True, False),
        method: str = "cut",
        auto_overlap: bool = False,
        get_overlap_from: str = '*',
        rotation_method: str = "overlaps",
        n_workers: Optional[int] = None,
    ):
        """Stitches all tile rasters listed in `imaging.csv` manifest.

        Args:
            rotation (float, optional): Fixed tile rotation angle in degrees.
            get_rotation_from (str, optional): Pattern matching rasters for auto-rotation estimation.
            acqui_origin (tuple[bool], optional): Acquisition origin tuple (e.g., (True, False)).
            method (str, optional): Stitching algorithm ('cut' or 'blend'). Default is 'cut'.
            auto_overlap (bool, optional): Reserved; auto-overlap detection is currently disabled.
            get_overlap_from (str, optional): Pattern matching rasters for auto-overlap estimation.
            rotation_method (str, optional): Auto-rotation method ('overlaps' or 'radon').
            n_workers (int, optional): Process pool size. ``None`` auto-sizes from CPU and ~50% RAM;
                ``1`` forces serial stitching.
        """
        assert isinstance(self.raster_data, pd.DataFrame), 'Raster data has not been set.'

        # TODO: make this not hard-coded
        SIZE = TILE_SIZE
        raster_headers = ['image_path', 'image_path_parent', 'raster_index', 'x', 'y', 'z', 'frame_time', 'raster_width', 'raster_height', 'raster_overlap', 'raster_row_index', 'raster_col_index']
        stitched_image_data = []

        grouped = self.raster_data.groupby('image_path_parent')

        if rotation is None:
            matched_group_paths = []
            for gp in grouped.groups.keys():
                if fnmatch.fnmatch(gp.name, get_rotation_from):
                    matched_group_paths.append(gp)
                    continue
                if not gp.is_relative_to(self._raw_images_path):
                    continue
                if fnmatch.fnmatch(str(gp.relative_to(self._raw_images_path)), get_rotation_from):
                    matched_group_paths.append(gp)
            if not matched_group_paths:
                raise ValueError(f"No raster groups matched the pattern '{get_rotation_from}'. Available groups: {[gp.name for gp in grouped.groups.keys()]}")
            
            detected_rotations = []
            for group_path in matched_group_paths:
                print(f"Auto-detecting optimal rotation from raster: {group_path} using method: {rotation_method}")
                try:
                    if rotation_method == "overlaps":
                        val = self.find_optimal_rotation_from_overlaps(group_path, acqui_origin=acqui_origin)
                    elif rotation_method == "radon":
                        val = self.find_optimal_rotation(group_path)
                    else:
                        raise ValueError(f"Unknown rotation method: {rotation_method}")
                    print(f"Detected rotation for {group_path.name}: {val:.3f} degrees")
                    detected_rotations.append(val)
                except ValueError as e:
                    print(f"Warning: Failed to auto-detect rotation for {group_path.name}: {e}")
            
            if not detected_rotations:
                raise ValueError(f"Failed to auto-detect rotation from any matching raster group (pattern: '{get_rotation_from}'). \n You may want to manually provide a rotation angle by setting the 'rotation' parameter in stitch_images().")
                
            rotation = float(np.median(detected_rotations))
            print(f"Using optimal rotation: {rotation:.3f} degrees from matching rasters")

        # Build job list in deterministic group order
        jobs = []
        max_cols = 1
        max_rows = 1
        max_overlap = 0.0
        max_tiles = 1
        any_auto_ff = False

        for image_parent, df in grouped:
            image_parent = Path(image_parent)
            if not image_parent.is_relative_to(self._raw_images_path):
                print(
                    f"Warning: skipping {image_parent}: "
                    f"not under {self._raw_images_path}"
                )
                continue

            missing = [p for p in df['image_path'] if not Path(p).exists()]
            if missing:
                print(
                    f"Warning: skipping {image_parent}: "
                    f"{len(missing)} tile(s) missing (e.g. {missing[0]})"
                )
                continue

            outpath = self._stitched_images_path / image_parent.relative_to(self._raw_images_path).with_suffix('.tif')
            overlap, width, height, ff_correction = df[['raster_overlap', 'raster_width', 'raster_height', 'apply_ff_correction']].iloc[0]
            width, height = int(width), int(height)
            overlap = float(overlap)
            ff_correction = bool(ff_correction)
            raster = [str(p) for p in df['image_path'].to_list()]
            params = rastering.RasterParams(
                overlap,
                size=SIZE,
                acqui_ori=acqui_origin,
                rotation=rotation,
                dims=(width, height),
                auto_ff=ff_correction,
                ff_type='BaSiC',
            )
            meta_row = df.drop_duplicates(subset=['image_path_parent']).drop(columns=raster_headers)
            jobs.append((image_parent, raster, params, outpath, meta_row))

            max_cols = max(max_cols, width)
            max_rows = max(max_rows, height)
            max_overlap = max(max_overlap, overlap)
            max_tiles = max(max_tiles, width * height)
            any_auto_ff = any_auto_ff or ff_correction

        bytes_per_worker = _estimate_bytes_per_worker(
            SIZE, max_cols, max_rows, max_overlap, max_tiles, any_auto_ff
        )
        if n_workers is None:
            workers = _auto_n_workers(bytes_per_worker, n_jobs=len(jobs))
        else:
            workers = max(1, int(n_workers))
            avail = _available_ram_bytes()
            if avail is not None and workers * bytes_per_worker > avail * 0.5:
                print(
                    f"Warning: n_workers={workers} may exceed ~50% available RAM "
                    f"(est. {workers * bytes_per_worker / (1024**2):.0f} MB vs "
                    f"{0.5 * avail / (1024**2):.0f} MB budget)."
                )

        print(
            f"Stitching {len(jobs)} rasters with n_workers={workers} "
            f"(est. {bytes_per_worker / (1024**2):.1f} MB/worker)."
        )

        success_counter = 0
        results_by_parent = {}

        def _run_serial():
            nonlocal success_counter
            for image_parent, raster, params, outpath, meta_row in tqdm(jobs, desc='Stitching images.'):
                outpath.parent.mkdir(parents=True, exist_ok=True)
                ok, _, err = stitch_single_raster(raster, params, outpath, method=method)
                if ok:
                    row = meta_row.copy()
                    row['image_path'] = outpath.relative_to(self._stitched_images_path)
                    results_by_parent[image_parent] = row
                    success_counter += 1
                else:
                    print('Failed stitching of {}: {}'.format(image_parent, err))

        if workers <= 1:
            _run_serial()
        else:
            # Ensure parent dirs exist before workers write
            for _, _, _, outpath, _ in jobs:
                outpath.parent.mkdir(parents=True, exist_ok=True)

            with ProcessPoolExecutor(max_workers=workers) as executor:
                future_map = {
                    executor.submit(
                        stitch_single_raster, raster, params, outpath, method
                    ): (image_parent, outpath, meta_row)
                    for image_parent, raster, params, outpath, meta_row in jobs
                }
                for fut in tqdm(as_completed(future_map), total=len(future_map), desc='Stitching images.'):
                    image_parent, outpath, meta_row = future_map[fut]
                    try:
                        ok, _, err = fut.result()
                    except Exception as e:
                        ok, err = False, str(e)
                    if ok:
                        row = meta_row.copy()
                        row['image_path'] = outpath.relative_to(self._stitched_images_path)
                        results_by_parent[image_parent] = row
                        success_counter += 1
                    else:
                        print('Failed stitching of {}: {}'.format(image_parent, err))

        print('Successfully stitched {} / {} images.'.format(success_counter, len(jobs)))

        # Preserve deterministic group order in CSV
        for image_parent, _, _, _, _ in jobs:
            if image_parent in results_by_parent:
                stitched_image_data.append(results_by_parent[image_parent])

        if not stitched_image_data:
            raise RuntimeError("No rasters were successfully stitched.")

        self.stitched_image_data = pd.concat(stitched_image_data).reset_index(drop=True)
        self.stitched_image_data.to_csv(self._stitched_images_path / 'stitched_images.csv', index=False)

    def test_stitching_rotations(self, raster_path: Path, rotations: List[float], acqui_origin: Tuple[bool, bool], outdir: Path):
        """
        Test stitching a specific raster with different rotation parameters.
        
        Args:
            raster_path: Path to the directory containing the raster images
            rotations: List of rotation angles to test
            acqui_ori: Acquisition origin tuple (e.g., (True, False))
            output_dir: Directory to save the stitched images
        """
        # Filter raster data for this specific raster
        raster_path = Path(raster_path) if not isinstance(raster_path, Path) else raster_path
        mask = self.raster_data['image_path_parent'] == raster_path
        df = self.raster_data[mask]
        
        if df.empty:
            raise ValueError(f"No raster data found for {raster_path}")
        
        # Extract parameters
        overlap, width, height, ff_correction = df[['raster_overlap', 'raster_width', 'raster_height', 'apply_ff_correction']].iloc[0]
        width, height = int(width), int(height)
        raster = df['image_path'].to_list()
        
        # Hard-coded size (consistent with stitch_images method)
        SIZE = 1600
        
        # Ensure output directory exists
        outdir.mkdir(parents=True, exist_ok=True)
        
        # Stitch for each rotation
        for rotation in rotations:
            params = rastering.RasterParams(
                overlap, 
                size=SIZE, 
                acqui_ori=acqui_origin, 
                rotation=rotation, 
                dims=(width, height), 
                auto_ff=ff_correction, 
                ff_type='BaSiC'
            )
            
            # Create output path with rotation in filename
            outpath = outdir / f"stitched_rotation_{rotation}.tif"
            
            # Stitch and save
            success, stitched_path, error_msg = stitch_single_raster(raster, params, outpath)
            
            if success:
                print(f"Successfully stitched with rotation {rotation}: {stitched_path}")
            else:
                print(f"Failed to stitch with rotation {rotation}: {error_msg}")

    def test_stitching_overlaps(
        self, 
        raster_path: Path, 
        rotation: float,
        overlaps: List[float], 
        acqui_origin: Tuple[bool, bool], 
        outdir: Path
        ):
        """Test stitching a specific raster with different overlap parameters.
        
        Args:
            raster_path (Path): Path to the directory containing the raster images.
            rotation (float): Rotation angle in degrees to use.
            overlaps (list of float): List of overlap fractions to test.
            acqui_origin (tuple[bool, bool]): Acquisition origin tuple (e.g., (True, False)).
            outdir (Path): Output directory path to save test stitched images.
        """
        # Filter raster data for this specific raster
        raster_path = Path(raster_path) if not isinstance(raster_path, Path) else raster_path
        mask = self.raster_data['image_path_parent'] == raster_path
        df = self.raster_data[mask]
        
        if df.empty:
            raise ValueError(f"No raster data found for {raster_path}")
        
        # Extract parameters
        width, height, ff_correction = df[['raster_width', 'raster_height', 'apply_ff_correction']].iloc[0]
        width, height = int(width), int(height)
        raster = df['image_path'].to_list()
        
        # Hard-coded size (consistent with stitch_images method)
        SIZE = 1600
        
        # Ensure output directory exists
        outdir.mkdir(parents=True, exist_ok=True)
        
        # Stitch for each rotation
        for overlap in overlaps:
            params = rastering.RasterParams(
                overlap, 
                size=SIZE, 
                acqui_ori=acqui_origin, 
                rotation=rotation, 
                dims=(width, height), 
                auto_ff=ff_correction, 
                ff_type='BaSiC'
            )
            
            # Create output path with rotation in filename
            outpath = outdir / f"stitched_overlap_{overlap}.tif"
            
            # Stitch and save
            success, stitched_path, error_msg = stitch_single_raster(raster, params, outpath)
            
            if success:
                print(f"Successfully stitched with overlap {overlap}: {stitched_path}")
            else:
                print(f"Failed to stitch with overlap {overlap}: {error_msg}")


def backgroud_subtract(background_image: np.ndarray, target_image: np.ndarray) -> np.ndarray:
    """Performs pixel-wise background subtraction on target image arrays.

    Args:
        background_image (np.ndarray): Reference dark or background image array.
        target_image (np.ndarray): Target raw or stitched image array.

    Returns:
        np.ndarray: Subtracted and clipped uint16 image array.
    """

    # TODO: figure out why on earth this is hard-coded
    MAX_VALUE = 65535

    subtracted = np.subtract(target_image.astype("float"), background_image.astype("float"))
    subtracted_clipped = np.clip(subtracted, 0, MAX_VALUE).astype("uint16")
    
    return subtracted_clipped


# Per-process cache so each pool worker loads a given background once.
_bg_image_cache: dict = {}


def _get_cached_background(background_path: str) -> np.ndarray:
    """Load a background image, caching within the current process."""
    cached = _bg_image_cache.get(background_path)
    if cached is None:
        cached = io.imread(background_path)
        _bg_image_cache[background_path] = cached
    return cached


def subtract_single_image(
    background_path: Optional[str],
    target_path: str,
    outfile: str,
) -> Tuple[bool, Optional[str]]:
    """Subtract (or copy) a single stitched image to ``outfile``.

    Args:
        background_path: Absolute path to the background TIFF, or ``None`` to
            copy the target unchanged (zero-array fallback).
        target_path: Absolute path to the target TIFF.
        outfile: Absolute path for the output TIFF.

    Returns:
        ``(True, None)`` on success, or ``(False, error_message)`` on failure.
        Failed runs do not write ``outfile``.
    """
    try:
        outfile_path = Path(outfile)
        outfile_path.parent.mkdir(parents=True, exist_ok=True)

        if background_path is None:
            shutil.copy(target_path, outfile_path)
            return True, None

        background_image = _get_cached_background(background_path)
        target_image = io.imread(target_path)
        subtracted_image = backgroud_subtract(background_image, target_image)
        io.imsave(outfile_path, subtracted_image, check_contrast=False)
        return True, None
    except Exception as e:
        return False, str(e)


def _estimate_bgsub_bytes_per_worker(sample_image_path: Path) -> int:
    """Estimate peak RSS per bg-sub worker from on-disk sample size.

    Covers background + target uint16 buffers plus float scratch (~6x file size).
    """
    try:
        file_size = sample_image_path.stat().st_size
    except OSError:
        file_size = 0
    # Floor so auto-sizing still works for tiny / missing samples.
    return max(file_size * 6, 16 * 1024 * 1024)


def parse_lightsource_settings(image_data: pd.DataFrame, colname: str = 'lightsource_settings') -> pd.DataFrame:
    """
    Parses the lightsource_settings column, expands the (stringified) dict into separate columns, 
    and fills missing values appropriately. Returns the updated DataFrame.
    """

    import ast

    # Older imaging.csv files have no lightsource_settings column; nothing to expand.
    if colname not in image_data.columns:
        return image_data

    # Drop NA, get unique settings (strings), convert to dicts
    ls_settings_strings = image_data[colname].dropna().unique().tolist()
    dicts = []
    for s in ls_settings_strings:
        try:
            d = ast.literal_eval(s)
            if isinstance(d, dict):
                dicts.append(d)
        except Exception:
            # skip if not a valid dict string
            continue
    
    # Get all unique keys across all settings
    unique_keys = set()
    for d in dicts:
        unique_keys.update(d.keys())

    # Create empty columns for each unique key if not exist
    for key in unique_keys:
        if key not in image_data.columns:
            image_data[key] = pd.NA

    # Populate the columns for each row
    for idx, row in image_data.iterrows():
        ls_setting = row[colname]
        if pd.isna(ls_setting):
            continue
        try:
            setting_dict = ast.literal_eval(ls_setting)
            if not isinstance(setting_dict, dict):
                continue
        except Exception:
            continue
        for key in unique_keys:
            image_data.at[idx, key] = setting_dict.get(key, pd.NA)

    return image_data


class BackgroundSubtractor:
    """Manages background image matching and subtraction across stitched image datasets.

    Args:
        root_path (str or Path): Experiment root directory path containing `stitched_images/`.
    """

    def __init__(self, root_path: Union[str, Path]):
        """Initializes BackgroundSubtractor with experiment root directory path."""

        self.root_path = Path(root_path) if isinstance(root_path, str) else root_path
        self._stitched_image_path = self.root_path / 'stitched_images'
        self._bgsub_images_path = self.root_path / 'bgsub_images'

        self.stitched_image_data = self.load_stitched_image_data()
        self.bgsub_data = None

    def load_stitched_image_data(self) -> pd.DataFrame:
        """Loads metadata manifest from `stitched_images/stitched_images.csv`.

        Returns:
            pd.DataFrame: Stitched images metadata DataFrame.
        """

        stitched_image_data = pd.read_csv(self._stitched_image_path / 'stitched_images.csv')

        # make absolute image paths
        stitched_image_data['image_path'] = stitched_image_data['image_path'].apply(Path)
        stitched_image_data['image_path'] = stitched_image_data['image_path'].apply(lambda p: self._stitched_image_path / p)

        # parse lightsource settings
        stitched_image_data = parse_lightsource_settings(stitched_image_data)

        return stitched_image_data
    
    def _background_image_check(self, background_images: List[Union[Path, str]]):

        reformatted = []
        for image in background_images:
            image = Path(image) if not isinstance(image, Path) else image
            assert image.exists(), 'Background image not found.'

            mask = self.stitched_image_data['image_path'] == image
            n_images = mask.sum()

            if n_images < 1:
                raise Exception('{} not found in `stitched_images.csv`.'.format(image))
            
            if n_images > 1:
                raise Exception('Duplicate entries for {} found in `stitched_images.csv`.'.format(image))
            
            reformatted.append(image)
            
        return reformatted
    
    def subtract(
            self, 
            background_images: List[Union[Path, str]],
            settings_to_match: List[str] = ['temp', 'hum','setup', 'dname', 'lightsource', 'channel', 'exposure', 'camera_mode', 'binning', 'nosepiece'],
            verbose: bool = True,
            dry_run: bool = False,
            n_workers: Optional[int] = None,
            ):
        """Match backgrounds by acquisition settings and subtract across the dataset.

        Args:
            background_images: Absolute paths to stitched background TIFFs listed in
                ``stitched_images.csv``.
            settings_to_match: Metadata columns used to group images that share a
                background.
            verbose: Print per-image errors on failure.
            dry_run: Build metadata without reading or writing images.
            n_workers: Process pool size. ``None`` auto-sizes from CPU and ~50% RAM;
                ``1`` forces serial subtraction.
        """

        # input sanity check
        background_images = self._background_image_check(background_images)

        bgsub_data = []
        grouped = self.stitched_image_data.groupby(by=settings_to_match, dropna=False)

        for settings, group in grouped:

            # region background image sanity checks

            print('Attempting background subtracting on images with the following settings:')
            print(' | '.join(['{}: {}'.format(setting, value) for setting, value in zip(settings_to_match, settings)]))

            group = group.copy()
            background_path: Optional[Path] = None
            background_mask = group['image_path'].isin(background_images)

            if sum(background_mask) == 0:
                print('No background image found. Subtracting with zero array.')
                group['background_image'] = None
            else:
                background_path = group[background_mask].iloc[0]['image_path']
                print('Using {} as background image'.format(background_path))
                group['background_image'] = background_path
                group = group[~background_mask]

            group = group.reset_index(drop=True)
            group['success'] = True

            # endregion

            if len(group) == 0:
                print('0 / 0 images were successfully background subtracted')
                print()
                bgsub_data.append(group)
                continue

            jobs = []
            for i in range(len(group)):
                target_image_path = group['image_path'].iloc[i]
                outfile = self._bgsub_images_path / target_image_path.relative_to(self._stitched_image_path)
                outfile.parent.mkdir(parents=True, exist_ok=True)
                bg_str = str(background_path) if background_path is not None else None
                jobs.append((i, bg_str, str(target_image_path), str(outfile)))

            bytes_per_worker = _estimate_bgsub_bytes_per_worker(group['image_path'].iloc[0])
            if n_workers is None:
                workers = _auto_n_workers(bytes_per_worker, n_jobs=len(jobs))
            else:
                workers = max(1, int(n_workers))
                avail = _available_ram_bytes()
                if avail is not None and workers * bytes_per_worker > avail * 0.5:
                    print(
                        f"Warning: n_workers={workers} may exceed ~50% available RAM "
                        f"(est. {workers * bytes_per_worker / (1024**2):.0f} MB vs "
                        f"{0.5 * avail / (1024**2):.0f} MB budget)."
                    )

            if dry_run:
                pass
            elif workers <= 1:
                for i, bg_str, target_str, outfile_str in tqdm(jobs, desc='Running background subtraction.'):
                    ok, err = subtract_single_image(bg_str, target_str, outfile_str)
                    if not ok:
                        group.loc[i, 'success'] = False
                        if verbose:
                            print(f"Error background subtracting {target_str}: {err}")
            else:
                print(
                    f"Background subtracting {len(jobs)} images with n_workers={workers} "
                    f"(est. {bytes_per_worker / (1024**2):.1f} MB/worker)."
                )
                with ProcessPoolExecutor(max_workers=workers) as executor:
                    future_map = {
                        executor.submit(subtract_single_image, bg_str, target_str, outfile_str): i
                        for i, bg_str, target_str, outfile_str in jobs
                    }
                    for fut in tqdm(as_completed(future_map), total=len(future_map), desc='Running background subtraction.'):
                        i = future_map[fut]
                        try:
                            ok, err = fut.result()
                        except Exception as e:
                            ok, err = False, str(e)
                        if not ok:
                            group.loc[i, 'success'] = False
                            if verbose:
                                print(f"Error background subtracting {jobs[i][2]}: {err}")

            print("{successes} / {total} images were successfully background subtracted".format(successes=int(group['success'].sum()), total=len(group)))
            print()
            # update failure rows
            group.loc[~group['success'], 'background_image'] = None
            bgsub_data.append(group)

        if not dry_run:

            # format and save the background subtraction dataframe
            self.bgsub_data = pd.concat(bgsub_data, ignore_index=True)
            self.bgsub_data['image_path'] = self.bgsub_data['image_path'].apply(lambda f: f.relative_to(self._stitched_image_path))
            self.bgsub_data['background_image'] = self.bgsub_data['background_image'].apply(lambda f: None if not f else f.relative_to(self._stitched_image_path))
            self.bgsub_data.to_csv(self._bgsub_images_path / 'bgsub_images.csv', index=False)

