# Class intended to manage aria data objects, with functions for quick testing and data extraction
# --- Standard library ---
import os
import time
import pickle
from tqdm import tqdm

# --- Core scientific stack ---
import numpy as np
import torch
import imageio
from scipy.signal import butter, filtfilt
import cv2
from scipy.spatial.transform import Rotation as R

# --- Project Aria SDK ---
from projectaria_tools.core import data_provider
from projectaria_tools.core.sensor_data import TimeDomain

# --- Project imports ---
from data_storage.global_vars import *
from data_storage.scene_representation import Scene
from data_storage.data_utils import generate_rectify_maps, rectify_image, overlay_semantic_colors

class PyAria:
    def __init__(self):
        self.scene_obj: Scene | None = None
        self.scene_obj_loaded = False

        # rgbs data is N x 1408 x 1408 x 4
        #     depth data is difficult to store in a uint8, so is managed seperately as f32.
        #     s layer is values 0 -> # of semantic channels - 1
        self.rgbs_data = None
        self.rgbs_t = None
        self.rgbs_data_loaded = False

        self.imu_data = None
        self.imu_data_loaded = False
        
        # trajectory data is a f32 array with: 
        #     t, px, py, pz, q_r, q_x, q_y, q_z 

        self.trajectory_data = None
        self.trajectory_data_loaded = False

        self.rgbs_res = None

    def get_trajectory(self, t_bounds:tuple):
        """
        Extract trajectory between the two given time bounds, in seconds.
        Returns a view by using numpy slicing.
        """
        if not self.trajectory_data_loaded:
            raise ValueError("Please load trajectory data.")
        
        t_min, t_max = t_bounds

        # First column is time
        time = self.trajectory_data[:, 0]

        i_min = np.searchsorted(time, t_min, side="left")
        i_max = np.searchsorted(time, t_max, side="right")

        return self.trajectory_data[i_min:i_max]

    def get_rgbs_frames(self, t_bounds:tuple, rgb_on:bool=True, sem_on:bool=True):
        """
        Extract a batch of image frames between the two given time bounds from the loaded memmap.

        output is shape [time, height, width, channel count]

        rgb_on and sem_on are used to toggle output of rgb and semantic data (respectively)

        Returns a view by using numpy slicing.
        """

        if not self.rgbs_data_loaded:
            raise ValueError("RGBS data not loaded.")
        
        t_min, t_max = t_bounds

        # First column is time

        i_min = np.searchsorted(self.rgbs_t, t_min, side="left")
        i_max = np.searchsorted(self.rgbs_t, t_max, side="right")

        if rgb_on and sem_on:
            return self.rgbs_t[i_min:i_max], self.rgbs_data[i_min:i_max]
        
        elif rgb_on and not sem_on:
            return self.rgbs_t[i_min:i_max], self.rgbs_data[i_min:i_max, :, :, 0:3]
        
        elif not rgb_on and sem_on:
            return self.rgbs_t[i_min:i_max], self.rgbs_data[i_min:i_max, :, :, 3]
        
        else:
            raise ValueError("At least one flag must be true.")
    
    def get_imu(self, t_bounds:tuple):
        """
        Extract a batch of imu readings between two given time bounds from the loaded memmap.

        Returns a view by using numpy slicing.
        """
        if not self.imu_data_loaded:
            raise ValueError("IMU data not loaded.")
        
        t_min, t_max = t_bounds

        # First column is time
        i_min = np.searchsorted(self.imu_data[:, 0], t_min, side="left")
        i_max = np.searchsorted(self.imu_data[:, 0], t_max, side="right")

        return self.imu_data[i_min:i_max]
        
    def get_local_map(self, t_val:float, max_dist:float):
        """
        For a given time value, grab a section of the stored scene representation, in a certain range around the current position.
        
        3D scene representation is essentially a dict mapping to a np array of either floats or bools.
        """
        if not self.scene_obj_loaded:
            raise ValueError("Map object not yet loaded.")
        
        center = self.get_trajectory((t_val, t_val))
        return self.scene_obj.take_submap_sphere(center, max_dist)


    def recompute_semantics(self, gsam2_wrapper, label_array:list, batch_size:int=1):
        """
        Use GSAM2 to create masks for image frames. Writes directly to self.rgbs_data.

        gsam2_wrapper should be a reference to a constructed, initialized GSAM2 wrapper.
        label_array is of the following format:
        [("tagA. tagB. tagC.", BOX_THRESH, TEXT_THRESH), (...), ...]
        where BOX_THRESH is the cutoff to draw a box around a region (from gdino)
        and TEXT_THRESH is the cutoff when shading pixels within that region of interest.
        """
        if not self.rgbs_data_loaded:
            raise ValueError("RGB/S data not loaded.")

        num_frames = self.rgbs_data.shape[0]
        num_iters = int(np.ceil(float(num_frames)/float(batch_size)))

        
        pbar = tqdm(total=num_iters * batch_size, desc="Segmenting image frames", unit="frame")

        for i in range(num_iters):
            #ts = time.time()
            if i == num_iters - 1:
                batch = self.rgbs_data[i*batch_size:, :, :, 0:3].copy()
                self.rgbs_data[i*batch_size:, :, :, 3] = 0
            else:
                batch = self.rgbs_data[i*batch_size:(i+1)*batch_size, :, :, 0:3].copy()
                self.rgbs_data[i*batch_size:(i+1)*batch_size, :, :, 3] = 0
                
            label_masks = gsam2_wrapper.segment_batch_images_2(batch, 
                                                label_array,
                                                overwrite=True)
            
            for j in range(len(label_masks)):
                self.rgbs_data[i*batch_size + j, :, :, 3] = label_masks[j]

            # Store back (optional if `existing` is a view, but explicit is safer)
            #self.rgbs_data[i * batch_size + j, :, :, 3] = existing
            #tf = time.time()

            #print("segmented batch, fps: " + str(batch_size/(tf-ts)/len(label_array)))
            pbar.update(batch_size)
        
        pbar.close()
    def get_time_bounds(self):
        """
        For all available data streams, find the smallest and largest timestamps. Then the user
        can work with easier stamp numbers.
        """
        t_0 = np.inf
        t_N = 0

        if self.imu_data_loaded:
            t_0 = min(t_0, self.imu_data[0, 0])
            t_N = max(t_N, self.imu_data[-1, 0])

        if self.rgbs_data_loaded:
            t_0 = min(t_0, self.rgbs_t[0])
            t_N = max(t_N, self.rgbs_t[-1])

        if self.trajectory_data_loaded:
            t_0 = min(t_0, self.rel_trajectory_data[0, 0])
            t_N = max(t_N, self.rel_trajectory_data[-1, 0])

        return t_0, t_N
    
    def filter_imu_data(self, cutoff_freq:float=50.0):
        """
        Returns a filtered version of the imu data stored within the class. specify cutoff frequency for the
        lowpass filter
        """
        if not self.imu_data_loaded:
            raise ValueError("IMU data not loaded!")
        
        imu_slice = self.imu_data.copy()

        # Sampling rate of IMU (Hz) — compute from timestamps
        t_i = imu_slice[:, 0]
        dt_i = np.diff(t_i)
        fs = 1 / np.mean(dt_i)  # approximate sampling frequency

        # Low-pass filter parameters
        cutoff = 50  # Hz
        order = 4
        b, a = butter(order, cutoff / (0.5 * fs), btype='low', analog=False)

        # Apply filter to gyro and accel channels
        imu_slice[:, 1:4] = filtfilt(b, a, imu_slice[:, 1:4], axis=0)
        imu_slice[:, 4:7] = filtfilt(b, a, imu_slice[:, 4:7], axis=0)

        return imu_slice
    

    def make_panorama(self, time_idx:int=0, center:np.ndarray=None, pose:np.ndarray=None, width=360, height=180, mode="all", max_dist:float=4.0):
        """
        Generate a 2D panoramic (equirectangular) projection of the Scene.

        Args:
            time_idx: frame index
            center: 3D position (x, y, z) of the viewpoint. Defaults to scene.origin.
            pose: quat, standard scipy order.
            width: Width of the output panorama.
            height: Height of the output panorama.
            mode: 'color', 'occupancy', 'semantic', or 'all'
                    'all' has layers: [depth, r, g, b, s]
                    one label is assigned for semantics per pixel.
            max_distance: distance past which to stop checking points, and just leave it empty.

        Returns:
            pano_img: np.ndarray (H, W, 3) for color or (H, W) for grayscale occupancy
        """
        if not self.scene_obj_loaded:
            raise ValueError("Please load scene obj before panorama.")
        if not self.trajectory_data_loaded:
            raise ValueError("Please load traj data before panorama.")

        if center is None:
            center = self.trajectory_data[time_idx, 1:4]
        if pose is None:
            pose = self.trajectory_data[time_idx, 4:8]


        gravity = np.array([0, 0, 1])
        R_t = R.from_quat(pose).as_matrix()
        pose_z = R_t[:, 2]

        # remove the z component from camera z axis, this should be center of panorama.
        center_vec = pose_z - gravity*np.dot(pose_z, gravity)
        center_vec /= np.linalg.norm(center_vec)

        # now find the number of radians by which this vector is rotated from +x axis of the voxel space:
        # compute angle from +x axis in voxel space
        angle = np.arctan2(center_vec[1], center_vec[0])  # atan2(y, x)
        # convert angle to fraction of width
        shift_frac = angle / (2 * np.pi)
        # convert to integer column shift
        col_shift = int(shift_frac * width)

        pano = self.scene_obj.make_panorama_numba(time_idx, center, max_dist = max_dist)
    
        pano = np.roll(pano, -col_shift, axis=1)
        pano = pano[:, ::-1, :]

        return pano
    
    def save(self, file_path:str):
        """
        Save all object data to file, with compression
        """
        rgbs_memmap = self.rgbs_data
        rgbs_t_memmap = self.rgbs_t
        imu_memmap = self.imu_data
        scene_obj = self.scene_obj

        self.imu_data_loaded = False
        self.rgbs_data_loaded = False
        self.scene_obj_loaded = False

        del self.rgbs_data
        del self.rgbs_t
        del self.imu_data
        del self.scene_obj

        with open(file_path + ".pyaria", "wb") as f:
            pickle.dump(self, f)

        self.rgbs_data = rgbs_memmap
        self.rgbs_t = rgbs_t_memmap
        self.imu_data = imu_memmap
        self.scene_obj = scene_obj
        
        self.imu_data_loaded = True
        self.rgbs_data_loaded = True
        self.scene_obj_loaded = True

    @staticmethod
    def load(file_path:str):
        """
        Load data from file.
        """

        pyaria_path = file_path + ".pyaria"

        with open(pyaria_path, "rb") as f:
            obj = pickle.load(f)

        if type(obj) != PyAria:
            raise TypeError("Loaded object of incorrect type!")

        # Reset load flags
        obj.imu_data_loaded = False
        obj.rgbs_data_loaded = False
        obj.scene_obj_loaded = False

        # Auto-load RGB memmap
        rgbs_path = file_path + "_rgbs.dat"
        if os.path.exists(rgbs_path):
            obj.load_rgbs_data(file_path)

        # Auto-load IMU memmap
        imu_path = file_path + "_imu.dat"
        if os.path.exists(imu_path):
            obj.load_imu_data(file_path)

        # Auto-load Scene object
        scene_path = file_path + ".scene"
        if os.path.exists(scene_path):
            obj.load_scene(file_path)

        return obj
        
    
    def load_trajectory(self, pi3_wrapper):
        """
        Loads the computed metric trajectory from a given pi3 wrapper.
        """
        if not pi3_wrapper.orientation_corrected:
            raise ValueError("Please finish metric trajectory computation before loading trajectory.")
        
        self.trajectory_data = pi3_wrapper.met_traj
        self.trajectory_data_loaded = True
    
    def load_scene(self, path:str):
        """
        Given a path to a saved scene, load it and add a reference to this class.
        """
        self.scene_obj = Scene.load(path)
        self.scene_obj_loaded = True

    def load_rgbs_data(self, path:str):
        """
        Load image data (stored as a 4D numpy array, where dim 0 is time, 1 and 2 are image y, x, dim 3 is rgbs values)

        image data is stored as a memmap, this establishes a reference to it.
        """
        self.rgbs_data = np.memmap(path + "_rgbs.dat", dtype=np.uint8, mode="r+")
        self.rgbs_data = self.rgbs_data.reshape(-1, self.rgbs_res[0], self.rgbs_res[1], 4)
        t_path = path + "_rgbs_t.dat"
        
        self.rgbs_t = np.memmap(t_path, dtype=np.float32, mode="r+")

        self.rgbs_data_loaded = True

    def load_imu_data(self, path:str):
        """
        Load imu data (stored as a 2D numpy array, where dim 0 is time, 1 is timestep, gyro (3), accel (3))

        image data is stored as a memmap, this establishes a reference to it.
        """
        self.imu_data = np.memmap(path + "_imu.dat", dtype=np.float32, mode="r+")
        self.imu_data = self.imu_data.reshape(-1, 7)

        self.imu_data_loaded = True
    
    def load_from_VRS(self, vrs_path:str, memmap_prefix:str, rgbs_res:tuple):
        """
        load data from the aria vrs format. data is written directly to the memmaps.

        Seperate memmaps are used for trajectory data, rgbs data, and depth data.

        In practice, you should only really use this when you're actively working with a dataset,
        when finished, it is best to delete all memmaps, as the vrs stores data more efficiently
        """
        provider = data_provider.create_vrs_data_provider(vrs_path + ".vrs")
        N_imu = provider.get_num_data(provider.get_stream_id_from_label("imu-right"))
        N_rgb = provider.get_num_data(provider.get_stream_id_from_label("camera-rgb"))

        self.rgbs_res = rgbs_res
        # pre allocate memmaps:
        self.imu_data = np.memmap(memmap_prefix + "_imu.dat", dtype=np.float32, mode="w+", shape=(N_imu, 7))
        self.rgbs_data = np.memmap(memmap_prefix + "_rgbs.dat", dtype=np.uint8, mode="w+", shape=(N_rgb, rgbs_res[0], rgbs_res[1], 4))

        self.rgbs_t = np.memmap(memmap_prefix + "_rgbs_t.dat", dtype=np.float32, mode="w+", shape=(N_rgb))
        map1, map2 = generate_rectify_maps(np.zeros((1408, 1408)), K_rgb, D_rgb)

        i_rgb = 0
        i_imu = 0

        for stream_label in ["camera-rgb", "imu-right"]:
            
            stream_id = provider.get_stream_id_from_label(stream_label)
            msg_count = provider.get_num_data(stream_id)

            print(f"Processing stream label: {stream_label}, with a total of {msg_count} messages...")
            
            # TODO: add eyetracking support
            for i in range(msg_count):
                if stream_label == "camera-rgb":
                    # get image data and timestamp
                    image_data =  provider.get_image_data_by_index(stream_id, i)
                    device_time = float(image_data[1].capture_timestamp_ns)/(10**9)

                    image_array = image_data[0].to_numpy_array()

                    image_array = np.rot90(image_array, -1)

                    image_array = rectify_image(image_array, map1, map2)
                    
                    # Make contiguous
                    image_array = np.ascontiguousarray(image_array)

                    

                    self.rgbs_data[i_rgb, :, :, 0:3] = cv2.resize(image_array, rgbs_res)
                    self.rgbs_t[i_rgb] = device_time

                    i_rgb += 1
                    
                elif stream_label == "imu-right":
                    imu_data = provider.get_imu_data_by_index(stream_id, i)
                    device_time = float(imu_data.capture_timestamp_ns)/(10**9)
                    accel = imu_data.accel_msec2  # (x, y, z)
                    gyro = imu_data.gyro_radsec     # (x, y, z)
                    new_row = [device_time] + gyro + accel
                    
                    self.imu_data[i_imu, :] = new_row
                    i_imu += 1

        self.imu_data_loaded = True
        self.rgbs_data_loaded = True

    def wipe_memmaps(self, memmap_prefix: str):
        """
        Used when work is done, to wipe all computed memmaps.
        """
        raise NotImplementedError()

    def write_rgb_to_mp4(self, t_bounds: tuple, out_path: str, fps: int = 20, codec: str = "libx264"):
        """
        Write a numpy RGB array or stack of RGB arrays to an MP4.

        Args:
            arr: np.ndarray
                - If shape is (H, W, 3): a single RGB image (values uint8 [0..255] or float [0..1]).
                - If shape is (N, H, W, 3): a stack of N RGB frames.
                Color channel order must be RGB.
            out_path: str
                Output filename (should end with .mp4).
            fps: int
                Frames per second for the output file.
            duration_s: float
                If `arr` is a single image, number of seconds the image will be repeated in the video.
            codec: str
                ffmpeg codec to use (default: libx264). Requires ffmpeg installed.

        Returns:
            None (writes the file to disk)
        """
        # Basic checks
        if not out_path.lower().endswith(".mp4"):
            raise ValueError("out_path should end with .mp4")

        t_arr, arr = self.get_rgbs_frames(t_bounds, sem_on = False)
        if arr.ndim == 3:
            # single image -> convert to (N, H, W, 3) by repetition
            H, W, C = arr.shape
            if C != 3:
                raise ValueError("Expected last dim 3 (RGB).")
            n_frames = max(1, int(round(fps * (t_bounds[1] - t_bounds[0]))))
            frames = np.repeat(arr[np.newaxis, ...], n_frames, axis=0)

        elif arr.ndim == 4:
            frames = arr
            n_frames, H, W, C = frames.shape
            if C != 3:
                raise ValueError("Expected last dim 3 (RGB).")
        else:
            raise ValueError("arr must have shape (H,W,3) or (N,H,W,3).")

        # Convert to uint8 [0..255] if needed
        if frames.dtype == np.float32 or frames.dtype == np.float64:
            # assume normalized [0..1]
            frames = np.clip(frames, 0.0, 1.0)
            frames = (frames * 255.0).astype(np.uint8)
        elif frames.dtype != np.uint8:
            frames = frames.astype(np.uint8)

        # Ensure contiguous and correct shape/order
        frames = np.ascontiguousarray(frames)

        # Use imageio-ffmpeg writer
        # -pix_fmt yuv420p ensures broad player compatibility
        ff_params = ["-pix_fmt", "yuv420p"]
        writer = imageio.get_writer(out_path, fps=fps, codec=codec, ffmpeg_params=ff_params)

        try:
            for i, f in enumerate(frames):
                # imageio expects HxWx3 RGB as uint8
                writer.append_data(f)
        finally:
            writer.close()

        # sanity check
        if not os.path.exists(out_path):
            raise RuntimeError(f"Failed to write {out_path}")

        print(f"Wrote {n_frames} frames ({H}x{W}) to {out_path} at {fps} FPS.")
