import math
import pickle
import time
from tqdm import tqdm

# --- Core scientific stack ---
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from scipy.optimize import minimize
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation as R

from gits.Pi3.pi3.models.pi3 import Pi3
from gits.Pi3.pi3.utils.geometry import depth_edge

from data_storage.data_utils import (
    find_similarity_transform,
    merge_overlapping_depthmaps,
    set_axes_equal,
    stitch_trajectories,
    transforms_to_pose,
    get_aw_c,
)
from data_storage.global_vars import *

class Pi3Wrapper:
    def __init__(self):
        self.initialized = False
        self.tracking_complete = False
        self.scale_corrected = False
        self.gravity_found = False
        self.orientation_corrected = False

        self.rel_traj = None
        self.rel_traj_computed = False
        self.met_traj = None
        self.met_traj_computed = True
        self.depthmaps = None

    def prepare_pi3(self, device="cuda"):      
        if self.initialized:
            raise ValueError("Model already initialized.")

        self.model = Pi3.from_pretrained("yyfz233/Pi3").to(device).eval()
        self.device = device
        self.initialized = True


    def run_pi3_batch(self, input_imgs:np.ndarray):
        """
        Given an array containing input images shape=(N, res, res, 3),
        return a "predictions" object containing:
        prediction["images"] =  
        """
        imgs = self.prepare_tensors(input_imgs).to(self.device)

        with torch.no_grad():
            dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            with torch.amp.autocast("cuda", dtype=dtype):
                predictions = self.model(imgs[None])
        
        predictions["images"] = imgs[None].permute(0, 1, 3, 4, 2)
        predictions["conf"] = torch.sigmoid(predictions["conf"])
        edge = depth_edge(predictions["local_points"][..., 2], rtol=0.03)
        predictions["conf"][edge] = 0.0

        mask = predictions["conf"] <= 0.0  # shape: (B, H, W) or (H, W)
        predictions["points"] = predictions["points"].masked_fill(mask, float('nan'))
        
        # local points is of shape [1, num_frames, downscaled res, downscaled res, 3]

        # remove the local pointcloud
        del predictions["local_points"]

        # we also don't need the rgb images.
        del predictions["images"]

        # Convert tensors to numpy on cpu
        for key in predictions.keys():
            if isinstance(predictions[key], torch.Tensor):
                predictions[key] = predictions[key].cpu().numpy().squeeze(0)
        
        return predictions
    
    def run_pi3(self, input_rgbs:np.ndarray, rgbs_t:np.ndarray, batch_size:int=200, overlap:float=0.5):
        """
        input_rgbs should be of shape (N, res, res, 4), where the fourth layer is
        a semantic view. This semantic view should be one integer, which maps to 
        some semantic label. Any labels included in dynamic_indices will be stored
        seperately, in a time-based representation. other labels are stored in the
        static 3D representation.

        notes on batch size (feel free to update):
        batch size should be deteremined by GPU VRAM, try to go as high as possible,
        we want larger batches for more consistent trajectory/pointcloud stitching.
        NVIDIA 4090 --> batch_size = 200 is ~21GB of VRAM
        """
        N, res, _, _ = input_rgbs.shape
        step = int((1 - overlap) * batch_size)
        total_batches = int(np.ceil((N - batch_size) / step)) + 1

        transformed_trajectories = []
        transformed_timesteps = []
        transformed_depthmaps = []

        prev_depthmaps = None
        
        pbar = tqdm(total=N, desc="Processing with Pi3", unit="frame")

        for i in range(total_batches):
            start_idx = i * step
            end_idx = min(start_idx + batch_size, N)

            predictions = self.run_pi3_batch(input_rgbs[start_idx:end_idx, :, :, 0:3])
            timesteps = rgbs_t[start_idx:end_idx]
            trajectory = predictions["camera_poses"]
            depthmaps = predictions["points"]

            if i == 0:
                # First trajectory defines reference scale and frame
                transformed_trajectories.append(trajectory)
                transformed_timesteps.append(timesteps)
                transformed_depthmaps.append(depthmaps)

                prev_depthmaps = depthmaps
                continue

            # --- Compute similarity transform to align overlapping region ---
            #T_opt, s_opt = find_similarity_transform(trajectory[:step], prev_trajectory[-step:])

            # MODIFY HERE
            # ----------

            # Extract overlapping depthmaps for both batches
            curr_overlap_depths = depthmaps[:step]            # shape: (step, H, W, 3)
            prev_overlap_depths = prev_depthmaps[-step:]      # NOTE: prev_depthmaps must be stored

            # Flatten to point clouds
            Pc = curr_overlap_depths.reshape(-1, 3)
            Pp = prev_overlap_depths.reshape(-1, 3)

            # Compute mask of valid points
            valid_idx = np.where(np.isfinite(Pc).all(axis=1) & np.isfinite(Pp).all(axis=1))[0]

            # Subsample indices
            M = min(200000, len(valid_idx))
            sub_idx = np.random.choice(valid_idx, M, replace=False)

            # Use advanced indexing to get subsample without creating a copy of the full filtered arrays
            Pc_sub = Pc[sub_idx]
            Pp_sub = Pp[sub_idx]

            # Compute optimal similarity transform using point clouds
            T_opt, s_opt = find_similarity_transform(Pc_sub, Pp_sub)
            # ----------

            R_opt = T_opt[:3, :3]
            t_opt = T_opt[:3, 3]

            # Apply transformation and scale
            transformed_trajectory = np.zeros_like(trajectory)
            transformed_depthmap = np.zeros_like(depthmaps)

            for j in range(len(trajectory)):
                transformed_trajectory[j] = T_opt @ trajectory[j]

            
            for k in range(len(depthmaps)):
                pts = depthmaps[k].reshape(-1, 3)
                pts_transformed = (R_opt @ pts.T).T + t_opt
                transformed_depthmap[k] = pts_transformed.reshape(depthmaps.shape[1], depthmaps.shape[2], 3)

            # Store aligned trajectory and timestamps
            transformed_trajectories.append(transformed_trajectory)
            transformed_timesteps.append(timesteps)
            transformed_depthmaps.append(transformed_depthmap)

            prev_depthmaps = transformed_depthmap
            
            # Update progress bar by number of frames processed in this batch
            pbar.update(step)

        print("Finished running pi3")
        # --- Stitch all batches together into continuous trajectory ---
        combined_traj, combined_timesteps = stitch_trajectories(
            transformed_trajectories, step, transformed_timesteps
        )

        # --- Convert to pose format for storage ---
        self.rel_traj = transforms_to_pose(combined_traj, combined_timesteps)
        self.depthmaps = merge_overlapping_depthmaps(transformed_depthmaps, N, batch_size, overlap)

        self.tracking_complete = True

    def prepare_tensors(self, input_imgs:np.ndarray, PIXEL_LIMIT=255000):
        """
        input should be an n x 

        HEAVILY ADAPTED FROM basic.py in /utils of pi3 repo!

        Loads images from a directory or video, resizes them to a uniform size,
        then converts and stacks them into a single [N, 3, H, W] PyTorch tensor.
        """
        sources = [] 

        for frame in input_imgs:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            sources.append(Image.fromarray(rgb_frame))
            
        if not sources:
            print("No images found or loaded.")
            return torch.empty(0)

        #print(f"Found {len(sources)} images/frames. Processing...")

        # Determine a uniform target size for all images based on the first image
        # This is necessary to ensure all tensors have the same dimensions for stacking.
        first_img = sources[0]
        W_orig, H_orig = first_img.size
        scale = math.sqrt(PIXEL_LIMIT / (W_orig * H_orig)) if W_orig * H_orig > 0 else 1
        W_target, H_target = W_orig * scale, H_orig * scale
        k, m = round(W_target / 14), round(H_target / 14)
        while (k * 14) * (m * 14) > PIXEL_LIMIT:
            if k / m > W_target / H_target: k -= 1
            else: m -= 1
        TARGET_W, TARGET_H = max(1, k) * 14, max(1, m) * 14
        #print(f"All images will be resized to a uniform size: ({TARGET_W}, {TARGET_H})")

        # --- 3. Resize images and convert them to tensors in the [0, 1] range ---
        tensor_list = []
        # Define a transform to convert a PIL Image to a CxHxW tensor and normalize to [0,1]
        to_tensor_transform = transforms.ToTensor()
        
        for img_pil in sources:
            try:
                # Resize to the uniform target size
                resized_img = img_pil.resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
                # Convert to tensor
                img_tensor = to_tensor_transform(resized_img)
                tensor_list.append(img_tensor)
            except Exception as e:
                print(f"Error processing an image: {e}")

        if not tensor_list:
            print("No images were successfully processed.")
            return torch.empty(0)

        # Stack the list of tensors into a single [N, C, H, W] batch tensor
        return torch.stack(tensor_list, dim=0)
    
    def compute_g_direction(self, imu_data):
        """
        Used to find and return the direction of gravity, given imu data with gravity intact.

        Takes the average of the worldspace velocity for all processed frames, and finds the direction
        of the largest DC component. imperfect, but fine for post-processing imo.
        """

        if self.gravity_found:
            raise ValueError("Gravity has already been found")
        
        t_i, aw_c = get_aw_c(imu_data, self.rel_traj, T_rgb_imu)
        mean_accel = np.mean(aw_c, axis=0)

        if np.abs(np.linalg.norm(mean_accel) - GRAVITY_MAGNITUDE) > 2.0:
            raise ValueError("Gravity estimation is very wrong... Is gravity already removed?")      

        self.grav_dir = mean_accel/np.linalg.norm(mean_accel)
        self.gravity_found = True


    def correct_orientation(self):
        """
        Use this to correct the input traj so that grav_dir is equal to -z, and the initial facing of the camera
        dictates the x axis direction.

        takes the component of the initial camera z (so, projected forward out of the camera) which is orthog to
        the gravity vector, and considers that the +x. Then, get +y with the cross product between gravity and
        the new x direction. sets the corrected trajectory, and the R_ref used to achieve this rotation.

        does not return, because edits class members.
        """
        if not self.gravity_found:
            raise ValueError("Gravity has not yet been found. Call wrapper.compute_g_direction()")

        first_pose = R.from_quat(self.met_traj[0, 4:8]).as_matrix()
        z0 = first_pose[:, 2]  # z-axis of first pose

        # Project z0 onto plane perpendicular to gravity
        x_hat = z0 - np.dot(z0, self.grav_dir) * self.grav_dir
        x_hat /= np.linalg.norm(x_hat)

        # Define new axes
        z_hat = self.grav_dir 
        y_hat = np.cross(z_hat, x_hat)

        # Re-orthogonalize just in case
        y_hat /= np.linalg.norm(y_hat)
        x_hat = np.cross(y_hat, z_hat)
        x_hat /= np.linalg.norm(x_hat)
        z_hat /= np.linalg.norm(z_hat)

        # Build rotation matrix for reference frame
        R_ref = np.stack([x_hat, y_hat, z_hat], axis=1)  # columns = new axes

        # Transform translations
        translations = self.met_traj[:, 1:4]

        t_ref = translations[0]
        translations_new = (translations - t_ref) @ R_ref  # origin at first pose

        # Transform rotations
        rot_mats = R.from_quat(self.met_traj[:, 4:8]).as_matrix()
        rot_mats_new = R_ref.T @ rot_mats
        quats_new = R.from_matrix(rot_mats_new).as_quat()

        # New trajectory array: [t, x', y', z', qx, qy, qz, qw]
        traj_new = np.hstack([self.met_traj[:, 0:1], translations_new, quats_new])

        self.met_traj = traj_new # update metric trajectory to reflect real world space.
        self.R_ref = R_ref # store this to convert the depthmaps to world space in the future
        self.t_ref = t_ref
        self.orientation_corrected = True

    def correct_scale(self, imu_data: np.ndarray, Ti_c: np.ndarray, t_bounds:list, batch_len:float=4):
        """
        convert self.rel_traj and the stored pointmaps to se3 from sim3 using imu data to establish scale.

        imu data format: timestep, gyro_x, gyro_y, gyro_z, accel_x, accel_y, accel_z
        """
    
        if not self.tracking_complete:
            raise ValueError("Tracking must first be performed.")
        print("Scale Correction Initiated")
        scales = []
        acc_mags = []
        prev_t = t_bounds[0]
        batches = int(np.ceil((t_bounds[1]-t_bounds[0])/batch_len))
        # TODO: good opportunity for paralellization
        for i in range(batches):
            ts = time.time()
            next_t = min(prev_t + batch_len, t_bounds[1])

            imu_window = imu_data[(imu_data[:, 0] > prev_t) & (imu_data[:, 0] < next_t)]
            traj_window = self.rel_traj[(self.rel_traj[:, 0] > prev_t) & (self.rel_traj[:, 0] < next_t)]
            print(imu_window.shape, traj_window.shape)
            x_opt = self.optimize_batch(traj_window, imu_window, Ti_c, debug=True)
        
            scales.append(x_opt[0])
            acc_mags.append(np.sum(np.linalg.norm(imu_data[:, 4:7], axis=1)))


            prev_t = next_t
            tf = time.time()

            print("optimal scale for batch " + str(i) + ": " + str(x_opt[0]) + "  Time taken to optimize (s): " + str(int(tf-ts)) + "s")
        
        # first we fix the trajectories
        dist_weights = np.array(acc_mags) / np.sum(acc_mags)
        print("dist weights:", dist_weights)
        print("scales:", scales)
        self.s = dist_weights @ scales
        print("scale produced:", self.s)
        #self.s = np.mean(scales) # TODO there should be a better method than averaging scales.
        # could get confidence based on optimal value? Or just take mean of median 63%
        self.met_traj = self.rel_traj.copy()
        self.met_traj[:, 1:4] *= self.s 

        print("AVERAGE OPTIMAL SCALE: " + str(self.s))

        # then we fix the depthmaps
        if self.depthmaps is not None:
            self.depthmaps *= self.s

        self.scale_corrected = True
        
    def optimize_batch(self, traj_slice:np.ndarray, imu_slice: np.ndarray, Ti_c: np.ndarray, debug:bool=False):
        # Number of parameters
        # x[0]       -> scale
        # x[1:7]    -> IMU bias (angular 0:3, linear 3:6)
        # x[7:10] -> initial velocity
        # Optionally, you could include initial camera states if desired

        def objective(x, vis_output=False):
            scale = x[0]
            bias = x[1:7]

            # Get IMU linear acceleration in camera/world frame
            t_i, aw_c = get_aw_c(imu_slice, traj_slice, Ti_c, g_dir=self.grav_dir, bias=bias)

            # Simple integration of acceleration to estimate camera position
            dt_i = np.diff(t_i)
            v_hat = np.zeros((len(dt_i)+1, 3))
            p_hat = np.zeros((len(dt_i)+1, 3))

            v_0 = x[7:10]
            v_hat[0] = v_0
            for k in range(len(dt_i)):
                v_hat[k+1] = v_hat[k] + aw_c[k] * dt_i[k]
                p_hat[k+1] = p_hat[k] + v_hat[k] * dt_i[k] + 0.5 * aw_c[k] * dt_i[k]**2

            # Interpolate IMU-integrated positions to camera timestamps
            interp_func = interp1d(t_i, p_hat, axis=0, kind='linear', fill_value='extrapolate')
            p_hat_sync = interp_func(traj_slice[:, 0])

            # Scale measured trajectory
            p_c = (traj_slice[:, 1:4]-traj_slice[0, 1:4]) * scale

            # Compute position errors
            error = p_hat_sync - p_c  # shape (N, 3)
            loss = np.mean(error**2) 

            if vis_output:
                fig = plt.figure(figsize=(10, 8))
                ax = fig.add_subplot(111, projection='3d')

                # Draw trajectory lines connecting consecutive points
                ax.plot(p_hat_sync[:, 0], p_hat_sync[:, 1], p_hat_sync[:, 2],
                        color='black', linewidth=1.5, label='IMU-integrated')
                ax.plot(p_c[:, 0], p_c[:, 1], p_c[:, 2],
                        color='red', linewidth=1.5, label='Scaled camera')

                # Draw lines connecting corresponding points
                for i in range(p_hat_sync.shape[0]):
                    xs = [p_hat_sync[i, 0], p_c[i, 0]]
                    ys = [p_hat_sync[i, 1], p_c[i, 1]]
                    zs = [p_hat_sync[i, 2], p_c[i, 2]]
                    ax.plot(xs, ys, zs, color='blue', linewidth=0.8, alpha=0.6)

                ax.legend()
                set_axes_equal(ax)

            return loss

        constraints = []

        bounds = [(0.1, 10)] + [(-0.03, 0.03)]*3 + [(-0.2, 0.2)]*3 + [(-2.0, 2.0)]*3

        # init guess
        x0 = np.hstack([1.0, np.zeros(6), np.zeros(3)])

        # formulate optimization problem
        res = minimize(
            objective,
            x0,
            method='SLSQP',
            constraints=constraints,
            bounds=bounds,
            options={'disp': True, 'maxiter': 200}
        )

        if debug:
            print("\n--- Optimization Result ---")
            print(f"Success: {res.success}")
            print(f"Status: {res.message}")
            print(f"Objective value: {res.fun:.6f}")
            print(f"Optimal x: {res.x}")
            objective(res.x, True)

        return res.x
    
    def save(self, file_path: str):
        """
        Save this Pi3Wrapper object.
        Creates:
          - <file_path>.pi3   (pickle for all metadata and trajectories)
          - <file_path>_depths.npz (compressed npz for depthmaps)
        """
        # --- Save depthmaps separately if they exist ---
        if self.depthmaps is not None:
            np.savez_compressed(file_path + "_depths.npz", depthmaps=self.depthmaps)

        # --- Temporarily remove large arrays before pickling ---
        depthmaps = self.depthmaps
        model = self.model
        device = self.device 
        initialized = self.initialized 

        self.depthmaps = None
        self.model = None
        self.device = None
        self.initialized = False

        # --- Save class metadata ---
        with open(file_path + ".pi3", "wb") as f:
            pickle.dump(self, f)

        # --- Restore arrays in memory ---
        self.depthmaps = depthmaps
        self.model = model
        self.device = device
        self.initialized = initialized

    @staticmethod
    def load(file_path: str, device:str="cuda"):
        """
        Load a Pi3Wrapper object.
        """
        # Load metadata
        with open(file_path + ".pi3", "rb") as f:
            wrapper = pickle.load(f)

        # Load depthmaps if available
        try:
            with np.load(file_path + "_depths.npz") as data:
                wrapper.depthmaps = data["depthmaps"]
        except FileNotFoundError:
            wrapper.depthmaps = None

        wrapper.prepare_pi3(device)

        return wrapper
