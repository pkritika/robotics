# --- Core scientific stack ---
import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.ndimage import zoom
from scipy.spatial.transform import Rotation as R, Slerp
from numba import njit, prange

# --- Visualization utilities ---
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (used implicitly by 3D plots)

# --- Project imports ---
from data_storage.global_vars import *

def rectify_image(img: np.ndarray, map1: np.ndarray, map2: np.ndarray):
    """
    Rectify (undistort) an image from a pinhole-equidistant (fisheye) camera.
    
    Args:
        img: Distorted fisheye image.
        map1: x map to undistort
        map2: y map to undistort
    
    Returns:
        Rectified (undistorted) image.
    """
    rectified = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_CONSTANT)

    return rectified


def generate_rectify_maps(img: np.ndarray, K: np.ndarray, D: np.ndarray):
    """
    Rectify (undistort) an image from a pinhole-equidistant (fisheye) camera.
    
    Args:
        img: Distorted fisheye image.
        K: Camera matrix (3x3).
        D: Distortion coefficients (k1, k2, k3, k4).
    
    Returns:
        Rectified maps used to undistort image.
    """
    h, w = img.shape[:2]
    
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        K, D, np.eye(3), K, (w, h), cv2.CV_16SC2
    )

    return map1, map2


def find_similarity_transform(TA:np.ndarray, TB:np.ndarray, verbose=True):
    """
    This function is generated, and is an implementation of the Kabsch-Umeyama problem,
    with an extension to incorporate the average poses.
    Intended use is to provide the poses of just the corresponding sections, then apply the resultant transform to all data.

    Estimate the optimal global similarity transform between two
    corresponding sets of 4x4 poses (SE(3) matrices).
    
    Args:
        TA: (N, 3) array of source points
        TB: (N, 3) array of target points
        
    Returns:
        T_opt: (4, 4) optimal similarity transform matrix
               (maps poses in A → B, i.e. TB ≈ T_opt @ [TA * s])
        s:     scalar scale factor
    """

    assert TA.shape == TB.shape
    N = TA.shape[0]

    # --- Compute centroids ---
    centroid_A = TA.mean(axis=0)
    centroid_B = TB.mean(axis=0)

    # --- Remove centroids ---
    AA = TA - centroid_A
    BB = TB - centroid_B

    # --- Covariance ---
    H = (AA.T @ BB) / N

    # --- SVD ---
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Handle reflection
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = Vt.T @ U.T

    # --- Scale ---
    var_A = (AA ** 2).sum() / N
    s = S.sum() / var_A

    # --- Translation ---
    t = centroid_B - s * (R @ centroid_A)

    # --- Build homogeneous transform ---
    T = np.eye(4)
    T[:3, :3] = R * s  # scale is embedded directly
    T[:3, 3] = t

    if verbose:
        TA_transformed = (R * s) @ TA.T + t.reshape(3,1)
        TA_transformed = TA_transformed.T
        err = np.linalg.norm(TA_transformed - TB, axis=1).mean()
        print(f"mean error = {err:.6f}, scale = {s:.6f}")

    return T, s

def stitch_trajectories(trajectories, step, timesteps):
    """
    Combine multiple overlapping trajectories into one continuous trajectory.
    
    Args:
        trajectories: list of numpy arrays of shape (N_i, 4, 4)
                      each represents a trajectory as SE(3) transforms
        step: int, number of overlapping frames between consecutive trajectories
    
    Returns:
        combined: numpy array of shape (sum(N_i - step*(i>0)), 4, 4)
                  combined trajectory with blended positions & rotations
    """
    if len(trajectories) == 0:
        return np.zeros((0, 4, 4)), np.zeros((0,))

    combined_traj_list = []
    combined_time_list = []

    prev_traj = trajectories[0].copy()
    prev_time = timesteps[0].copy()
    combined_traj_list.append(prev_traj)
    combined_time_list.append(prev_time)

    for i in range(1, len(trajectories)):
        curr_traj = trajectories[i].copy()
        curr_time = timesteps[i].copy()

        # --- Blend overlapping region ---
        blended = np.zeros((step, 4, 4))
        blended_time = np.zeros(step)
        for j in range(step):
            alpha = j / (step - 1)

            # Linear interpolation of timestamps
            blended_time[j] = (1 - alpha) * prev_time[-step + j] + alpha * curr_time[j]

            # Translation: linear blend
            blended[j, :3, 3] = (1 - alpha) * prev_traj[-step + j, :3, 3] + alpha * curr_traj[j, :3, 3]

            # Rotation: normalized linear quaternion interpolation (nlerp)
            rot_prev = R.from_matrix(prev_traj[-step + j, :3, :3])
            rot_curr = R.from_matrix(curr_traj[j, :3, :3])
            q_prev = rot_prev.as_quat()
            q_curr = rot_curr.as_quat()
            q_blend = (1 - alpha) * q_prev + alpha * q_curr
            q_blend /= np.linalg.norm(q_blend)
            blended[j, :3, :3] = R.from_quat(q_blend).as_matrix()
            blended[j, 3, :] = [0, 0, 0, 1]

        # --- Concatenate previous non-overlapping part + blended region ---
        combined_traj_list[-1] = np.vstack([combined_traj_list[-1][:-step], blended])
        combined_time_list[-1] = np.hstack([combined_time_list[-1][:-step], blended_time])

        # --- Append non-overlapping part of current trajectory ---
        combined_traj_list.append(curr_traj[step:])
        combined_time_list.append(curr_time[step:])

        prev_traj = curr_traj
        prev_time = curr_time

    # --- Stack final outputs ---
    combined_traj = np.vstack(combined_traj_list)
    combined_time = np.hstack(combined_time_list)

    return combined_traj, combined_time

def merge_overlapping_depthmaps(depthmaps: list, N: int, batch_size: int, overlap: float):
    """
    Merge overlapping depthmaps (local frame) by averaging per-pixel values 
    for repeated frames across batches, ignoring invalid (negative) depths.

    Args:
        depthmaps: list of np.ndarrays, each (B, H, W, 3) or (B, H, W)
        N: total number of frames
        batch_size: number of frames per batch
        overlap: fractional overlap between batches (0–1)
    
    Returns:
        merged_depths: np.ndarray of shape (N, H, W, 3) (or (N, H, W) if scalar depth)
    """
    H, W = depthmaps[0].shape[1:3]
    channels = 3 if depthmaps[0].ndim == 4 else 1

    step = int((1 - overlap) * batch_size)
    merged_depths = np.zeros((N, H, W, channels), dtype=np.float32)
    counts = np.zeros((N, H, W, 1), dtype=np.int32)

    for i, dm in enumerate(depthmaps):
        start_idx = i * step
        end_idx = start_idx + dm.shape[0]

        # Handle both 3D and 4D depthmaps
        dm = dm[..., None] if dm.ndim == 3 else dm

        # Mask out invalid (negative) depths
        valid_mask = (~np.isnan(dm[..., :1])).astype(np.int32)

        merged_depths[start_idx:end_idx] += dm * valid_mask
        counts[start_idx:end_idx] += valid_mask

    # Avoid division by zero
    counts[counts == 0] = 1
    merged_depths /= counts

    if channels == 1:
        merged_depths = merged_depths.squeeze(-1)
    return merged_depths

def transforms_to_pose(T: np.ndarray, timesteps:np.ndarray) -> np.ndarray:
    """
    Convert a batch of N 4x4 transformation matrices into N pose vectors [x, y, z, qx, qy, qz, qw].

    Args:
        T (np.ndarray): Array of shape (N, 4, 4) representing homogeneous transforms.

    Returns:
        np.ndarray: Array of shape (N, 8) where each row is [t, x, y, z, qx, qy, qz, qw].
    """
    assert T.ndim == 3 and T.shape[1:] == (4, 4), "Input must be of shape (N, 4, 4)"
    
    # Extract translations
    t = T[:, :3, 3]  # shape (N, 3)
    
    # Extract rotation matrices
    Rmats = T[:, :3, :3]  # shape (N, 3, 3)
    
    # Convert to quaternions (x, y, z, w)
    quats = R.from_matrix(Rmats).as_quat()  # shape (N, 4), order (x, y, z, w)
    
    # Combine translation and quaternion
    timesteps_2d = timesteps.reshape(-1, 1)
    poses = np.hstack([timesteps_2d, t, quats])

    return poses

def visualize_trajectory(T_list, axis_length=0.1, show_axes=True, traj_color='k', ax=None):
    """
    Visualize N 4x4 transformation matrices representing a trajectory of poses.

    Args:
        T_list (np.ndarray): Array of shape (N, 4, 4), each a transformation matrix.
        axis_length (float): Length of the coordinate axes drawn at each pose.
        show_axes (bool): Whether to draw x/y/z axes at each pose.
        traj_color (str): Color for trajectory line (default 'k' = black).
        ax (mpl_toolkits.mplot3d.Axes3D, optional): Existing 3D axis to draw on.

    Returns:
        ax: The matplotlib 3D axis containing the plot.
    """
    assert T_list.ndim == 3 and T_list.shape[1:] == (4, 4), "T_list must be shape (N, 4, 4)"
    N = T_list.shape[0]

    # Extract translations
    traj = np.array([T[:3, 3] for T in T_list])

    if ax is None:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

    # Plot trajectory
    print(traj[:, 0])
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=traj_color, linewidth=2, label="Trajectory")

    # Plot coordinate frames
    if show_axes:
        for T in T_list:
            R = T[:3, :3]
            t = T[:3, 3]

            # Axis endpoints
            x_axis = t + axis_length * R[:, 0]
            y_axis = t + axis_length * R[:, 1]
            z_axis = t + axis_length * R[:, 2]

            ax.plot([t[0], x_axis[0]], [t[1], x_axis[1]], [t[2], x_axis[2]], color='r')
            ax.plot([t[0], y_axis[0]], [t[1], y_axis[1]], [t[2], y_axis[2]], color='g')
            ax.plot([t[0], z_axis[0]], [t[1], z_axis[1]], [t[2], z_axis[2]], color='b')

    # Enforce equal aspect ratio
    def set_axes_equal(ax):
        """Make axes of 3D plot have equal scale so that spheres look like spheres."""
        x_limits = ax.get_xlim3d()
        y_limits = ax.get_ylim3d()
        z_limits = ax.get_zlim3d()

        x_range = abs(x_limits[1] - x_limits[0])
        y_range = abs(y_limits[1] - y_limits[0])
        z_range = abs(z_limits[1] - z_limits[0])

        plot_radius = 0.5 * max([x_range, y_range, z_range])

        mid_x = np.mean(x_limits)
        mid_y = np.mean(y_limits)
        mid_z = np.mean(z_limits)

        ax.set_xlim3d([mid_x - plot_radius, mid_x + plot_radius])
        ax.set_ylim3d([mid_y - plot_radius, mid_y + plot_radius])
        ax.set_zlim3d([mid_z - plot_radius, mid_z + plot_radius])

    set_axes_equal(ax)

    # Labels and formatting
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('Trajectory Visualization')
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    #plt.show()

    return ax

def plot_poses_3d(poses: np.ndarray, step: int = 10, scale: float = 0.2, show=True):
    """
    Plot 3D positions and orientations from an array of poses, with connecting lines.

    Args:
        poses (np.ndarray): Array of shape (N, 8) -> [t, x, y, z, qx, qy, qz, qw]
            Quaternion must be in SciPy format (x, y, z, w)
        step (int): Plot every `step`th pose for clarity
        scale (float): Length of orientation axes
    """
    assert poses.ndim == 2 and poses.shape[1] == 8, "Input must be (N, 8)"

    # Downsample for clarity
    poses_sampled = poses[::step]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Extract positions
    xyz = poses_sampled[:, 1:4]

    # Draw trajectory lines connecting points
    ax.plot(xyz[:, 0], xyz[:, 1], xyz[:, 2],
            color='black', linewidth=1.5, label='trajectory')

    # Plot positions as points
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2],
               c='blue', s=20, label='positions')
    
        # Mark start and end
    ax.scatter(xyz[0, 0], xyz[0, 1], xyz[0, 2],
               c='gold', s=100, marker='*', edgecolor='k', label='start')
    ax.scatter(xyz[-1, 0], xyz[-1, 1], xyz[-1, 2],
               c='red', s=60, marker='X', edgecolor='k', label='end')

    # Plot orientations as axes
    for pose in poses_sampled:
        pos = pose[1:4]
        quat = pose[4:8]  # (qx, qy, qz, qw)

        # Convert quaternion (SciPy format)
        R_mat = R.from_quat(quat).as_matrix()

        # Draw local coordinate axes
        ax.quiver(*pos, *R_mat[:, 0], color='r', length=scale)  # x-axis
        ax.quiver(*pos, *R_mat[:, 1], color='g', length=scale)  # y-axis
        ax.quiver(*pos, *R_mat[:, 2], color='b', length=scale)  # z-axis

    # Formatting
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title('3D Poses')
    ax.legend()
    ax.set_box_aspect([1, 1, 1])  # Equal aspect ratio
    plt.tight_layout()
    set_axes_equal(ax)
    if show: plt.show()


def set_axes_equal(ax):
    limits = np.array([
        ax.get_xlim3d(),
        ax.get_ylim3d(),
        ax.get_zlim3d()
    ])
    ranges = limits[:,1] - limits[:,0]
    max_range = ranges.max()
    centers = np.mean(limits, axis=1)
    ax.set_xlim3d(centers[0] - max_range/2, centers[0] + max_range/2)
    ax.set_ylim3d(centers[1] - max_range/2, centers[1] + max_range/2)
    ax.set_zlim3d(centers[2] - max_range/2, centers[2] + max_range/2)

def get_aw_c(imu_data:np.ndarray, traj:np.ndarray, Ti_c:np.ndarray, g_dir:np.ndarray=np.zeros(3,), bias:np.ndarray=np.zeros(6,)):
    """
    imu slice: [[t, w_x, w_y, w_z, a_x, a_y, a_z], ...] len N_imu
    traj: [[t, x, y, z, quat (scipy format)], ...] len N_c
    Ti_c: pose of camera in imu space
    """

    t_c = traj[:, 0]
    
    quat_c = traj[:, 4:8]
    R_c = R.from_quat(quat_c)
    
    slerp_obj = Slerp(t_c, R_c)


    imu_idx_0 = np.argmin(np.abs(imu_data[:, 0]-t_c[0]))
    imu_idx_N = np.argmin(np.abs(imu_data[:, 0]-t_c[-1]))

    imu_slice = imu_data[imu_idx_0:imu_idx_N+1]
    t_i = imu_slice[:, 0]
    dt_i = t_i[1:] - t_i[:-1]
    imu_slice = imu_slice[np.where(dt_i>0)]

    t_i = imu_slice[:, 0]
    w_i = imu_slice[:, 1:4]
    a_i = imu_slice[:, 4:7]

    dt_i = t_i[1:] - t_i[:-1]
    
    alpha = (w_i[1:] - w_i[:-1])/np.tile(dt_i, (3, 1)).T

    ti_c = Ti_c[0:3, 3]
    Ri_c = Ti_c[0:3, 0:3]

    g_vec = GRAVITY_MAGNITUDE*g_dir
    aw_c = np.zeros((a_i.shape[0], 3))
    for imu_idx in range(1, imu_slice.shape[0]):
        
        #cam_idx = np.argmin(np.abs(t_c-t_i[imu_idx]))
        
        Rw_c_i = slerp_obj(t_i[imu_idx]).as_matrix()

        #Rw_c_i = Rw_c[cam_idx]

        g_vec_i = (Rw_c_i @ Ri_c.T).T @ g_vec

        w_b = w_i[imu_idx] + bias[0:3]
        a_b = a_i[imu_idx] + bias[3:6]
        aw_c[imu_idx] = Rw_c_i @ Ri_c.T @ (a_b - g_vec_i + np.cross(alpha[imu_idx-1], ti_c) + np.cross(w_b, np.cross(w_b, ti_c)))

    return t_i, aw_c



def resize_semantic_map(label_map: np.ndarray, new_size: int) -> np.ndarray:
    """
    Resize a NxN semantic label map to an MxM map.

    Args:
        label_map (np.ndarray): Input NxN integer array of semantic labels.
        new_size (int): Target size M (output will be MxM).
        method (str): "nearest" (default) or "mode" for downsampling by majority vote.

    Returns:
        np.ndarray: Resized MxM semantic map with integer labels.
    """
    assert label_map.ndim == 2, "Input must be 2D (NxN)."
    N = label_map.shape[0]

    # Simple nearest-neighbor resize (fast and preserves labels exactly)
    zoom_factor = new_size / N
    resized = zoom(label_map, zoom_factor, order=0)  # order=0 = nearest
    return resized.astype(label_map.dtype)

def pano_vis(pano:np.ndarray, upscale:float=1.0, wait_key=0):
    """
    tool used to visualize a panorama's component layers. breaks into
    rgb image, depth image, and semantics. In the future add support
    for panoramas not of type 'all'
    """

    h = pano.shape[0]
    w = pano.shape[1]
    new_size = (int(w*upscale), int(h*upscale))

    depth_pano = pano[:, :, 0]
    rgb_pano = pano[:, :, 1:4]
    sem_pano = pano[:, :, 4]

    depth_pano = (255.0* depth_pano / np.max(depth_pano)).astype(np.uint8)
    rgb_pano = rgb_pano.astype(np.uint8)
    sem_pano = (255.0* sem_pano / np.max(sem_pano)).astype(np.uint8)

    depth_pano = cv2.resize(depth_pano, new_size)
    rgb_pano = cv2.resize(rgb_pano, new_size)
    sem_pano = cv2.resize(sem_pano, new_size)

    bgr_pano = cv2.cvtColor(rgb_pano, cv2.COLOR_RGB2BGR)
    
    #cv2.imshow("Depth Image", depth_pano)
    cv2.imshow("RGB Image", bgr_pano)
    #cv2.imshow("Semantic Image", sem_pano)

    cv2.waitKey(wait_key)

def overlay_semantic_colors(rgb, sem, colors, alpha=0.7):
    """
    Overlay semantic colors onto an RGB image.

    Args:
        rgb (H,W,3) uint8: Base RGB image.
        sem (H,W) or (H,W,1): Semantic labels in [0,7].
        colors: List or array of 7 RGB colors for labels 1–7.
                Example: colors[0] is label 1's color, colors[6] is label 7's color.
        alpha: Float in [0,1], opacity of overlay (default=1 => pure semantic color).

    Returns:
        (H,W,3) uint8: RGB image with semantic overlays applied.
    """
    print(rgb.shape, sem.shape)
    rgb = rgb.astype(np.float32)
    if sem.ndim == 3:
        sem = sem[...,0]
    h, w = sem.shape

    # Build a lookup table for labels 0..7  
    # color_lut[0] = no overlay; color_lut[i] = colors[i-1]
    color_lut = np.zeros((8,3), dtype=np.float32)
    for i in range(1, len(colors)+1):
        color_lut[i] = colors[i-1]

    # Look up color per pixel
    overlay = color_lut[sem]  # (H,W,3)

    # Create mask for labeled pixels
    mask = (sem > 0)  # shape (H,W,1)
    print(mask.shape)

    # Blend overlay with rgb
    out = rgb.copy()
    out[mask] = (alpha * overlay[mask] + (1 - alpha) * rgb[mask])

    return out.astype(np.uint8)


def save_semantic_overlay_video(video_data: np.ndarray, 
                                color_list: list, 
                                output_path: str,
                                fps: int = 20):
    """
    Save a video with semantic overlay.

    Args:
        video_data: np.ndarray of shape (N, H, W, 4) where last channel is semantic label.
        color_list: list of RGB colors (tuple/list of 3 ints) for semantic labels 1..K. 0 = unlabeled.
        output_path: path to save video (e.g., "output.mp4")
        fps: frames per second
    """
    N, H, W, C = video_data.shape
    assert C == 4, "Expected last channel to be semantic labels"
    
    # Prepare VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
    
    for i in range(N):
        frame = video_data[i]
        rgb = frame[..., :3].astype(np.uint8)
        sem = frame[..., 3].astype(np.int32)
        
        overlay = rgb.copy()
        
        for label_idx, color in enumerate(color_list, start=1):
            mask = sem == label_idx
            # Apply color overlay: simple blend (50% overlay)
            overlay[mask] = (0.5 * overlay[mask] + 0.5 * np.array(color)).astype(np.uint8)
        
        # Write frame (BGR for OpenCV)
        out.write(cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    
    out.release()
    print(f"Saved semantic overlay video to {output_path}")


def make_tetra_offsets(scale=0.25):
    # A simple tetra placed around origin
    return np.array([
        [ 0,  0,  0],
        [-scale, 0, 0],
        [scale,  0, 0],
        [0, -scale, 0],
        [0, scale, 0],
        [0, 0, -scale],
        [0, 0, scale],
    ], dtype=np.float32)


@njit(cache=True)
def cart_to_spherical(x, y, z):
    az = np.arctan2(y, x)                   # [-π, π]
    el = np.arctan2(z, np.sqrt(x*x + y*y))  # [-π/2, π/2]
    return az, el

@njit(parallel=True, fastmath=True, cache=True)
def project_panorama(coords, data, tetra_offsets, width, height, pano, depth_img):

    N = coords.shape[0]

    for i in prange(N):

        cx, cy, cz = coords[i]

        for j in range(tetra_offsets.shape[0]):
            ox, oy, oz = tetra_offsets[j]
            x = cx + ox
            y = cy + oy
            z = cz + oz

            # Spherical
            az, el = cart_to_spherical(x, y, z)

            u = int((az + np.pi) * (width / (2*np.pi)))
            v = int((np.pi/2 - el) * (height / np.pi))

            if u < 0: u += width
            if u >= width: u -= width
            if 0 <= v < height:

                # Depth = Euclidean distance
                d = x*x + y*y + z*z  # squared depth

                # ---- Z-buffer test ----
                if d < depth_img[v, u]:
                    # Store depth
                    depth_img[v, u] = d

                    # Store attributes
                    for k in range(data.shape[1]):
                        pano[v, u, k] = data[i, k]