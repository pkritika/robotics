# management for 2d or 3d scene representation
import numpy as np
from data_storage.global_vars import *
from data_storage.data_utils import resize_semantic_map, project_panorama, make_tetra_offsets
import open3d as o3d
import cv2
import pickle
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

class Scene:
    """
    occupancy map representation. dictionary mapping 2d or 3d pixel positions to a np.ndarray of floats or bools indicating
    occupied spaces. np arrays are used for occupancy, color, and semantic labels (in that order)
    """

    def __init__(self, semantic_layers:int, origin:np.ndarray, dynamic_indices:list=[], conf_level:int = 4, rgb_on:bool=False, voxel_size:float = 1.0):
        """
        semantic_layers --> number of semantic layers, 0 is just an occupancy map
        conf_level --> the minimum certainty required to call a voxel or square occupied.
        rgb_incl --> flag to determine whether or not to include rgb data in the om
        voxel_size --> voxel size in centimeters (or squares for 2d)
        """
        self.semantic_layers = semantic_layers # num of semantic layers

        self.rgb_on = rgb_on # whether this om includes rgb data
        self.semantic_on = semantic_layers > 0 # whether this om includes semantic layers

        # arr_len is:
        #  num_observations, rgb_r, rgb_g, rgb_b, semantic layers
        self.arr_len = 1 + rgb_on*3 + semantic_layers

        self.static_map_ref = {} # keys are tups, values are a row index referring to self.static_map
        self.static_map = np.empty((0, 3 + self.arr_len), dtype=np.int32) # each row is one voxel (x, y, z, obs, rgb, sem)
        self.dynamic_map_ref = {} # keys are timestep indices, values are a tuple pair referring to self.dynamic_map (start and end idx)
        self.dynamic_map = np.empty((0, 3 + self.arr_len), dtype=np.int32) # each row is one voxel (x, y, z, obs, rgb, sem)

        self.conf_level = conf_level # num of observations needed to declare a voxel occupied.
        self.dyn_indices = dynamic_indices

        # voxels are centered on origin (0, 0) and on the axes extending from the origin
        self.origin = origin # origin in worldspace for the om
        self.voxel_size = voxel_size/100.0 # size of each voxel, user gives in cm, algorithm uses in m
        self.submap = False # whether this is a submap of another map, and therefore references another static_map

    def get_at_idx(self, idx_q:tuple):
        """
        idx_q --> (x, y, z) indices to query, if no observations have been made at that voxel, returns None.

        """
        idx = self.static_map_ref.get(idx_q, None)
        if idx is None: return idx
        return self.static_map[idx]
    
    def get_closest_idx(self, x_q:np.ndarray):
        """
        converts the x, y, z (N, 3) input to idx_x, idx_y, idx_z (N, 3)
        returns an np array, the rows of which will need to be made tuples
        """
        idx = np.round((x_q - self.origin)/self.voxel_size).astype(np.int32)
        return idx
    
    def get_voxel_center_tup(self, idx_q:tuple):
        """
        Returns the center of a voxel at a given index.
        """
        idx_q = np.asarray(idx_q, dtype=np.float32)
        center = self.origin + idx_q * self.voxel_size
        return center
    
    def get_voxel_center_arr(self, idx_q:np.ndarray):
        """
        Returns the center of a voxel at a given set of indices
        """
        centers = np.zeros((idx_q.shape[0], 3))
        centers = idx_q * self.voxel_size + self.origin
        return centers
    
    def add_points(self, new_points:np.ndarray):
        """
        add points stored in a numpy array of dim: (N, 3+self.arr_len)
        each point should be: (x, y, z, 1, rgb (if self.rgb_on), semanticlabel (if semantic_on)
        if a point is already represented in the occupancy map, add the new observation.
        """
        if self.submap:
            raise TypeError("Cannot add points to a submap")
        
        len_w_sem = new_points.shape[1] + self.semantic_on*(self.semantic_layers - 1) 
        if len_w_sem != 3+self.arr_len:
            raise ValueError("Incorrect number of labels in add_points: " + str(3+self.arr_len) + " vs " + str(len_w_sem))
        
        # get the voxel coordinates of all the new points
        closest_idxs = self.get_closest_idx(new_points[:, 0:3])

        # check how many points we need to add, instantiate one big matrix to hold them
        static_pts_to_add = closest_idxs.shape[0]
        static_pts_added = 0
        static_pts_initial = self.static_map.shape[0]
        static_new_block = np.zeros((static_pts_to_add, 3+self.arr_len), dtype=np.int32)
        
        self.static_map = np.vstack([self.static_map, static_new_block])

        for i, pt in enumerate(new_points):
            key = tuple(closest_idxs[i])
            row = self.get_at_idx(key)
            if row is None:
                new_row = [key[0], key[1], key[2]] + list(pt[3:])

                # break the semantic layer into one-hot
                if self.semantic_on:
                    sem_idx = int(new_row[-1])

                    # if this has a label as a dynamic object, then we need to put it in the time-seperated dynamic map.
                    if sem_idx in self.dyn_indices:
                        continue

                    ls = [0 for val in range(self.semantic_layers)]
                    ls[sem_idx] = 1
                    
                    del new_row[-1]
                    new_row += ls

                self.static_map[static_pts_initial+static_pts_added] = new_row
                self.static_map_ref[key] = static_pts_initial+static_pts_added
                static_pts_added += 1
            else:
                map_idx = self.static_map_ref[key]


                # break the semantic layer into one-hot
                if self.semantic_on:
                    sem_idx = int(pt[-1])

                    # sort into the dynamic map if this is dynamic
                    if sem_idx in self.dyn_indices:
                        continue

                    ls = [0 for val in range(self.semantic_layers)]
                    ls[sem_idx] = 1

                    # if not dynamic, add to the static map
                    self.static_map[map_idx, 3:-self.semantic_layers] += pt[3:-1].astype(np.int32)
                    self.static_map[map_idx, -self.semantic_layers:] += ls

                else:
                    self.static_map[map_idx, 3:] += pt[3:].astype(np.int32)

                # need to take the average of the rgb values
                if self.rgb_on:
                    self.static_map[map_idx, 4:7] = (self.static_map[map_idx, 4:7] / 2).astype(np.int32)

        # remove the extra zeros from the preallocation
        self.static_map = self.static_map[:static_pts_initial+static_pts_added]

    def add_dynamic_points(self, timestamp_idx:int, new_points:np.ndarray):
        """
        given an array of segmented points (same format as Scene.add_points()), and a corresponding timestamp,
        adds them to the dynamic representation.
        """
        if self.submap:
            raise TypeError("Cannot add points to a submap")

        if not self.semantic_on:
            raise ValueError("Semantic labels are not used in the scene.")
        
        len_w_sem = new_points.shape[1] + self.semantic_on*(self.semantic_layers - 1) 
        if len_w_sem != 3+self.arr_len:
            raise ValueError("Incorrect number of labels in add_points: " + str(3+self.arr_len) + " vs " + str(len_w_sem))
        
        dyn_points = new_points[np.isin(new_points[:, -1], list(self.dyn_indices))]
        if dyn_points.shape[0] == 0:
            return
        print("found dynamic points! " + str(dyn_points.shape))
        # get the voxel coordinates of all the new points
        closest_idxs = self.get_closest_idx(dyn_points[:, 0:3])

        # check how many points we need to add, instantiate one big matrix to hold them
        dynamic_pts_to_add = closest_idxs.shape[0]
        dynamic_pts_added = 0
        dynamic_pts_initial = self.dynamic_map.shape[0]
        dynamic_new_block = np.zeros((dynamic_pts_to_add, 3+self.arr_len), dtype=np.int32)
        
        self.dynamic_map = np.vstack([self.dynamic_map, dynamic_new_block])
        self.dynamic_map_ref[timestamp_idx] = {}

        for i, pt in enumerate(dyn_points):
            key = tuple(closest_idxs[i])
            map_idx = self.dynamic_map_ref[timestamp_idx].get(key, None)
            
            if map_idx is None:
                new_row = [key[0], key[1], key[2]] + list(pt[3:])

                # break the semantic layer into one-hot
                sem_idx = int(new_row[-1])

                ls = [0 for val in range(self.semantic_layers)]
                ls[sem_idx] = 1
                
                del new_row[-1]
                new_row += ls

                self.dynamic_map[dynamic_pts_initial+dynamic_pts_added] = new_row
                self.dynamic_map_ref[timestamp_idx][key] = dynamic_pts_initial+dynamic_pts_added
                dynamic_pts_added += 1
            else:
                # break the semantic layer into one-hot
                sem_idx = int(pt[-1])

                ls = [0 for val in range(self.semantic_layers)]
                ls[sem_idx] = 1

                # add to the dynamic map
                self.dynamic_map[map_idx, 3:-self.semantic_layers] += pt[3:-1].astype(np.int32)
                self.dynamic_map[map_idx, -self.semantic_layers:] += ls

                # need to take the average of the rgb values
                if self.rgb_on:
                    self.dynamic_map[map_idx, 4:7] = (self.dynamic_map[map_idx, 4:7] / 2).astype(np.int32)

        # remove the extra zeros from the preallocation
        self.dynamic_map = self.dynamic_map[:dynamic_pts_initial+dynamic_pts_added]
        
    def take_submap_sphere(self, center:np.ndarray, max_dist:float):
        """
        Instantiate a new Scene object containing a slice of the points in the self.map dict.
        Takes a sphere
        This submap's self.static_map points to the parent's np arrays (no copies)
        """
        sub = Scene(self.semantic_layers, self.origin, self.dyn_indices, self.conf_level, self.rgb_on, 100.0*self.voxel_size)
        sub.submap = True
        sub.static_map = self.static_map
        
        valid_mask = self.voxel_size*np.linalg.norm(sub.static_map[:, 0:3] - sub.get_closest_idx(center), axis=1) <= max_dist
        
        for i, valid, in enumerate(valid_mask):
            if valid:
                key = tuple(sub.static_map[i, 0:3])
                sub.static_map_ref[key] = self.static_map_ref[key]

        return sub
    
    def take_submap_cylinder(self, center:np.ndarray, h:float, r:float):
        """
        Instantiate a new Scene object containing a slice of the points in the self.map dict.
        Takes a sphere
        This submap's self.static_map points to the parent's np arrays (no copies)
        """
        sub = Scene(self.semantic_layers, self.origin, self.dyn_indices, self.conf_level, self.rgb_on, 100.0*self.voxel_size)
        sub.submap = True
        sub.static_map = self.static_map  # reference, no copy

        points = sub.static_map[:, 0:3].astype(np.float32)

        center_idx = sub.get_closest_idx(center)

        # Compute distances in voxel units
        dz = points[:, 2] - center_idx[2]
        in_height = sub.voxel_size * np.abs(dz) <= h / 2

        dx = points[:, 0] - center_idx[0]
        dy = points[:, 1] - center_idx[1]
        dist_xy = sub.voxel_size * np.sqrt(dx**2 + dy**2)
        in_radius = dist_xy <= r

        valid_mask = in_height & in_radius


        for i, valid in enumerate(valid_mask):
            if valid:
                key = tuple(sub.static_map[i, 0:3])
                sub.static_map_ref[key] = self.static_map_ref[key]

        return sub
    
    def generate_env_mesh(self, obs_req:int=5, confidence_req:float=0.0, mode="rgb", colors:list=None):
        """
        Generate a list of voxel meshes for visualization.

        mode can be rgb, sem, or occ
        """
        mesh_list = []

        for key, arr_idx in self.static_map_ref.items():
            row = self.static_map[arr_idx]

            # Unpack base voxel data
            ix, iy, iz = row[0:3].astype(float)
            obs_count = int(row[3])

            # Apply global observation requirement
            if obs_count < obs_req:
                continue

            # --- Determine voxel color based on mode ---
            if mode == "rgb":
                rgb = row[4:7].astype(float)
                if rgb.max() > 1.0:
                    rgb /= 255.0
                color = np.clip(rgb, 0.0, 1.0)

            elif mode == "sem":
                # Assume remaining channels are semantic votes (one-hot accumulated)
                sem_vec = row[7:]
                total_votes = np.sum(sem_vec)
                if total_votes <= 0:
                    continue  # no semantic info

                label_idx = int(np.argmax(sem_vec))
                conf = sem_vec[label_idx] / total_votes

                # Apply confidence requirement
                if conf < confidence_req:
                    label_idx = 0  # unlabeled

                # Deterministic color mapping
                if label_idx == 0:
                    color = np.array([0.5, 0.5, 0.5])  # gray
                else:
                    color = np.array(colors[label_idx-1]) / 255.0

            elif mode == "occ":
                # Occupancy visualization (color by normalized observation count)
                norm_obs = min(obs_count / float(obs_req), 1.0)
                color = np.array([norm_obs, 0.2, 1.0 - norm_obs])

            else:
                raise ValueError(f"Unsupported visualization mode '{mode}'")

            # --- Create voxel cube and position it ---
            cube = o3d.geometry.TriangleMesh.create_box(
                width=self.voxel_size,
                height=self.voxel_size,
                depth=self.voxel_size
            )

            cube.translate([-self.voxel_size / 2] * 3)
            cube.translate(((ix + 0.5) * self.voxel_size,
                            (iy + 0.5) * self.voxel_size,
                            (iz + 0.5) * self.voxel_size))

            cube.compute_vertex_normals()
            cube.paint_uniform_color(color.tolist())
            mesh_list.append(cube)

        if not mesh_list:
            print(f"No voxels met the observation requirement (obs_req={obs_req})"
                f" or confidence requirement (confidence_req={confidence_req}).")
            return []

        return mesh_list

    def generate_dynamic_mesh(self, time_idx:int, mode="rgb", colors:list=None):
        """
        Generate a list of voxel meshes for visualization.

        mode can be rgb, sem, or occ
        """
        mesh_list = []

        if time_idx not in self.dynamic_map_ref:
            print("No dynamic objects at " + str(time_idx))
            return []

        dynamic_map = self.dynamic_map_ref[time_idx]

        for key, arr_idx in dynamic_map.items():
            
            row = self.dynamic_map[arr_idx]

            # Unpack base voxel data
            ix, iy, iz = row[0:3].astype(float)
            obs_count = int(row[3])

            # --- Determine voxel color based on mode ---
            if mode == "rgb":
                rgb = row[4:7].astype(float)
                if rgb.max() > 1.0:
                    rgb /= 255.0
                color = np.clip(rgb, 0.0, 1.0)

            elif mode == "sem":
                # Assume remaining channels are semantic votes (one-hot accumulated)
                sem_vec = row[7:]
                total_votes = np.sum(sem_vec)
                if total_votes <= 0:
                    continue  # no semantic info

                label_idx = int(np.argmax(sem_vec))
                conf = sem_vec[label_idx] / total_votes

                # Deterministic color mapping
                if label_idx == 0:
                    color = np.array([0.5, 0.5, 0.5])  # gray
                else:
                    color = np.array(colors[label_idx-1]) / 255.0

            elif mode == "occ":
                color = np.array([0.5, 0.5, 0.5])

            else:
                raise ValueError(f"Unsupported visualization mode '{mode}'")

            # --- Create voxel cube and position it ---
            cube = o3d.geometry.TriangleMesh.create_box(
                width=self.voxel_size,
                height=self.voxel_size,
                depth=self.voxel_size
            )

            cube.translate([-self.voxel_size / 2] * 3)
            cube.translate(((ix + 0.5) * self.voxel_size,
                            (iy + 0.5) * self.voxel_size,
                            (iz + 0.5) * self.voxel_size))

            cube.compute_vertex_normals()
            cube.paint_uniform_color(color.tolist())
            mesh_list.append(cube)

        if not mesh_list:
            print("No dynamic points detected.")
            return []

        return mesh_list
    

    def generate_index_mesh(self, highlight_indices: np.ndarray, show: bool = True):
        """
        Generate bright red voxel meshes at the given voxel indices.

        Args:
            highlight_indices (np.ndarray): Array of shape (N, 3) containing voxel indices [ix, iy, iz].
            show (bool): Whether to visualize the highlighted voxels using Open3D.
        Returns:
            mesh_list (list): List of open3d.geometry.TriangleMesh cubes representing highlighted voxels.
        """
        if highlight_indices.ndim != 2 or highlight_indices.shape[1] != 3:
            raise ValueError("highlight_indices must be of shape (N, 3)")

        mesh_list = []
        voxel_size = self.voxel_size

        for ix, iy, iz in highlight_indices:
            cube = o3d.geometry.TriangleMesh.create_box(
                width=voxel_size,
                height=voxel_size,
                depth=voxel_size
            )

            # Center the voxel geometry
            cube.translate([-voxel_size / 2] * 3)
            cube.translate(((ix + 0.5) * voxel_size,
                            (iy + 0.5) * voxel_size,
                            (iz + 0.5) * voxel_size))

            cube.compute_vertex_normals()

            # Bright red color
            cube.paint_uniform_color([1.0, 0.0, 0.0])

            mesh_list.append(cube)

        if not mesh_list:
            print("No voxel indices provided for highlighting.")
            return []

        if show:
            combined = mesh_list[0]
            for m in mesh_list[1:]:
                combined += m

            o3d.visualization.draw_geometries(
                [combined],
                window_name="Highlighted Voxels (Trajectory Points)"
            )

        return mesh_list

    def add_new_frames(self, depthmaps:np.ndarray, R_ref:np.ndarray, t_ref:np.ndarray, rgbs_frames:np.ndarray=None, static_step:int=1):
        """
        depthmaps --> N x 504 x 504 x 3 array of points in pi3 space
        rgbs_frames --> N x 1408 x 1408 x 4 (or 3, or 1) array of rgb frames, 
                        final index of len 3 is just rgb, 4 includes semantic, 1 is just semantic

        static_step --> every nth frame, add the frame to the static map representation. Dynamic maps are updated for each timestep.
        """

        if rgbs_frames is not None:
            data_len = rgbs_frames.shape[3]
            if data_len not in {1, 3, 4}:
                raise ValueError(f"Unexpected last dimension in rgbs_frames: {data_len}")

            if (data_len == 1 and self.rgb_on) or \
            (data_len == 3 and self.semantic_on) or \
            (data_len == 4 and (not self.rgb_on or not self.semantic_on)):
                raise ValueError("Mismatch between provided frames and map configuration")
        else:
            if self.semantic_on or self.rgb_on:
                raise ValueError("Map expects RGB/semantic data, but none provided")
            
            rgbs_frames = np.zeros(depthmaps.shape)
        
        for frame_idx in tqdm(range(depthmaps.shape[0]),
                            desc="Processing frames", unit="frame"):
            
            scene_pts = self.depthmaps_to_points(np.expand_dims(depthmaps[frame_idx], axis=0), 
                                                 R_ref, t_ref, 
                                                 np.expand_dims(rgbs_frames[frame_idx], axis=0))
            
            if frame_idx % static_step == 0:
                self.add_points(scene_pts)
                
            self.add_dynamic_points(frame_idx, scene_pts)

        print("Added all new frames.")

    def depthmaps_to_points(self, depthmaps:np.ndarray, R_ref:np.ndarray, t_ref:np.ndarray, rgbs_frames:np.ndarray=None):
        """
        Takes:
        depthmaps --> some batch of depthmaps, size k, width, height, 3 (xyz 3d points in pi3 space)
        rgbs_frames --> a batch of rgbs images corresponding to depthmaps, size k, width, height, 1, 3 or 4 (s, rgb or rgbs)
        R_ref, t_ref --> transform from pi3 space to actual world space aligned with gravity.

        rgbs frames is optional, because rgbs is not strictly needed, could just use a blind occupancy map
        """

        points = depthmaps.reshape(-1, 3).T
        valid_mask = np.isfinite(points[2, :])
        points = (points[:, valid_mask].T - t_ref).T
        k = depthmaps.shape[0]
        depth_res = depthmaps.shape[1:3]

        # compute world points for "world" depth in pi3 frame
        world_pts = (R_ref.T @ points).T

        ls = [world_pts, np.ones((world_pts.shape[0], 1))]

        if self.rgb_on:
            downscaled_rgb = np.zeros((k, depth_res[0], depth_res[1], 3), dtype=np.int16)
            for i, frame in enumerate(rgbs_frames):
                downscaled_rgb[i] = cv2.resize(frame[..., 0:3], depth_res).astype(np.int16)

            rgb_points = downscaled_rgb.reshape(-1, 3)
            rgb_points = rgb_points[valid_mask]
            ls.append(rgb_points)
        

        if self.semantic_on:
            downscaled_sem = np.zeros((k, depth_res[0], depth_res[1]), dtype=np.int16)

            for i, frame in enumerate(rgbs_frames):
                downscaled_sem[i] = resize_semantic_map(frame[..., 3], depth_res[0]).astype(np.int16)

            s_points = downscaled_sem.reshape(-1, 1)
            s_points = s_points[valid_mask]
            ls.append(s_points)

        return np.hstack(ls)

    def save(self, file_path:str):
        """
        save this scene representation to file.
        """
        np.savez_compressed(file_path + "_voxels.npz",
                static_map=self.static_map,
                dynamic_map=self.dynamic_map,
            )
        
        static_map = self.static_map
        dynamic_map = self.dynamic_map
        
        self.static_map = None
        self.dynamic_map = None

        with open(file_path + ".scene", "wb") as f:
            pickle.dump(self, f)

        self.static_map = static_map
        self.dynamic_map = dynamic_map

    @staticmethod
    def load(file_path:str):
        """
        used to load data from two files, the .scene and _voxels.npz
        """
        with open(file_path + ".scene", "rb") as f:
            scene_obj = pickle.load(f)

        data = np.load(file_path + "_voxels.npz")

        scene_obj.static_map = data["static_map"]
        scene_obj.dynamic_map = data["dynamic_map"]

        return scene_obj
    

    def make_panorama_numba(self, time_idx:int, origin:np.ndarray, width=360, height=180, tetra_scale=0.5, max_dist:float=8.0):
        """
        Returns an equirectangular panorama (height, width, C)
        C = scene.arr_len
        """
        # extract static cloud in world space (conversion from voxel)
        static_world_cloud = self.get_voxel_center_arr(self.static_map[:, 0:3])
        static_data = self.static_map[:, 3:]

        # extract the dynamic data
        dynamic_map_ref = self.dynamic_map_ref.get(time_idx, {})

        if type(dynamic_map_ref) != dict:
            raise TypeError("Incorrect type for dynamic map")
        
        if dynamic_map_ref == {}:
            dynamic_map = np.zeros((0, self.static_map.shape[1]))
        else:
            dynamic_map = self.dynamic_map[list(dynamic_map_ref.values())]
        
        # extract dynamic cloud in world space
        dynamic_world_cloud = self.get_voxel_center_arr(dynamic_map[:, 0:3])
        dynamic_data = dynamic_map[:, 3:]

        # number of total points to project to panorama
        total_pts = static_world_cloud.shape[0] + dynamic_world_cloud.shape[0]

        # now, subtract the origin so both clouds are centered on the virtual camera
        centered_cloud = np.zeros((total_pts, 3), dtype=np.float32)

        centered_cloud[:static_world_cloud.shape[0]] = static_world_cloud
        centered_cloud[static_world_cloud.shape[0]:] = dynamic_world_cloud

        centered_cloud -= origin

        # and get the corresponding data, at the right indices
        C = static_data.shape[1]
        all_data = np.zeros((total_pts, C), dtype=np.int32)
        all_data[:static_world_cloud.shape[0]] = static_data
        all_data[static_world_cloud.shape[0]:] = dynamic_data

        # prepare result buffer
        pano = np.zeros((height, width, C), dtype=np.int32)
        depth_img = np.full((height, width), 1e12, dtype=np.float32) 

        # tetra offsets
        tetra = make_tetra_offsets(self.voxel_size * tetra_scale)

        dist = np.sum(centered_cloud**2, axis=1)
        dist_mask = dist <= max_dist**2

        conf_mask = all_data[:, 0] >= self.conf_level 

        dyn_mask = np.zeros(conf_mask.shape, dtype=bool)
        dyn_mask[static_world_cloud.shape[0]:] = 1
        
        good_mask = dist_mask & (conf_mask | dyn_mask)

        # run numba kernel
        project_panorama(centered_cloud[good_mask], all_data[good_mask], tetra, width, height, pano, depth_img)

        return pano

def o3d_depth_vis(depthmaps:np.ndarray, R_ref:np.ndarray=np.eye(3)):
    """
    visualize the given depthmaps over time using o3d pointclouds. 
    R_ref can optionally be used to rotate the pixels to a different frame.

    depthmaps should be of shape [N, res, res, 3]
    """
    # Create an Open3D visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    pcd = o3d.geometry.PointCloud()
    added = False
    
    for i, depthmap in enumerate(depthmaps):
        points = depthmap.reshape(-1, 3).T

        valid_mask = np.isfinite(points[2, :])

        points = points[:, valid_mask]

        # Compute world points
        world_pts = (R_ref.T @ points).T

        # Convert to Open3D point cloud
        pcd.points = o3d.utility.Vector3dVector(world_pts)

        if not added:
            vis.add_geometry(pcd)
            added = True
        else:
            vis.update_geometry(pcd)

        vis.poll_events()
        vis.update_renderer()

    vis.run()
    vis.destroy_window()


def render_voxel_sweep(mesh_list, output_path=None, num_frames=360, radius=5.0, height=0.0, fov_deg=60):
    """
    Creates a smooth orbital camera sweep around the voxel map and optionally records it to a video.

    Args:
        mesh_list (list): List of open3d.geometry.TriangleMesh objects (voxels).
        output_path (str or None): Optional path to save an MP4 video (e.g., 'sweep.mp4').
        num_frames (int): Number of frames in the sweep.
        radius (float): Radius of the circular camera orbit.
        height (float): Camera height offset.
        fov_deg (float): Field of view for perspective projection.
    """

    # Combine meshes for rendering
    if len(mesh_list) == 0:
        print("No meshes provided.")
        return

    combined = mesh_list[0]
    for m in mesh_list[1:]:
        combined += m

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=True)
    vis.add_geometry(combined)

    # Get bounding box center to orbit around
    bbox = combined.get_axis_aligned_bounding_box()
    center = bbox.get_center()

    # Setup video writer if requested
    video_writer = None
    if output_path is not None:
        w, h = 1280, 720
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, 30.0, (w, h))

    # Get view control
    ctr = vis.get_view_control()
    ctr.set_constant_z_far(1000.0)
    ctr.change_field_of_view(fov_deg - ctr.get_field_of_view())

    # Sweep camera around the scene
    for i in range(num_frames):
        angle = 2 * np.pi * (i / num_frames)
        cam_pos = np.array([
            center[0] + radius * np.cos(angle),
            center[1] + radius * np.sin(angle),
            center[2] + height
        ])

        # Look-at transform
        ctr.set_lookat(center)
        ctr.set_up([0, 0, 1])
        ctr.set_front((center - cam_pos) / np.linalg.norm(center - cam_pos))
        ctr.set_zoom(0.6)

        vis.poll_events()
        vis.update_renderer()

        # Capture frame for video
        if video_writer is not None:
            img = np.asarray(vis.capture_screen_float_buffer(False))
            img = (255 * img).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            img = cv2.resize(img, (w, h))
            video_writer.write(img)

    if video_writer is not None:
        video_writer.release()

    vis.destroy_window()

def render_voxel_interactive(mesh_list, mode="rgb"):
    """
    Display precomputed voxel meshes.
    """
    if not mesh_list:
        print("No meshes to display.")
        return

    combined = mesh_list[0]
    for m in mesh_list[1:]:
        combined += m

    o3d.visualization.draw_geometries(
        [combined],
        window_name=f"Voxel Map ({mode})"
    )