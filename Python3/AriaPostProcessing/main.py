from data_storage.py_aria import PyAria
import cv2
from data_storage.global_vars import *
import matplotlib.pyplot as plt
from data_storage.data_utils import plot_poses_3d, pano_vis, overlay_semantic_colors, save_semantic_overlay_video
from data_storage.scene_representation import Scene, o3d_depth_vis, render_voxel_sweep, render_voxel_interactive

from data_storage.pi3_wrapper import Pi3Wrapper

#import sys
#sys.path.insert(1, "/home/maxjo/AriaPostProcessing")
import sys
sys.path.insert(1, "/home/maxjo/AriaPostProcessing/gits/GSAM2")
# hey! let me know if this breaks gsam on your end, I just don't like changing the names back and forth if possible.

if __name__ == "__main__":
    
    import torch, gc, os
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    
    # control flags
    RELOAD_ARIA_DATA = False
    RELOAD_SEG = False
    RELOAD_PI3 = False
    RELOAD_SCENE_REP = True

    # gsam settings
    GSAM_BATCH_SIZE = 30
    
    # pi3 settings
    PI3_BATCH_SIZE = 150
    PI3_OVERLAP = 0.5

    # scene representation settings
    STATIC_FRAME_STEP = 5
    NUM_OBS_VIS = 5
    VOXEL_SIZE = 3
    SEM_CONF_VIS = 0.4

    dataset_name = "520_walk"

    dataset_path = dataset_name + "/data/" + dataset_name

    dynamic_indices = []

    if dataset_name=="chair":
        gsam_prompts = [("chair.", 0.3, 0.3), ("floor.", 0.3, 0.3), 
                        ("table.", 0.3, 0.3), ("ceiling.", 0.3, 0.3),
                        ("window.", 0.3, 0.3), ("wall.", 0.3, 0.3), 
                        ("shelf.", 0.3, 0.3)]
        seg_colors = [
            (255, 99, 71),    # Tomato red
            (30, 144, 255),   # Dodger blue
            (50, 205, 50),    # Lime green
            (255, 165, 0),    # Orange
            (138, 43, 226),   # Blue violet
            (255, 192, 203),  # Pink
            (64, 224, 208),   # Turquoise
            (255, 215, 0)     # Gold
        ]
    elif dataset_name=="shivani":
        gsam_prompts = [("robot.", 0.2, 0.28), ("cup.", 0.2, 0.28), ("book.", 0.2, 0.28)]
        seg_colors = [
            (255, 99, 71),    # Tomato red
            (138, 43, 226),   # Blue violet
            (255, 165, 0),    # Orange
        ]

    elif dataset_name=="520_walk":
        gsam_prompts = [["ground. sidewalk.",0.2,0.28], 
               ["stairs.",0.4,0.4],
               ["door.",0.52,0.4],   
               ["wall. pillar.",0.47,0.3],
               ["bin. chair. bench. desk. plants. curb. bushes. pole. tree.",0.55,0.5],
               ["people. person. pedestrian.", 0.5, 0.5]]
        
        seg_colors = [
                    (255, 99, 71),    # Tomato red
                    (30, 144, 255),   # Dodger blue
                    (50, 205, 50),    # Lime green
                    (138, 43, 226),   # Blue violet
                    (64, 224, 208),   # Turquoise
                    (255, 215, 0)     # Gold
                ]
        
        # ew this is 1 indexed because index 0 is unlabeled points.
        dynamic_indices = [6]

    elif dataset_name == "jun":
        gsam_prompts = [["dog.", 0.4, 0.4]]
        seg_colors = [(30, 144, 255)]   # Dodger blue]



    # path where pi3 wrapper data is stored, or will be stored.
    vrs_path = "vrs/" + dataset_name + "/" + dataset_name
    path_prefix = "datasets/" + dataset_path

    rgbs_res = (1408, 1408)

    dat_obj = PyAria()
    wrapper_obj = Pi3Wrapper()

    # this generates memmaps for the vrs data and sets up the PyAria() class.    
    if RELOAD_ARIA_DATA: 
        dat_obj.load_from_VRS(vrs_path, path_prefix, rgbs_res)
        dat_obj.save(path_prefix)
    
    # if the memmaps have already been created, just establish a reference to them instead of extracting from VRS
    else:
        dat_obj = PyAria.load(path_prefix)

    # get time bounds for the ends of the dataset
    t_0, t_N = dat_obj.get_time_bounds()

    print("time bounds:", t_0, t_N)

    # timestamps are in aria device time seconds
    #TODO: would be nice to be able to load an entire file at once for pi3! will definitely run out of memory
    t_bounds = [t_0, t_0+10] # 16 32 is a good set for the chair dataset.
    rgbs_t, rgbs_slice = dat_obj.get_rgbs_frames(t_bounds, sem_on=True)
    imu_slice = dat_obj.get_imu(t_bounds)

    #dat_obj.write_rgb_to_mp4(t_bounds, "media/" + dataset_name + "_rgb_video_feed_piece.mp4")
    if RELOAD_ARIA_DATA:
        dat_obj.write_rgb_to_mp4(t_bounds, "media/" + dataset_name + "_rgb_video_feed.mp4")
    
    if RELOAD_SEG:
        from data_storage.gsam_wrapper import GSAM2Wrapper
        gsam2_wrapper = GSAM2Wrapper()

        gsam2_wrapper.prepare_GSAM2()

        print(rgbs_slice.shape)

        dat_obj.recompute_semantics(gsam2_wrapper, gsam_prompts, batch_size=GSAM_BATCH_SIZE)
        
        save_semantic_overlay_video(dat_obj.rgbs_data, seg_colors, "media/" + dataset_name + "_sem_video.mp4") 

    if RELOAD_PI3:

        wrapper_obj.prepare_pi3()
        
        wrapper_obj.run_pi3(rgbs_slice, rgbs_t, PI3_BATCH_SIZE, PI3_OVERLAP)

        # first we get the filtered IMU data
        filtered_imu = dat_obj.filter_imu_data()
        
        # then, get the approximate direction of gravity over the entire dataset
        wrapper_obj.compute_g_direction(filtered_imu)

        # then fix the scale and obtain optimal scaled w scaled depthmaps and trajectory
        wrapper_obj.correct_scale(filtered_imu, T_rgb_imu, t_bounds)

        # then correct the orientation of the metric trajectory, so that z is down!
        # the +x axis is established as the component of the first camera pose z in the direction
        # orthogonal to the gravity vector. Then y is the cross product of the new x and z.
        wrapper_obj.correct_orientation()

        # save the wrapper to file.
        wrapper_obj.save(path_prefix)

    else:
        wrapper_obj = Pi3Wrapper.load(path_prefix)

    if RELOAD_SCENE_REP:
        # Testing scene representation!
        scene_obj = Scene(len(gsam_prompts)+1, np.array([0, 0, 0]), dynamic_indices=dynamic_indices, rgb_on=True, voxel_size = VOXEL_SIZE, conf_level=NUM_OBS_VIS)

        # this function adds new frames to the scene representation. Internally, it calls scene.add_points, but
        # this handles the formatting of the image points for you.
        scene_obj.add_new_frames(wrapper_obj.depthmaps, wrapper_obj.R_ref, wrapper_obj.t_ref, rgbs_slice, STATIC_FRAME_STEP)

        scene_obj.save(path_prefix)
    else:
        scene_obj = Scene.load(path_prefix)
        if type(scene_obj) != Scene:
            raise TypeError()
        scene_obj.conf_level = NUM_OBS_VIS
    

    #submap = scene_obj.take_submap_cylinder(np.array([0.3, 0.15, -0.3]), h=0.2, r=0.2)
    #traj_voxel = scene_obj.get_closest_idx(wrapper_obj.met_traj[:, 1:4])

    mesh_list_env = scene_obj.generate_env_mesh(obs_req=NUM_OBS_VIS, confidence_req=SEM_CONF_VIS, mode="rgb", colors=seg_colors)
    #mesh_list_traj = scene_obj.generate_index_mesh(traj_voxel, False)
    #print(scene_obj.dynamic_map_ref.keys())
    #for key in scene_obj.dynamic_map_ref.keys():
        #mesh_list_dyn = scene_obj.generate_dynamic_mesh(key, mode="rgb")
    #combined_ls = mesh_list_traj + mesh_list_env + mesh_list_dyn
    
        #render_voxel_interactive(mesh_list_dyn)
    #render_voxel_sweep(mesh_list_env, "datasets/" + dataset_name + "_scene_render_rgb.mp4", height=-3)

    render_voxel_interactive(mesh_list_env)
    #render_voxel_sweep(mesh_list_env, "datasets/" + dataset_name + "_scene_render_rgb.mp4", height=-3)

    # TODO: should consider finding a way to reduce gsam2 flickering. Maybe a smoothing approach between frames?
    #        IE, in frame 1 pixel 5, 5 is 5, in frame 2 it is 0, in frame 3 it is 5 again. Therefore frame 2 should be 5
    dat_obj.load_trajectory(wrapper_obj)
    import time
    pano_ls = []
    print("conf level:", dat_obj.scene_obj.conf_level)
    for i in range(0, dat_obj.trajectory_data.shape[0]):
        ts = time.time()
        pano = dat_obj.make_panorama(i, max_dist=8.0)
        tf = time.time()
        print("made pano in:", tf-ts)
        pano_ls.append(pano)
        #pano_vis(pano, 3, 1)

    for pano in pano_ls:
        pano_vis(pano, 3, 50)

    # Parameters
    video_filename = "panorama_video_jun.mp4"
    fps = 20  # adjust as needed
    height, width = pano_ls[0].shape[:2]
    upscale = 3.0
    # Create video writer (H, W, 3) expects 8-bit BGR
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_filename, fourcc, fps, (int(upscale*width), int(upscale*height)))
    
    for pano in pano_ls:
                    
        h = pano.shape[0]
        w = pano.shape[1]
        new_size = (int(w*upscale), int(h*upscale))

        rgb_pano = pano[:, :, 1:4]

        rgb_pano = rgb_pano.astype(np.uint8)

        rgb_pano = cv2.resize(rgb_pano, new_size)

        bgr_pano = cv2.cvtColor(rgb_pano, cv2.COLOR_RGB2BGR)
        
        out.write(bgr_pano)

    out.release()
    cv2.destroyAllWindows()
    print(f"Video saved to {video_filename}")
