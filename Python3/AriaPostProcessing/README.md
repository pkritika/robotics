# Project Aria Data Processing
This repo is intended for extraction and use of VRS data collected with Meta's Project Aria glasses. For realtime work, please see the realtime repo: 
[Here](https://github.com/armlabstanford/RealtimeProjectAria)

This includes construction of useful data objects containing the raw sensor data, undistorted camera frames, pointmaps and trajectories (via mast3r-slam + IMU for scale), image segmentation (via GSAM2), and 3D semantic/rgb environment representation.

Please use seperate environments for GSAM2 and MAST3R-SLAM, due to different python version requirements, with the following packages installed at the end:
```
pip install matplotlib opencv-python projectaria-tools'[all]'

# this numpy version is preferred
pip install numpy==1.26.4

```
## GSAM2 Setup
Follow instructions from their Github (also below for your convenience). Important to use the right package versions!

If you haven't installed cuda, use this link: https://developer.nvidia.com/cuda-downloads

This can run on CPU if you really need to, but would require some modifications.

First, create the environment
```
conda create --name "GSAM2_Env" python=3.10
conda activate GSAM2_Env
```
Then we need to clone GSAM2 repo and download the pretrained model weights.
```
cd gits
git clone git@github.com:IDEA-Research/Grounded-SAM-2.git

cd Grounded-SAM-2/checkpoints/
bash download_ckpts.sh

cd ..
cd gdino_checkpoints/
bash download_ckpts.sh
cd ..
```
Install torch packages:
```
conda install pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
```
Need to check if CUDA_HOME is properly set:
```
echo $CUDA_HOME
```
if nothing is returned: 
```
export CUDA_HOME=/usr/local/cuda 
echo $CUDA_HOME
```
Install SAM2 and DINO dependencies:
```
pip install -e .
pip install --no-build-isolation -e grounding_dino
```
And for working with the dataset class:
```
pip install imufusion matplotlib opencv-python projectaria-tools'[all]'
```

## MAST3R-SLAM Setup
Follow instructions from mast3r-slam Github. Important to stick to their reccomended versions for packages, specifically the cuda versions. You can have multiple versions of cuda installed at once on ubuntu, and can switch between them with:

```
# Check installed versions
ls -l /usr/local/ | grep cuda

# Switch to CUDA 12.4 for example
sudo rm /usr/local/cuda
sudo ln -s /usr/local/cuda-12.4 /usr/local/cuda

export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

```
conda create -n mast3r-slam python=3.11
conda activate mast3r-slam
```

choose the right cuda version (I've only tested with 12.4):

```
# CUDA 11.8
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1  pytorch-cuda=11.8 -c pytorch -c nvidia
# CUDA 12.1
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 pytorch-cuda=12.1 -c pytorch -c nvidia
# CUDA 12.4
conda install pytorch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 pytorch-cuda=12.4 -c pytorch -c nvidia
```

Sometimes conda installation may not work; pip install might be a better choice in those cases:
```
# CUDA 11.8
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118
# CUDA 12.1
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
# CUDA 12.4
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu124
```

install mast3r slam and packages
```
cd gits
git clone https://github.com/rmurai0610/MASt3R-SLAM.git --recursive
cd MASt3R-SLAM/

# if you've clone the repo without --recursive run
# git submodule update --init --recursive

pip install -e thirdparty/mast3r
pip install -e thirdparty/in3d
pip install --no-build-isolation -e .
 

# Optionally install torchcodec for faster mp4 loading
pip install torchcodec==0.1
```

and finally, download checkpoints:

```
mkdir -p checkpoints/
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth -P checkpoints/
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_trainingfree.pth -P checkpoints/
wget https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_codebook.pkl -P checkpoints/
```

and to use the dataset class, install these to the env:
```
pip install imufusion matplotlib opencv-python projectaria-tools'[all]'
```
