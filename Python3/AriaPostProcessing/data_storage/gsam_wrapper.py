
import os
import cv2
import json
import torch
import numpy as np
import supervision as sv
import pycocotools.mask as mask_util
from pathlib import Path
from torchvision.ops import box_convert
from gits.GSAM2.sam2.build_sam import build_sam2
from gits.GSAM2.sam2.sam2_image_predictor import SAM2ImagePredictor
from gits.GSAM2.grounding_dino.groundingdino.util.inference import load_model, load_image, predict
import gits.GSAM2.grounding_dino.groundingdino.datasets.transforms as T
import time
from PIL import Image

class GSAM2Wrapper:
    def __init__(self):
        pass

    def prepare_GSAM2(self, sam2_ckpt_path:str = "gits/GSAM2/checkpoints/sam2.1_hiera_large.pt", 
                sam2_config_path:str = "configs/sam2.1/sam2.1_hiera_l.yaml",
                gdino_ckpt_path:str = "gits/GSAM2/gdino_checkpoints/groundingdino_swint_ogc.pth",
                gdino_config_path:str = "gits/GSAM2/grounding_dino/groundingdino/config/GroundingDINO_SwinT_OGC.py"):
        
        t_i = time.time()
        torch.cuda.empty_cache()
        self.transform = T.Compose(
            [
                T.RandomResize([800], max_size=1333),
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        
        # build SAM2 image predictor
        sam2_checkpoint = sam2_ckpt_path
        model_cfg = sam2_config_path
        sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=DEVICE)
        self.sam2_predictor = SAM2ImagePredictor(sam2_model)

        # build grounding dino model
        self.grounding_model = load_model(
            model_config_path=gdino_config_path, 
            model_checkpoint_path=gdino_ckpt_path,
            device=DEVICE
        )

        # FIXME: figure how does this influence the G-DINO model
        #with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        torch.autocast(device_type="cuda", dtype=torch.float16).__enter__()
        if torch.cuda.get_device_properties(0).major >= 8:
            # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        print("prepared GSAM in " + str(time.time() - t_i) + " seconds.")

        self.batch_set = False


    def segment_single_image(self, image:np.ndarray,
                    prompt:str, box_threshold:float, text_threshold:float, new_batch=True):
        if new_batch:
            self.batch_set = False
        # we want to load from an existing numpy array, the following is an adaptation of the GSAM2 segmentation example:
        pil_img = Image.fromarray(image, mode="RGB")
        image_source = np.asarray(pil_img)
        image_t, _ = self.transform(pil_img, None)
        image_t = image_t.to(device='cuda')
    
        # set up requested text prompts:
        TEXT_PROMPT = prompt + "."
        BOX_THRESHOLD = box_threshold
        TEXT_THRESHOLD = text_threshold

        # setup the input image and text prompt for SAM 2 and Grounding DINO
        # VERY important: text queries need to be lowercased + end with a dot
        text = TEXT_PROMPT

        if not self.batch_set:
            self.sam2_predictor.set_image(image_source)
            self.batch_set = True

        boxes, confidences, labels = predict(
            model=self.grounding_model,
            image=image_t,
            caption=text,
            box_threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
        )

        if boxes.shape[0] < 1:

            #print(text + " not found in image.")
            return np.zeros((3, image.shape[0], image.shape[1])), np.zeros((3, image.shape[0], image.shape[1]))
        

        # process the box prompt for SAM 2
        h, w, _ = image_source.shape
        boxes = boxes * torch.Tensor([w, h, w, h])
        input_boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy()

        masks, scores, logits = self.sam2_predictor.predict(
            point_coords=None,
            point_labels=None,
            box=input_boxes,
            multimask_output=False,
        )

        # convert the shape to (n, H, W)
        if masks.ndim == 4:
            masks = masks.squeeze(1)

        confidences = confidences.numpy().tolist()
        class_names = labels

        labels = [
            f"{class_name} {confidence:.2f}"
            for class_name, confidence
            in zip(class_names, confidences)
        ]

        return masks, labels
    
    def prepare_images(self, imgs:list[np.ndarray]):

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        transformed_imgs = []
        pil_imgs = []
        for img in imgs:
            pil_img = Image.fromarray(img.astype(np.uint8), mode="RGB")
            image_t, _ = self.transform(pil_img, None)
            transformed_imgs.append(image_t.to(device))
            pil_imgs.append(pil_img)

        return transformed_imgs, pil_imgs

    def segment_batch_images(self, imgs, transformed_imgs, pil_imgs, prompt: str, box_threshold: float, text_threshold: float, new_batch=True):
        """
        Segment a batch of RGB numpy images using a text prompt.
        """

        if new_batch:
            self.batch_set = False

        # Ensure prompt format (GSAM2 convention)
        text = prompt.strip().lower()
        if not text.endswith('.'):
            text += '.'


        boxes_batch = []
        confidences_batch = []
        labels_batch = []

        with torch.no_grad():
            for image_t, pil_img in zip(transformed_imgs, pil_imgs):
                w, h = pil_img.size

                boxes, confidences, labels = predict(
                    model=self.grounding_model,
                    image=image_t,
                    caption=text,
                    box_threshold=box_threshold,
                    text_threshold=text_threshold,
                )

                # If no boxes found, append empty and continue
                if boxes is None or boxes.shape[0] < 1:
                    print("no boxes")
                    boxes_batch.append(torch.empty((0, 4)))
                    confidences_batch.append([])
                    labels_batch.append([])
                    continue

                # Convert from normalized cxcywh -> xyxy (in pixel space)
                boxes = boxes * torch.tensor([w, h, w, h], device=boxes.device)
                boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy")
                boxes_batch.append(boxes.cpu())
                confidences_batch.append(confidences)
                labels_batch.append(labels)

        # ---- SAM2 Segmentation ----
        # Use same image sources that DINO saw
        # TODO: carry out segmentation only if boxes_batch is not empty
        # has_any_boxes = any(boxes.shape[0] > 0 for boxes in boxes_batch)
        all_empty = all(boxes.shape[0] == 0 for boxes in boxes_batch)
        if all_empty:
            print("no boxes in batch")
            masks_batch = [np.zeros((0, imgs[i].shape[0], imgs[i].shape[1]), dtype=bool) 
                           for i in range(len(imgs))]
            scores_batch = [[] for _ in imgs]
            return masks_batch, scores_batch, boxes_batch
        
        valid_indices = [i for i, boxes in enumerate(boxes_batch) if boxes.shape[0] > 0]
        # if not valid_indices:  # Double check (should be caught by all_empty)
            # print("no valid boxes found")
            # masks_batch = [np.zeros((0, imgs[i].shape[0], imgs[i].shape[1]), dtype=bool) 
            #             for i in range(len(imgs))]
            # scores_batch = [[] for _ in imgs]
            # return masks_batch, scores_batch, boxes_batch
        
        # Only process images that have valid boxes
        valid_image_sources = [np.asarray(pil_imgs[i]) for i in valid_indices]
        valid_boxes = [boxes_batch[i] for i in valid_indices]

        self.sam2_predictor.set_image_batch(valid_image_sources)
        

        valid_masks_batch, valid_scores_batch, _ = self.sam2_predictor.predict_batch(
            point_coords_batch=None,
            point_labels_batch=None,
            box_batch=valid_boxes,
            multimask_output=False
        )

        # Convert masks to numpy for easier downstream use
        valid_masks_batch = [m.squeeze(1) if m.ndim == 4 else m for m in valid_masks_batch]
        
        # Reconstruct full batch with empty masks for images without boxes
        masks_batch = []
        scores_batch = []
        valid_idx = 0
        
        for i in range(len(imgs)):
            if i in valid_indices:
                masks_batch.append(valid_masks_batch[valid_idx])
                scores_batch.append(valid_scores_batch[valid_idx])
                valid_idx += 1
            else:
                # Empty mask for images with no detections
                masks_batch.append(np.zeros((0, imgs[i].shape[0], imgs[i].shape[1]), dtype=bool))
                scores_batch.append([])

        return masks_batch, scores_batch, boxes_batch
        
    def segment_batch_images_2(
        self,
        imgs,                      # (N,H,W,3) uint8
        prompts,                   # list[str], labels
        overwrite=True             # later prompts overwrite earlier ones
    ):
        """
        Uses GroundingDINO + SAM2 batch mode to create per-image semantic masks.
        Returns a list of (H,W) masks with integer semantic labels.
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        N, H, W, _ = imgs.shape
        K = len(prompts)
        labels = [prompt[0] for prompt in prompts]
        text_thresholds = [prompt[1] for prompt in prompts]
        box_thresholds = [prompt[2] for prompt in prompts]

        # Final semantic mask for each image
        label_masks = [np.zeros((H, W), dtype=np.int32) for _ in range(N)]

        # Pre-normalize prompts
        labels = [p.strip().lower() + "." if not p.endswith(".") else p for p in labels]

        # ----- 1) Run GroundingDINO for each prompt -----
        # Store per-image, per-prompt detections
        all_boxes = [[None for _ in range(K)] for _ in range(N)]

        with torch.no_grad():
            for pi, label in enumerate(labels):
                for i in range(N):

                    # Convert image to DINO expected format
                    img_pil = Image.fromarray(imgs[i])
                    img_t, _ = self.transform(img_pil, None)
                    img_t = img_t.to(device)
                    # this takes the bulk of the time (10x more than sam2)
                    # TODO: find a way to make gdino faster!
                    boxes, scores, labels = predict(
                        model=self.grounding_model,
                        image=img_t,
                        caption=label,
                        box_threshold=box_thresholds[pi],
                        text_threshold=text_thresholds[pi],
                    )

                    if boxes is None or boxes.shape[0] == 0:
                        continue

                    # Convert normalized cxcywh -> pixel xyxy
                    boxes = boxes * torch.tensor([W, H, W, H], device=boxes.device)
                    boxes = box_convert(boxes=boxes, in_fmt="cxcywh", out_fmt="xyxy")
                    all_boxes[i][pi] = boxes.cpu()

        # ----- 2) Build SAM2 batch inputs -----
        sam2_images = []
        sam2_boxes = []
        sam2_index_map = []   # (img_idx, prompt_idx)

        for img_idx in range(N):
            img_boxes_for_sam = []
            img_prompts_for_sam = []

            for pi in range(K):
                boxes = all_boxes[img_idx][pi]
                if boxes is not None and boxes.shape[0] > 0:
                    img_boxes_for_sam.append(boxes)
                    img_prompts_for_sam += [pi] * boxes.shape[0]  # which label index each box belongs to

            if len(img_boxes_for_sam) == 0:
                continue

            sam2_images.append(imgs[img_idx])
            sam2_boxes.append(torch.cat(img_boxes_for_sam, dim=0))
            sam2_index_map.append(img_prompts_for_sam)

        if len(sam2_images) == 0:
            # nothing detected anywhere
            return label_masks

        # ----- 3) Batch SAM2 segmentation -----
        self.sam2_predictor.set_image_batch(sam2_images)

        masks_list, _, _ = self.sam2_predictor.predict_batch(
            point_coords_batch=None,
            point_labels_batch=None,
            box_batch=sam2_boxes,
            multimask_output=False
        )

        # normalize dims: each entry → (num_masks, H, W)
        masks_list = [
            m.squeeze(1) if m.ndim == 4 else m
            for m in masks_list
        ]

        # ----- 4) Scatter SAM2 masks into per-image label masks -----
        out_idx = 0
        for img_idx in range(N):
            # Skip images with no detections
            if out_idx >= len(sam2_images):
                break

            boxes = sam2_boxes[out_idx]
            masks = masks_list[out_idx]
            label_assignments = sam2_index_map[out_idx]

            # Write into label mask
            for m, pi in zip(masks, label_assignments):
                if overwrite:
                    label_masks[img_idx][m > 0.5] = pi + 1
                else:
                    label_masks[img_idx][(m > 0.5) & (label_masks[img_idx] == 0)] = pi + 1

            out_idx += 1
        return label_masks