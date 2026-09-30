import os
import json
import numpy as np
from PIL import Image


class COCODenseMapParser:

    def __init__(self,dataset_dir=None,split="train",annotation_file="_annotations.coco.json",transforms=None,map_type="depth",map_dir=None):

        self.dataset_dir = dataset_dir
        self.split = split
        self.image_dir = os.path.join(dataset_dir,split)
        annotation_file_path = os.path.join(dataset_dir,split,annotation_file)

        self.transforms = transforms
        self.map_type = map_type

        valid_map_types = ["depth","surface_normal","optical_flow","heatmap"]

        if map_type not in valid_map_types:
            raise ValueError(f"map_type must be one of {valid_map_types}")

        if map_dir is None:
            self.map_dir = os.path.join(self.image_dir,map_type)

        else:
            self.map_dir = os.path.join(dataset_dir,split,map_dir)

        with open(annotation_file_path,"r") as f:
            self.annotations = json.load(f)

        self.images = self.annotations.get("images",[])
        self.image_ids = [image["id"] for image in self.images]
        self.image_id_to_info = {image["id"]: image for image in self.images}
        self.map_annotations = {}

        for annotation in self.annotations.get("annotations",[]):

            image_id = annotation.get("image_id")
            map_file = annotation.get("map_file")

            if map_file is not None:
                self.map_annotations[image_id] = annotation

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.image_id_to_info[image_id]

        image_path = os.path.join(self.image_dir,image_info["file_name"])
        image = Image.open(image_path).convert("RGB")
        annotation = self.map_annotations.get(image_id)

        if annotation is None:

            raise ValueError(f"No dense map annotation found for image_id={image_id}")

        map_file = annotation["map_file"]

        map_path = os.path.join(self.map_dir,map_file)

        dense_map = self._load_dense_map(map_path)

        attributes = {"width": image_info.get("width"),

            "height": image_info.get("height"),

            "file_name": image_info.get("file_name"),

            "map_file": map_file,

            "map_type": self.map_type,

            "map_height": dense_map.shape[0],

            "map_width": dense_map.shape[1],

            "map_channels": (1 if dense_map.ndim == 2 else dense_map.shape[-1])}


        for key in ["license","flickr_url","coco_url","date_captured",]:

            if key in image_info:
                attributes[key] = image_info[key]

        if self.transforms is not None:
            image = self.transforms(image)

        return (image_id,image,dense_map,attributes)


    def _load_dense_map(self, map_path):

        if not os.path.exists(map_path):
            raise FileNotFoundError(f"Dense map not found: {map_path}")

        if self.map_type == "depth":
            return self._load_depth(map_path)

        elif self.map_type == "surface_normal":
            return self._load_surface_normal(map_path)

        elif self.map_type == "optical_flow":
            return self._load_optical_flow(map_path)

        elif self.map_type == "heatmap":

            return self._load_heatmap(map_path)

    def _load_depth(self, path):

        if path.endswith(".npy"):
            depth = np.load(path)
        else:
            depth = np.array(Image.open(path))

        if depth.ndim == 2:
            depth = depth[..., None]

        return depth.astype(np.float32)

    def _load_surface_normal(self, path):

        normal = np.array(Image.open(path))
        if normal.dtype == np.uint8:
            normal = (normal.astype(np.float32)/ 255.0)
            normal = (normal * 2.0- 1.0)

        else:
            normal = normal.astype(np.float32)

        return normal

    def _load_optical_flow(self, path):


        if path.endswith(".npy"):
            flow = np.load(path)
        else:
            raise ValueError(
                "Optical flow should preferably "
                "be stored as .npy with shape [H,W,2]")

        flow = flow.astype(np.float32)

        if flow.ndim != 3 or flow.shape[-1] != 2:
            raise ValueError("Optical flow must have shape [H,W,2]")

        return flow

    def _load_heatmap(self, path):

        if path.endswith(".npy"):
            heatmap = np.load(path)
        else:
            heatmap = np.array(Image.open(path))
        heatmap = heatmap.astype(np.float32)

        if heatmap.ndim == 2:
            heatmap = heatmap[..., None]
        return heatmap
