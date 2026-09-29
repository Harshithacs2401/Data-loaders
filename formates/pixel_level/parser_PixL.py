import os
import numpy as np
from PIL import Image
from pycocotools.coco import COCO
from pycocotools import mask as mask_utils


class COCOPixelLevelParser:

    def __init__(self,dataset_dir,annotation_file="_annotations.coco.json",split="train",segmentation_type="instance",transforms=None):

        self.dataset_dir = dataset_dir
        self.split = split
        self.segmentation_type = segmentation_type
        self.transforms = transforms

        supported_types = ["binary","semantic","instance","panoptic","alpha"]

        if segmentation_type not in supported_types:
            raise ValueError(f"segmentation_type must be one of "f"{supported_types}")

        self.image_dir = os.path.join(dataset_dir,split)

        annotation_file_path = os.path.join(self.image_dir,annotation_file)

        self.coco = COCO(annotation_file_path)

        self.image_ids = self.coco.getImgIds()
        cat_ids = sorted(self.coco.getCatIds())
        self.num_classes = len(cat_ids)
        self.cat_id_to_label = {cat_id: i + 1 for i, cat_id in enumerate(cat_ids)}
        self.label_to_cat_id = { label: cat_id for cat_id, label in self.cat_id_to_label.items()}
        self.categories = self.coco.loadCats(cat_ids)
        self.cat_id_to_name = { cat["id"]: cat["name"] for cat in self.categories}

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.coco.loadImgs(image_id)[0]
        image_path = os.path.join(self.image_dir,image_info["file_name"])
        image = Image.open(image_path).convert("RGB")
        width = image_info["width"]
        height = image_info["height"]

    

        annotation_ids = self.coco.getAnnIds(imgIds=image_id)
        annotations = self.coco.loadAnns(annotation_ids)


        if self.segmentation_type == "binary":
            mask = np.zeros((height, width),dtype=np.uint8)

            for ann in annotations:

                if "segmentation" not in ann:
                    continue
                ann_mask = self._annotation_to_mask(ann,height,width)

                mask = np.maximum(mask,ann_mask)

            target = {"mask": mask,"image_id": image_id}


        elif self.segmentation_type == "semantic":

            mask = np.zeros((height, width),dtype=np.int32)
            for ann in annotations:

                if "segmentation" not in ann:
                    continue

                category_id = ann["category_id"]
                label = self.cat_id_to_label.get(category_id)

                if label is None:
                    continue

                ann_mask = self._annotation_to_mask(ann,height,width)
                mask[ann_mask > 0] = label

            target = {"mask": mask,"image_id": image_id}


        elif self.segmentation_type == "instance":

            masks = []
            labels = []
            annotation_ids = []

            for ann in annotations:

                if "segmentation" not in ann:
                    continue

                category_id = ann["category_id"]

                label = self.cat_id_to_label.get(category_id)

                if label is None:
                    continue

                ann_mask = self._annotation_to_mask(ann,height,width)

                masks.append(ann_mask)
                labels.append(label)
                annotation_ids.append(
                    ann["id"]
                )

            target = {"masks": masks,"labels": labels,"annotation_ids": annotation_ids,"image_id": image_id}


        elif self.segmentation_type == "panoptic":

            raise NotImplementedError(
                "COCO panoptic segmentation uses "
                "a separate panoptic annotation format. "
                "Load the panoptic PNG and "
                "segments_info separately."
            )


        elif self.segmentation_type == "alpha":

            alpha = np.zeros((height, width),dtype=np.float32)

            for ann in annotations:
                if "alpha" not in ann:
                    continue

                alpha_mask = np.asarray(ann["alpha"],dtype=np.float32)
                alpha = np.maximum(alpha,alpha_mask)

            target = {"alpha": alpha,"image_id": image_id}


        if self.transforms is not None:
            image = self.transforms(image)

        return image_id, image, target


    def _annotation_to_mask(self,ann,height,width):

        segmentation = ann["segmentation"]

        if isinstance(segmentation,list):
            rles = mask_utils.frPyObjects(segmentation,height,width)
            rle = mask_utils.merge(rles)

        elif isinstance(segmentation,dict):

            if isinstance(segmentation["counts"],list):
                rle = mask_utils.frPyObjects(segmentation,height,width)
            else:
                rle = segmentation

        else:

            raise ValueError("Unsupported COCO segmentation format")

        mask = mask_utils.decode(rle)

        if mask.ndim == 3:
            mask = np.any(mask,axis=2)

        return mask.astype(np.uint8)
