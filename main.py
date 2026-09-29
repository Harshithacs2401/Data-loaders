import os 
from dependency import load_yaml
from PIL import  Image
from pycocotools.coco import COCO
# import torch
# import torchvision.transforms as T
# from torch.utils.data import Dataset, DataLoader
 
data = load_yaml(r"C:\Users\TITAN\Desktop\image_preprocessig\config.yaml")



data_path = data["full_path"]
train_path = os.path.join(data_path,data["train_folder_name"])
train_annotation_path = os.path.join(data_path,data["train_annotation_name"])
val_path = os.path.join(data_path,data["val_folder_name"])
val_annotation_path = os.path.join(data_path,data["val_annotation_name"])

class COCOParser:
    def __init__(self, image_dir, annotation_file, transforms=None):
        self.image_dir = image_dir
        self.coco = COCO(annotation_file)
        self.transforms = transforms

        # Image IDs
        self.image_ids = list(self.coco.imgToAnns.keys())

        # If some images have no annotations, include them too
        all_image_ids = self.coco.getImgIds()

        self.image_ids = all_image_ids

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):

        image_id = self.image_ids[idx]

        # Get image information
        image_info = self.coco.loadImgs(image_id)[0]

        image_path = os.path.join(
            self.image_dir,
            image_info["file_name"]
        )

        # Load image
        image = Image.open(image_path).convert("RGB")

        # Get annotation IDs
        annotation_ids = self.coco.getAnnIds(
            imgIds=image_id,
            iscrowd=None
        )

        annotations = self.coco.loadAnns(annotation_ids)

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in annotations:

            # COCO bbox:
            # [x, y, width, height]

            x, y, w, h = ann["bbox"]

            # Convert to:
            # [x1, y1, x2, y2]

            x1 = x
            y1 = y
            x2 = x + w
            y2 = y + h

            # Ignore invalid boxes
            if w <= 0 or h <= 0:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(ann["category_id"])
            areas.append(ann["area"])
            iscrowd.append(ann.get("iscrowd", 0))

        return boxes,labels,areas,iscrowd

        # # Convert annotations to tensors
        # boxes = torch.as_tensor(
        #     boxes,
        #     dtype=torch.float32
        # ).reshape(-1, 4)

        # labels = torch.as_tensor(
        #     labels,
        #     dtype=torch.int64
        # )

        # areas = torch.as_tensor(
        #     areas,
        #     dtype=torch.float32
        # )

        # iscrowd = torch.as_tensor(
        #     iscrowd,
        #     dtype=torch.int64
        # )

        # target = {
        #     "boxes": boxes,
        #     "labels": labels,
        #     "image_id": torch.tensor([image_id]),
        #     "area": areas,
        #     "iscrowd": iscrowd
        # }

        # # Image transformation
        # if self.transforms:
        #     image = self.transforms(image)

        # return image, target
