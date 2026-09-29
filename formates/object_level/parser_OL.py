import os
from PIL import Image
from pycocotools.coco import COCO


class COCOObjectLevelParser:

    def __init__(self,dataset_dir,annotation_file="_annotations.coco.json",split="train",shape_type="bbox",transforms=None):

        self.dataset_dir = dataset_dir
        self.split = split
        self.shape_type = shape_type
        self.transforms = transforms

        supported_shapes = ["bbox","obb","polygon","polyline","line","point","circle","ellipse","freehand"]

        if shape_type not in supported_shapes:
            raise ValueError(f"shape_type must be one of {supported_shapes}")

        # Image directory
        self.image_dir = os.path.join(dataset_dir,split)

        # Annotation file
        annotation_file_path = os.path.join(self.image_dir,annotation_file)

        # Load COCO
        self.coco = COCO(annotation_file_path)

        # Image IDs
        self.image_ids = self.coco.getImgIds()

        # Categories
        cat_ids = sorted(self.coco.getCatIds())

        self.num_classes = len(cat_ids)

        self.cat_id_to_label = { cat_id: i + 1 for i, cat_id in enumerate(cat_ids)}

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

        annotation_ids = self.coco.getAnnIds(imgIds=image_id)

        annotations = self.coco.loadAnns(annotation_ids)

        objects = []

        for ann in annotations:

            category_id = ann.get("category_id")

            label = self.cat_id_to_label.get(category_id)

            if label is None:
                continue

            obj = {"label": label,"category_id": category_id,"annotation_id": ann["id"]}

            if self.shape_type == "bbox":
                x, y, w, h = ann["bbox"]
                if w <= 0 or h <= 0:
                    continue

                obj["bbox"] = [x, y, x + w, y + h]


            elif self.shape_type == "polygon":
                obj["polygon"] = ann.get("segmentation",[])

            elif self.shape_type == "obb":
                obj["obb"] = ann.get("obb",None)

            elif self.shape_type == "polyline":
                obj["polyline"] = ann.get("polyline",None)

            elif self.shape_type == "line":

                obj["line"] = ann.get("line",None)


            elif self.shape_type == "point":
                obj["point"] = ann.get("point",None)

            elif self.shape_type == "circle":

                obj["circle"] = ann.get("circle",None)

            elif self.shape_type == "ellipse":

                obj["ellipse"] = ann.get("ellipse",None)

            elif self.shape_type == "freehand":

                obj["freehand"] = ann.get("freehand",None)

            objects.append(obj)

        if self.transforms is not None:
            image = self.transforms(image)

        return image_id, image, objects
