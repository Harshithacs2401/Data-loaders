import os
from PIL import Image
from pycocotools.coco import COCO


class COCOKeypointLevelParser:

    def __init__(self,dataset_dir=None,split="train",annotation_file="_annotations.coco.json",transforms=None,keypoint_type="keypoints"):
        self.image_dir = os.path.join(dataset_dir, split)
        annotation_file_path = os.path.join(dataset_dir, split, annotation_file)
        self.coco = COCO(annotation_file_path)
        self.transforms = transforms
        self.keypoint_type = keypoint_type

        valid_types = ["keypoints","landmarks","facial_landmarks","skeleton","human_pose"]

        if keypoint_type not in valid_types:
            raise ValueError(f"keypoint_type must be one of {valid_types}")
        self.image_ids = self.coco.getImgIds()
        cat_ids = sorted(self.coco.getCatIds())
        self.num_classes = len(cat_ids)
        self.cat_id_to_label = {cat_id: i + 1 for i, cat_id in enumerate(cat_ids)}
        self.label_to_cat_id = {label: cat_id for cat_id, label in self.cat_id_to_label.items()}
        self.categories = self.coco.loadCats(cat_ids)
        self.cat_id_to_name = {cat["id"]: cat["name"] for cat in self.categories}


        self.keypoints = []
        self.num_keypoints = 0
        self.skeleton = []

        for category in self.categories:

            if "keypoints" in category:
                self.keypoints = category["keypoints"]
                self.num_keypoints = len(self.keypoints)

            if "skeleton" in category:
                self.skeleton = category["skeleton"]

            # Usually only one category contains the keypoint
            # definition in standard COCO datasets.
            if self.num_keypoints > 0:
                break

        self.keypoint_name_to_index = { name: i for i, name in enumerate(self.keypoints)}

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):

        image_id = self.image_ids[idx]

        image_info = self.coco.loadImgs(image_id)[0]

        image_path = os.path.join(self.image_dir,image_info["file_name"])

        image = Image.open(image_path).convert("RGB")

        annotation_ids = self.coco.getAnnIds(imgIds=image_id)

        annotations = self.coco.loadAnns(annotation_ids)

        instances = []

        category_ids = []

        for ann in annotations:

            category_id = ann.get("category_id")

            if category_id in self.cat_id_to_label:
                category_ids.append(category_id)

            keypoints = ann.get("keypoints", [])

            num_keypoints = ann.get("num_keypoints",0)

            parsed_keypoints = []

            if keypoints:

                parsed_keypoints = [keypoints[i:i + 3] for i in range(0,len(keypoints),3)]

            instance = {
                "annotation_id": ann.get("id"),
                "category_id": category_id,
                "category_label": self.cat_id_to_label.get(category_id),
                "category_name": self.cat_id_to_name.get(category_id),
                "keypoints": parsed_keypoints,
                "num_keypoints": num_keypoints,
                "bbox": ann.get("bbox"),
                "area": ann.get("area"),
                "iscrowd": ann.get("iscrowd",0)}
            instances.append(instance)
        category_ids = sorted(set(category_ids))

        labels = [self.cat_id_to_label[cat_id] for cat_id in category_ids]
        attributes = {"width": image_info.get("width"),"height": image_info.get("height"),"file_name": image_info.get("file_name"),}

        for key in ["license","flickr_url","coco_url","date_captured",]:
            if key in image_info:
                attributes[key] = image_info[key]

        attributes["keypoint_names"] = self.keypoints
        attributes["num_keypoints"] = self.num_keypoints
        attributes["skeleton"] = self.skeleton

        if self.transforms is not None:
            image = self.transforms(image)

        return image_id,image,instances,labels,attributes
        
