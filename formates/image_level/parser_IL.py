import os 
from PIL import  Image
from pycocotools.coco import COCO

class COCOImageLevelParser:

    def __init__(self,dataset_dir = None,split = "train",annotation_file = "_annotations.coco.json",transforms=None,classification_type="multi_label"):
        # self.image_dir = image_dir
        # self.coco = COCO(annotation_file)
        self.image_dir = os.path.join(dataset_dir,split)
        annotation_file_path = os.path.join(dataset_dir,split,annotation_file)
        self.coco = COCO(annotation_file_path)
        self.transforms = transforms

        self.classification_type = classification_type

        if classification_type not in ["single","multi_label"]:
            raise ValueError("classification_type must be ""'single' or 'multi_label'")

        self.image_ids = self.coco.getImgIds()
        cat_ids = sorted(self.coco.getCatIds())
        self.num_classes = len(cat_ids)
        self.cat_id_to_label = {cat_id: i + 1 for i, cat_id in enumerate(cat_ids)}

        # Optional reverse mapping
        self.label_to_cat_id = {label: cat_id for cat_id, label in self.cat_id_to_label.items()}
        self.categories = self.coco.loadCats(cat_ids)
        self.cat_id_to_name = {cat["id"]: cat["name"] for cat in self.categories}

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):

        image_id = self.image_ids[idx]
        image_info = self.coco.loadImgs(image_id)[0]
        image_path = os.path.join(self.image_dir,image_info["file_name"])
        image = Image.open(image_path).convert("RGB")
        annotation_ids = self.coco.getAnnIds(imgIds=image_id)
        annotations = self.coco.loadAnns(annotation_ids)
        category_ids = []

        for ann in annotations:
            category_id = ann["category_id"]
            if category_id in self.cat_id_to_label:
                category_ids.append(category_id)
        category_ids = sorted(set(category_ids))

        labels = [self.cat_id_to_label[cat_id]for cat_id in category_ids]

        if self.classification_type == "single":

            if len(labels) == 0:
                label = 0

            elif len(labels) == 1:
                label = labels[0]

            else:
                raise ValueError(f"Image {image_id} contains multiple "f"classes {labels}, but single "f"classification was requested.")

            target = label
        else:

            target = labels

        attributes = {"width": image_info.get("width"),"height": image_info.get("height"),"file_name": image_info.get("file_name"),}

        for key in ["license","flickr_url","coco_url","date_captured",]:
            if key in image_info:
                attributes[key] = image_info[key]

        if self.transforms is not None:
            image = self.transforms(image)

        # return {"image_id": image_id,"image": image,"target": target,"labels": labels,"attributes": attributes}
        return  image_id, image, target, labels, attributes
