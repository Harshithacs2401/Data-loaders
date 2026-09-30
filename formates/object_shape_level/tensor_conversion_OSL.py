import torch
import tensorflow as tf

def torch_tensor_conversion(dataset, idx):

    image_id, image, objects = dataset[idx]

    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image,dtype=torch.float32)

    labels = []
    category_ids = []
    annotation_ids = []
    geometries = []

    for obj in objects:

        labels.append(obj["label"])
        category_ids.append(obj["category_id"])
        annotation_ids.append(obj["annotation_id"])

        if dataset.shape_type == "bbox":
            geometry = torch.tensor(obj["bbox"],dtype=torch.float32)

        elif dataset.shape_type == "obb":
            geometry = torch.tensor(obj["obb"],dtype=torch.float32)

        elif dataset.shape_type == "polygon":
            geometry = torch.tensor(obj["polygon"],dtype=torch.float32)

        elif dataset.shape_type == "polyline":
            geometry = torch.tensor(obj["polyline"],dtype=torch.float32)

        elif dataset.shape_type == "line":
            geometry = torch.tensor(obj["line"],dtype=torch.float32)

        elif dataset.shape_type == "point":
            geometry = torch.tensor(obj["point"],dtype=torch.float32)

        elif dataset.shape_type == "circle":
            geometry = torch.tensor(obj["circle"],dtype=torch.float32)

        elif dataset.shape_type == "ellipse":
            geometry = torch.tensor(obj["ellipse"],dtype=torch.float32)

        elif dataset.shape_type == "freehand":
            geometry = torch.tensor(obj["freehand"],dtype=torch.float32)

        else:
            raise ValueError(f"Unsupported shape type: "f"{dataset.shape_type}")

        geometries.append(geometry)

    labels = torch.tensor(labels,dtype=torch.int64)

    category_ids = torch.tensor(category_ids,dtype=torch.int64)

    annotation_ids = torch.tensor(annotation_ids,dtype=torch.int64)

    target = {
        "labels": labels,
        "category_ids": category_ids,
        "annotation_ids": annotation_ids,
        "geometry": geometries,
        "image_id": torch.tensor([image_id],dtype=torch.int64)}
    return image, target



def tf_tensor_conversion(dataset, idx):

    image_id, image, objects = dataset[idx]
    

    if not isinstance(image, tf.Tensor):
        image = tf.convert_to_tensor(image,dtype=tf.float32)

    labels = []
    category_ids = []
    annotation_ids = []
    geometries = []

    for obj in objects:
        
        labels.append(obj["label"])
        category_ids.append(obj["category_id"])
        annotation_ids.append(obj["annotation_id"])

        if dataset.shape_type == "bbox":
            geometry = tf.convert_to_tensor(obj["bbox"],dtype=tf.float32)

        elif dataset.shape_type == "obb":
            geometry = tf.convert_to_tensor(obj["obb"],dtype=tf.float32)

        elif dataset.shape_type == "polygon":
            geometry = tf.convert_to_tensor(obj["polygon"],dtype=tf.float32)

        elif dataset.shape_type == "polyline":
            geometry = tf.convert_to_tensor(obj["polyline"],dtype=tf.float32)

        elif dataset.shape_type == "line":
            geometry = tf.convert_to_tensor(obj["line"],dtype=tf.float32)

        elif dataset.shape_type == "point":
            geometry = tf.convert_to_tensor(obj["point"],dtype=tf.float32)

        elif dataset.shape_type == "circle":
            geometry = tf.convert_to_tensor(obj["circle"],dtype=tf.float32)

        elif dataset.shape_type == "ellipse":
            geometry = tf.convert_to_tensor(obj["ellipse"],dtype=tf.float32)

        elif dataset.shape_type == "freehand":
            geometry = tf.convert_to_tensor(obj["freehand"],dtype=tf.float32)

        else:
            raise ValueError(f"Unsupported shape type: "f"{dataset.shape_type}")

        geometries.append(geometry)

    labels = tf.convert_to_tensor(labels,dtype=tf.int32)
    category_ids = tf.convert_to_tensor(category_ids,dtype=tf.int32)
    annotation_ids = tf.convert_to_tensor(annotation_ids,dtype=tf.int32)

    image_id = tf.convert_to_tensor([image_id],dtype=tf.int32)

    target = {
        "labels": labels,
        "category_ids": category_ids,
        "annotation_ids": annotation_ids,
        "geometry": geometries,
        "image_id": image_id}

    return image, target

