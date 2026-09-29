import torch
import tensorflow as tf

def torch_tensor_conversion(dataset, idx):

    image_id, image, target  = dataset[idx]

    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image,dtype=torch.float32)

    if dataset.segmentation_type in ["binary","semantic"]:
        mask = torch.as_tensor(target["mask"],dtype=torch.int64)
        target = {"mask": mask,"image_id": torch.tensor([image_id],dtype=torch.int64)}

    elif dataset.segmentation_type == "instance":
        masks = target["masks"]
        if len(masks) > 0:
            masks = torch.as_tensor(masks,dtype=torch.uint8)
        else:
            # image should be [C, H, W]
            height = image.shape[-2]
            width = image.shape[-1]
            masks = torch.zeros((0, height, width),dtype=torch.uint8)
        labels = torch.as_tensor(target["labels"],dtype=torch.int64)
        annotation_ids = torch.as_tensor(target["annotation_ids"],dtype=torch.int64)
        target = {"masks": masks,"labels": labels,"annotation_ids": annotation_ids,"image_id": torch.tensor([image_id],dtype=torch.int64)}

    elif dataset.segmentation_type == "panoptic":
        panoptic_mask = torch.as_tensor(target["panoptic_mask"],dtype=torch.int64)
        target = {"panoptic_mask": panoptic_mask,"segments_info": target["segments_info"],"image_id": torch.tensor([image_id],dtype=torch.int64)}

    elif dataset.segmentation_type == "alpha":
        alpha = torch.as_tensor(target["alpha"],dtype=torch.float32)
        target = {"alpha": alpha,"image_id": torch.tensor([image_id],dtype=torch.int64)}
    else:
        raise ValueError(f"Unsupported segmentation type: "f"{dataset.segmentation_type}")
    
    return image, target




def tf_tensor_conversion(dataset, idx):

    image_id, image, target  = dataset[idx]
    

    if not isinstance(image, tf.Tensor):
        image = tf.convert_to_tensor(image,dtype=tf.float32)

    if dataset.segmentation_type in ["binary","semantic"]:

        mask = tf.convert_to_tensor(target["mask"],dtype=tf.int32)
        target = {"mask": mask,"image_id": tf.convert_to_tensor([image_id],dtype=tf.int32)}

    elif dataset.segmentation_type == "instance":
        masks = target["masks"]
        if len(masks) > 0:
            masks = tf.convert_to_tensor(masks,dtype=tf.uint8)
        else:
            masks = tf.zeros([0, image.shape[0], image.shape[1]],dtype=tf.uint8)

        labels = tf.convert_to_tensor(target["labels"],dtype=tf.int32)
        annotation_ids = tf.convert_to_tensor(target["annotation_ids"],dtype=tf.int32)
        target = {"masks": masks,"labels": labels,"annotation_ids": annotation_ids,"image_id": tf.convert_to_tensor([image_id],dtype=tf.int32)}
    
    elif dataset.segmentation_type == "panoptic":
        panoptic_mask = tf.convert_to_tensor(target["panoptic_mask"],dtype=tf.int32)
        target = {"panoptic_mask": panoptic_mask,"segments_info": target["segments_info"],"image_id": tf.convert_to_tensor([image_id],dtype=tf.int32)}


    elif dataset.segmentation_type == "alpha":
        alpha = tf.convert_to_tensor(target["alpha"],dtype=tf.float32)
        target = {"alpha": alpha,"image_id": tf.convert_to_tensor([image_id],dtype=tf.int32)}

    else:
        raise ValueError(f"Unsupported segmentation type: "f"{dataset.segmentation_type}")

    return image, target