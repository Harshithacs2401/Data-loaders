import torch
import tensorflow as tf

def torch_tensor_conversion(dataset, idx):

    image_id, image, label, labels, attributes = dataset[idx]

    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image,dtype=torch.float32)

    num_classes = dataset.num_classes

    if dataset.classification_type == "single":

        label = torch.tensor(label,dtype=torch.int64)
    elif dataset.classification_type == "multi_label":

        label_ids = torch.as_tensor(label,dtype=torch.int64)
        label = torch.zeros(num_classes,dtype=torch.float32)
        if len(label_ids) > 0:
            label[label_ids - 1] = 1.0

    else:
        raise ValueError(
            "classification_type must be "
            "'single' or 'multi_label'")

    target = {
        "label": label,
        "image_id": torch.tensor([image_id],dtype=torch.int64)}
    return image, target



def tf_tensor_conversion(dataset, idx):

    image_id, image, label, labels, attributes = dataset[idx]
    num_classes = dataset.num_classes
    if not isinstance(image, tf.Tensor):
        image = tf.convert_to_tensor(image,dtype=tf.float32)

    if dataset.classification_type == "single":
        label = tf.convert_to_tensor(label,dtype=tf.int32)

    elif dataset.classification_type == "multi_label":
        label_ids = tf.convert_to_tensor(label,dtype=tf.int32)
        label = tf.zeros(num_classes,dtype=tf.float32)
        if tf.size(label_ids) > 0:
            indices = tf.expand_dims(label_ids - 1,axis=1)
            label = tf.tensor_scatter_nd_update(label,indices,tf.ones(tf.shape(label_ids),dtype=tf.float32))

    else:
            raise ValueError(
                "classification_type must be "
                "'single' or 'multi_label'")
    
    image_id = tf.convert_to_tensor([image_id],dtype=tf.int32)

    target = {"label": label,"image_id": image_id}

    return image, target

