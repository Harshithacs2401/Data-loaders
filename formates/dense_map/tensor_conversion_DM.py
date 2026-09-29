import torch
import tensorflow as tf

def torch_tensor_conversion(dataset, idx):

    image_id, image, dense_map, attributes = dataset[idx]

    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(
            image,
            dtype=torch.float32
        )
    else:
        image = image.float()

    if not isinstance(dense_map, torch.Tensor):
        dense_map = torch.as_tensor(dense_map,dtype=torch.float32)
    else:
        dense_map = dense_map.float()

    if dense_map.ndim == 2:
        dense_map = dense_map.unsqueeze(-1)

    target = {"dense_map": dense_map,"image_id": torch.tensor([image_id],dtype=torch.int64)}
    return image, target



def tf_tensor_conversion(dataset, idx):

    image_id, image, dense_map, attributes = dataset[idx]
    
    if not isinstance(image, tf.Tensor):
        image = tf.convert_to_tensor(image,dtype=tf.float32)
    else:
        image = tf.cast(image,tf.float32)


    if not isinstance(dense_map, tf.Tensor):
        dense_map = tf.convert_to_tensor(dense_map,dtype=tf.float32)
    else:
        dense_map = tf.cast(dense_map,tf.float32)

    if len(dense_map.shape) == 2:
        dense_map = tf.expand_dims(dense_map,axis=-1)

    target = {"dense_map": dense_map,"image_id": tf.convert_to_tensor([image_id],dtype=tf.int64)}

    return image, target