import torch
import tensorflow as tf

def torch_tensor_conversion(dataset, idx):

    image_id, image, instances, labels, attributes = dataset[idx]

    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image,dtype=torch.float32)

    image_width = attributes["width"]
    image_height = attributes["height"]

    num_keypoints = attributes["num_keypoints"]

    keypoints = []
    visibility = []
    category_labels = []
    bboxes = []

    for instance in instances:

        instance_keypoints = instance.get("keypoints",[])

        if len(instance_keypoints) == 0:
            instance_keypoints = [ [0.0, 0.0, 0.0] for _ in range(num_keypoints)]

        if len(instance_keypoints) < num_keypoints:
            instance_keypoints += [[0.0, 0.0, 0.0] for _ in range(num_keypoints - len(instance_keypoints))]

        instance_keypoints = instance_keypoints[:num_keypoints]

        xy = []
        vis = []

        for kp in instance_keypoints:
            x, y, v = kp
            x = x / image_width
            y = y / image_height

            xy.append([x, y])
            vis.append(v)

        keypoints.append(xy)
        visibility.append(vis)
        category_labels.append(instance.get("category_label",0))
        bbox = instance.get("bbox",[0, 0, 0, 0])
        bboxes.append(bbox)

    if len(keypoints) == 0:
        keypoints = torch.zeros((0, num_keypoints, 2),dtype=torch.float32)
        visibility = torch.zeros((0, num_keypoints),dtype=torch.float32)
        category_labels = torch.zeros((0,),dtype=torch.int64)
        bboxes = torch.zeros((0, 4),dtype=torch.float32)

    else:
        keypoints = torch.tensor(keypoints,dtype=torch.float32)
        visibility = torch.tensor(visibility,dtype=torch.float32)
        category_labels = torch.tensor(category_labels,dtype=torch.int64)
        bboxes = torch.tensor(bboxes,dtype=torch.float32)

        bboxes[:, 0] /= image_width
        bboxes[:, 1] /= image_height
        bboxes[:, 2] /= image_width
        bboxes[:, 3] /= image_height

    keypoint_mask = visibility > 0
    target = {"keypoints": keypoints,"visibility": visibility,"keypoint_mask": keypoint_mask,"category_labels": category_labels,"boxes": bboxes,"image_id": torch.tensor([image_id],dtype=torch.int64),}
    
    return image, target




def tf_tensor_conversion(dataset, idx):

    image_id, image, instances, labels, attributes = dataset[idx]

    if not isinstance(image, tf.Tensor):
        image = tf.convert_to_tensor(image,dtype=tf.float32)
    else:
        image = tf.cast(image,tf.float32)

    image_width = attributes["width"]
    image_height = attributes["height"]
    num_keypoints = attributes["num_keypoints"]

    keypoints = []
    visibility = []
    category_labels = []
    bboxes = []


    for instance in instances:

        instance_keypoints = instance.get("keypoints",[])
        if len(instance_keypoints) == 0:
            instance_keypoints = [[0.0, 0.0, 0.0]for _ in range(num_keypoints)]

        if len(instance_keypoints) < num_keypoints:
            instance_keypoints += [[0.0, 0.0, 0.0]for _ in range(num_keypoints - len(instance_keypoints))]

        instance_keypoints = instance_keypoints[:num_keypoints]

        xy = []
        vis = []

        for kp in instance_keypoints:

            x, y, v = kp
            x = x / image_width
            y = y / image_height

            xy.append([x, y])
            vis.append(v)

        keypoints.append(xy)
        visibility.append(vis)

        category_labels.append(instance.get("category_label",0))

        bbox = instance.get("bbox",[0.0, 0.0, 0.0, 0.0])

        x, y, w, h = bbox

        bbox = [
            x / image_width,
            y / image_height,
            w / image_width,
            h / image_height,
        ]

        bboxes.append(bbox)

    if len(keypoints) == 0:

        keypoints = tf.zeros([0, num_keypoints, 2],dtype=tf.float32)
        visibility = tf.zeros([0, num_keypoints],dtype=tf.float32)
        category_labels = tf.zeros([0],dtype=tf.int32)
        bboxes = tf.zeros([0, 4],dtype=tf.float32)
    else:

        keypoints = tf.convert_to_tensor(keypoints,dtype=tf.float32)
        visibility = tf.convert_to_tensor(visibility,dtype=tf.float32)
        category_labels = tf.convert_to_tensor(category_labels,dtype=tf.int32)
        bboxes = tf.convert_to_tensor(bboxes,dtype=tf.float32)

    keypoint_mask = visibility > 0

    target = {"keypoints": keypoints,"visibility": visibility,"keypoint_mask": keypoint_mask,"category_labels": category_labels,"boxes": bboxes,"image_id": tf.convert_to_tensor([image_id],dtype=tf.int64)}

    return image, target
