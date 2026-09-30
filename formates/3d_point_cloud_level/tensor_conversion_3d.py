import torch
import tensorflow as tf

def torch_tensor_conversion(dataset, idx):

    image_id, pointcloud, target = dataset[idx]

    if not isinstance(pointcloud, torch.Tensor):pointcloud = torch.as_tensor(pointcloud,dtype=torch.float32)

    if dataset.annotation_type == "3d_bbox":
        target = {"boxes": torch.as_tensor(target["boxes"],dtype=torch.float32),"labels": torch.as_tensor(target["labels"],dtype=torch.int64),"annotation_ids": torch.as_tensor(target["annotation_ids"],dtype=torch.int64),"image_id": torch.tensor([image_id],dtype=torch.int64)}

    elif dataset.annotation_type == "3d_cuboid":
        target = {"cuboids": torch.as_tensor(target["cuboids"],dtype=torch.float32),"labels": torch.as_tensor(target["labels"],dtype=torch.int64),"annotation_ids": torch.as_tensor(target["annotation_ids"],dtype=torch.int64),"image_id": torch.tensor([image_id],dtype=torch.int64)}

    elif dataset.annotation_type in ["3d_point","keypoint"]:
        target = {"points": torch.as_tensor(target["points"],dtype=torch.float32),"labels": torch.as_tensor(target["labels"],dtype=torch.int64),"annotation_ids": torch.as_tensor(target["annotation_ids"],dtype=torch.int64),"image_id": torch.tensor([image_id],dtype=torch.int64)}

    elif dataset.annotation_type == "pointcloud_segmentation":
        target = {"labels": torch.as_tensor(target["labels"],dtype=torch.int64),"instance_ids": torch.as_tensor(target["instance_ids"],dtype=torch.int64),"image_id": torch.tensor([image_id],dtype=torch.int64)}

    elif dataset.annotation_type == "voxel":
        voxel_labels = []

        for item in target["voxel_labels"]:

            voxel_labels.append({"voxels": torch.as_tensor(item["voxels"],dtype=torch.int64),"label": ( None if item["label"] is None else torch.tensor(item["label"],dtype=torch.int64)),"annotation_id": torch.tensor(item["annotation_id"],dtype=torch.int64)})
        target = {"voxel_labels": voxel_labels,"image_id": torch.tensor([image_id],dtype=torch.int64)}

    elif dataset.annotation_type in ["mesh","polygon"]:

        meshes = []
        for mesh in target["meshes"]:
            meshes.append({"vertices": torch.as_tensor(mesh["vertices"],dtype=torch.float32),"faces": torch.as_tensor(mesh["faces"],dtype=torch.int64)})
        target = {"meshes": meshes,"labels": torch.as_tensor(target["labels"],dtype=torch.int64),"annotation_ids": torch.as_tensor(target["annotation_ids"],dtype=torch.int64),"image_id": torch.tensor([image_id],dtype=torch.int64)}

    elif dataset.annotation_type == "camera_pose":

        poses = []
        for pose in target["poses"]:
            poses.append({"matrix": torch.as_tensor(pose["matrix"],dtype=torch.float32),"annotation_id": torch.tensor(pose["annotation_id"],dtype=torch.int64)})
        target = {"poses": poses,"image_id": torch.tensor([image_id],dtype=torch.int64)}

    elif dataset.annotation_type in ["polyline","lane"]:
        polylines = [torch.as_tensor(polyline,dtype=torch.float32) for polyline in target["polylines"]]
        target = {"polylines": polylines,"labels": torch.as_tensor(target["labels"],dtype=torch.int64),"annotation_ids": torch.as_tensor(target["annotation_ids"],dtype=torch.int64),"image_id": torch.tensor([image_id],dtype=torch.int64)}

    else:

        raise ValueError(
            "annotation_type must be one of "
            "'3d_bbox', '3d_cuboid', '3d_point', "
            "'keypoint', 'pointcloud_segmentation', "
            "'voxel', 'mesh', 'polygon', "
            "'camera_pose', 'polyline', or 'lane'")

    return pointcloud, target



def tf_tensor_conversion(dataset, idx):

    image_id, pointcloud, target = dataset[idx]

    if not isinstance(pointcloud, tf.Tensor):
        pointcloud = tf.convert_to_tensor(pointcloud,dtype=tf.float32)
    image_id = tf.convert_to_tensor([image_id],dtype=tf.int32)
    if dataset.annotation_type == "3d_bbox":
        target = {"boxes": tf.convert_to_tensor(target["boxes"],dtype=tf.float32),"labels": tf.convert_to_tensor(target["labels"],dtype=tf.int32),"annotation_ids": tf.convert_to_tensor(target["annotation_ids"],dtype=tf.int32),"image_id": image_id}

    elif dataset.annotation_type == "3d_cuboid":
        target = {"cuboids": tf.convert_to_tensor(target["cuboids"],dtype=tf.float32),"labels": tf.convert_to_tensor(target["labels"],dtype=tf.int32),"annotation_ids": tf.convert_to_tensor(target["annotation_ids"],dtype=tf.int32),"image_id": image_id}

    elif dataset.annotation_type in ["3d_point","keypoint"]:
        target = {"points": tf.convert_to_tensor(target["points"],dtype=tf.float32),"labels": tf.convert_to_tensor(target["labels"],dtype=tf.int32),"annotation_ids": tf.convert_to_tensor(target["annotation_ids"],dtype=tf.int32),"image_id": image_id}

    elif dataset.annotation_type == "pointcloud_segmentation":
        target = {"labels": tf.convert_to_tensor(target["labels"],dtype=tf.int32),"instance_ids": tf.convert_to_tensor(target["instance_ids"],dtype=tf.int32),"image_id": image_id}

    elif dataset.annotation_type == "voxel":
        voxel_labels = []
        for item in target["voxel_labels"]:
            voxel_labels.append({"voxels": tf.convert_to_tensor(item["voxels"],dtype=tf.int32),

                "label": (None if item["label"] is None else tf.convert_to_tensor(item["label"],dtype=tf.int32)),

                "annotation_id": tf.convert_to_tensor(item["annotation_id"],dtype=tf.int32)})

        target = {"voxel_labels": voxel_labels,"image_id": image_id}

    elif dataset.annotation_type in ["mesh","polygon"]:

        meshes = []
        for mesh in target["meshes"]:
            meshes.append({"vertices": tf.convert_to_tensor(mesh["vertices"],dtype=tf.float32),"faces": tf.convert_to_tensor(mesh["faces"],dtype=tf.int32)})
        target = {"meshes": meshes,"labels": tf.convert_to_tensor(target["labels"],dtype=tf.int32),"annotation_ids": tf.convert_to_tensor(target["annotation_ids"],dtype=tf.int32),"image_id": image_id}

    elif dataset.annotation_type == "camera_pose":
        poses = []
        for pose in target["poses"]:
            poses.append({"matrix": tf.convert_to_tensor(pose["matrix"],dtype=tf.float32),"annotation_id": tf.convert_to_tensor(pose["annotation_id"],dtype=tf.int32)})
        target = {"poses": poses,"image_id": image_id}

    elif dataset.annotation_type in ["polyline","lane"]:

        polylines = [tf.convert_to_tensor(polyline,dtype=tf.float32) for polyline in target["polylines"]]

        target = {"polylines": polylines,"labels": tf.convert_to_tensor(target["labels"],dtype=tf.int32),"annotation_ids": tf.convert_to_tensor(target["annotation_ids"],dtype=tf.int32),"image_id": image_id}
    else:

        raise ValueError(
            "annotation_type must be one of "
            "'3d_bbox', '3d_cuboid', '3d_point', "
            "'keypoint', 'pointcloud_segmentation', "
            "'voxel', 'mesh', 'polygon', "
            "'camera_pose', 'polyline', or 'lane'"
        )

    return pointcloud, target

