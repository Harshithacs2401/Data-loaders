import os
import json
import numpy as np


class COCO3DPointCloudParser:

    def __init__(self,dataset_dir,annotation_file="_annotations.3d.json",split="train",annotation_type="3d_bbox",transforms=None):

        self.dataset_dir = dataset_dir
        self.split = split
        self.annotation_type = annotation_type
        self.transforms = transforms

        supported_types = ["3d_bbox","3d_cuboid","3d_point","keypoint","pointcloud_segmentation","voxel","mesh","polygon","camera_pose","polyline","lane"]

        if annotation_type not in supported_types:
            raise ValueError(f"annotation_type must be one of {supported_types}")

        self.split_dir = os.path.join(dataset_dir, split)
        annotation_file_path = os.path.join(self.split_dir,annotation_file)

        if not os.path.exists(annotation_file_path):
            raise FileNotFoundError(f"Annotation file not found: "f"{annotation_file_path}")

        with open(annotation_file_path, "r") as f:
            self.data = json.load(f)

        self.images = self.data.get("images", [])
        self.annotations = self.data.get("annotations", [])
        self.categories = self.data.get("categories", [])
        self.image_ids = [image["id"] for image in self.images]
        cat_ids = sorted(cat["id"] for cat in self.categories)
        self.num_classes = len(cat_ids)
        self.cat_id_to_label = {cat_id: i + 1 for i, cat_id in enumerate(cat_ids)}
        self.label_to_cat_id = {label: cat_id for cat_id, label in self.cat_id_to_label.items()}
        self.cat_id_to_name = {cat["id"]: cat["name"] for cat in self.categories}
        self.image_to_annotations = {}

        for ann in self.annotations:
            image_id = ann.get("image_id")
            if image_id is None:
                continue
            self.image_to_annotations.setdefault(image_id,[]).append(ann)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self._get_image_info(image_id)
        pointcloud = self._load_pointcloud(image_info)
        annotations = self.image_to_annotations.get(image_id,[])

        if self.annotation_type == "3d_bbox":
            target = self._parse_3d_bboxes(annotations,image_id)

        elif self.annotation_type == "3d_cuboid":
            target = self._parse_3d_cuboids(annotations,image_id)

        elif self.annotation_type in ["3d_point","keypoint",]:
            target = self._parse_3d_points(annotations,image_id)


        elif self.annotation_type == "pointcloud_segmentation":
            target = self._parse_pointcloud_segmentation(annotations,pointcloud,image_id)

        elif self.annotation_type == "voxel":
            target = self._parse_voxel_labels(annotations,image_id)

        elif self.annotation_type in ["mesh","polygon",]:
            target = self._parse_mesh_polygon(annotations,image_id)

        elif self.annotation_type == "camera_pose":
            target = self._parse_camera_pose(annotations,image_id)

        elif self.annotation_type in ["polyline","lane",]:
            target = self._parse_polylines(annotations,image_id)

        else:
            raise ValueError(f"Unsupported annotation type: " f"{self.annotation_type}")


        if self.transforms is not None:
            pointcloud, target = self.transforms(pointcloud,target)

        return image_id, pointcloud, target
    

    def _get_image_info(self, image_id):

        for image in self.images:
            if image["id"] == image_id:
                return image

        raise KeyError(f"Image ID not found: {image_id}")

    def _load_pointcloud(self, image_info):

        file_name = image_info.get("file_name")
        if file_name is None:
            raise KeyError("Point-cloud annotation is missing ""'file_name'")

        pointcloud_path = os.path.join(self.split_dir,file_name)

        if not os.path.exists(pointcloud_path):
            raise FileNotFoundError(f"Point cloud not found: "f"{pointcloud_path}")

        extension = os.path.splitext(pointcloud_path)[1].lower()
        if extension == ".npy":
            points = np.load(pointcloud_path)

        elif extension == ".npz":
            data = np.load(pointcloud_path)

            if "points" in data:
                points = data["points"]

            else:
                points = data[data.files[0]]

        elif extension == ".bin":
            points = np.fromfile(pointcloud_path,dtype=np.float32)
            num_features = image_info.get("point_features",4)
            if len(points) % num_features != 0:

                raise ValueError(f"Point cloud size is not divisible "f"by {num_features}: "f"{pointcloud_path}")

            points = points.reshape(-1,num_features)

        elif extension in [".txt",".xyz",]:
            points = np.loadtxt(pointcloud_path)

        elif extension == ".ply":
            points = self._load_ply(pointcloud_path)

        else:
            raise ValueError(f"Unsupported point-cloud format: "f"{extension}")

        if points.ndim != 2:
            raise ValueError(f"Point cloud must have shape "f"(N, C), got {points.shape}")

        return points.astype(np.float32)

    def _load_ply(self, path):

        try:
            from plyfile import PlyData
        except ImportError:
            raise ImportError("PLY files require the 'plyfile' package.")

        ply = PlyData.read(path)
        vertex = ply["vertex"]
        points = np.stack([vertex["x"],vertex["y"],vertex["z"],],axis=1)

        return points

    def _parse_3d_bboxes(self,annotations,image_id,):

        boxes = []
        labels = []
        annotation_ids = []

        for ann in annotations:

            if not self._is_annotation_type(ann,["3d_bbox","bbox3d","cuboid",],):
                continue

            box = self._extract_bbox(ann)
            if box is None:
                continue

            label = self._get_label(ann)
            if label is None:
                continue

            boxes.append(box)
            labels.append(label)
            annotation_ids.append(ann["id"])

        if boxes:
            boxes = np.asarray(boxes,dtype=np.float32)

        else:
            boxes = np.empty((0, 7),dtype=np.float32)

        return {"boxes": boxes,"labels": np.asarray(labels,dtype=np.int64),"annotation_ids": np.asarray(annotation_ids,dtype=np.int64),"image_id": image_id,}

    def _parse_3d_cuboids(self,annotations,image_id,):

        cuboids = []
        labels = []
        annotation_ids = []

        for ann in annotations:

            if not self._is_annotation_type(ann,["3d_cuboid","cuboid",],):
                continue

            corners = self._extract_cuboid_corners(ann)
            if corners is None:
                continue

            label = self._get_label(ann)
            if label is None:
                continue

            cuboids.append(corners)
            labels.append(label)
            annotation_ids.append(ann["id"])

        if cuboids:
            cuboids = np.asarray(cuboids,dtype=np.float32)

        else:
            cuboids = np.empty((0, 8, 3),dtype=np.float32)

        return {
            "cuboids": cuboids,
            "labels": np.asarray(
                labels,
                dtype=np.int64
            ),
            "annotation_ids": np.asarray(
                annotation_ids,
                dtype=np.int64
            ),
            "image_id": image_id,
        }

    def _parse_3d_points(self,annotations,image_id,):

        points = []
        labels = []
        annotation_ids = []

        for ann in annotations:
            if not self._is_annotation_type(ann,["3d_point","point","keypoint"],):
                continue

            point = self._extract_point(ann)
            if point is None:
                continue

            label = self._get_label(ann)
            points.append(point)
            labels.append(0 if label is None else label)
            annotation_ids.append(ann["id"])

        if points:
            points = np.asarray(points,dtype=np.float32)
            
        else:
            points = np.empty((0, 3),dtype=np.float32)

        return {"points": points,"labels": np.asarray(labels,dtype=np.int64),"annotation_ids": np.asarray(annotation_ids,dtype=np.int64),"image_id": image_id,}

    def _parse_pointcloud_segmentation(self,annotations,pointcloud,image_id):

        num_points = len(pointcloud)
        labels = np.zeros(num_points,dtype=np.int64)
        instance_ids = np.zeros(num_points,dtype=np.int64)

        for ann in annotations:

            if not self._is_annotation_type(ann,["pointcloud_segmentation","segmentation","point_segmentation",],):
                continue

            label = self._get_label(ann)
            if label is None:
                continue

            point_indices = ann.get("point_indices",ann.get("indices"))

            if point_indices is None:
                continue

            point_indices = np.asarray(point_indices,dtype=np.int64)
            valid = ((point_indices >= 0) & (point_indices < num_points))
            point_indices = point_indices[valid]
            labels[point_indices] = label
            instance_ids[point_indices] = ann["id"]

        return {"labels": labels,"instance_ids": instance_ids,"image_id": image_id,}

    def _parse_voxel_labels(self,annotations,image_id,):

        voxel_labels = []
        for ann in annotations:

            if not self._is_annotation_type(ann,["voxel","voxel_label",]):
                continue

            label = self._get_label(ann)
            voxel_indices = ann.get("voxel_indices",ann.get("voxels"))

            if voxel_indices is None:
                continue

            voxel_indices = np.asarray(voxel_indices,dtype=np.int64)
            voxel_labels.append({"voxels": voxel_indices,"label": label,"annotation_id": ann["id"],})

        return {"voxel_labels": voxel_labels,"image_id": image_id}

    def _parse_mesh_polygon(self,annotations,image_id):

        meshes = []
        labels = []
        annotation_ids = []

        for ann in annotations:
            if not self._is_annotation_type(ann,["mesh","polygon","3d_polygon",],):
                continue

            vertices = ann.get("vertices",ann.get("points"))
            if vertices is None:
                continue

            vertices = np.asarray(vertices,dtype=np.float32)
            faces = ann.get("faces",[])
            faces = np.asarray(faces,dtype=np.int64)
            meshes.append({"vertices": vertices,"faces": faces,})
            label = self._get_label(ann)
            labels.append(0 if label is None else label)
            annotation_ids.append(ann["id"])

        return {"meshes": meshes,"labels": np.asarray(labels,dtype=np.int64),"annotation_ids": np.asarray(annotation_ids,dtype=np.int64),"image_id": image_id}

    def _parse_camera_pose(self,annotations,image_id,):

        poses = []
        for ann in annotations:
            if not self._is_annotation_type(ann,["camera_pose","pose",]):
                continue

            rotation = ann.get("rotation")
            translation = ann.get("translation")
            matrix = ann.get("matrix",ann.get("transform"))

            if matrix is not None:
                matrix = np.asarray(matrix,dtype=np.float32).reshape(4, 4)
            else:
                if (rotation is None or translation is None):
                    continue

                rotation = np.asarray(rotation,dtype=np.float32).reshape(3, 3)
                translation = np.asarray(translation,dtype=np.float32).reshape(3)
                matrix = np.eye(4,dtype=np.float32)
                matrix[:3, :3] = rotation
                matrix[:3, 3] = translation

            poses.append({"matrix": matrix,"annotation_id": ann["id"],})

        return {"poses": poses,"image_id": image_id,}

    def _parse_polylines(self,annotations,image_id,):

        polylines = []
        labels = []
        annotation_ids = []

        for ann in annotations:

            if not self._is_annotation_type(ann,["polyline","lane","3d_polyline",],):
                continue

            points = ann.get("points",ann.get("polyline"))

            if points is None:
                continue

            points = np.asarray(points,dtype=np.float32)
            polylines.append(points)
            label = self._get_label(ann)
            labels.append(0 if label is None else label)
            annotation_ids.append(ann["id"])

        return {"polylines": polylines,"labels": np.asarray(labels,dtype=np.int64),"annotation_ids": np.asarray(annotation_ids,dtype=np.int64),"image_id": image_id}

    def _is_annotation_type(self,ann,accepted_types):

        annotation_type = ann.get("type",ann.get("annotation_type"))
        if annotation_type is None:
            return True

        return annotation_type in accepted_types

    def _get_label(self, ann):

        category_id = ann.get("category_id")
        if category_id is None:
            return None

        return self.cat_id_to_label.get(category_id)

    def _extract_point(self, ann):

        point = ann.get("point",ann.get("xyz"))
        if point is None:
            return None

        point = np.asarray(point,dtype=np.float32)
        if point.size != 3:

            raise ValueError(f"3D point must contain 3 values, "f"got {point}")

        return point.reshape(3)

    def _extract_bbox(self, ann):

        bbox = ann.get("bbox_3d",ann.get("box3d"))
        if bbox is not None:
            bbox = np.asarray(bbox,dtype=np.float32)

            if bbox.size == 7:
                return bbox.reshape(7)

        center = ann.get("center")
        dimensions = ann.get("dimensions",ann.get("size"))
        rotation = ann.get("rotation",ann.get("yaw", 0.0))

        if (center is None or dimensions is None):
            return None

        center = np.asarray(center,dtype=np.float32).reshape(3)
        dimensions = np.asarray(dimensions,dtype=np.float32).reshape(3)

        if np.isscalar(rotation):
            yaw = float(rotation)

        else:
            rotation = np.asarray(rotation,dtype=np.float32)
            yaw = np.arctan2(rotation[1, 0],rotation[0, 0])

        return np.concatenate([center,dimensions,[yaw],]).astype(np.float32)

    def _extract_cuboid_corners(self,ann):

        corners = ann.get("corners",ann.get("vertices"))
        if corners is not None:
            corners = np.asarray(corners,dtype=np.float32)
            if corners.shape == (8, 3):
                return corners

        center = ann.get("center")
        dimensions = ann.get("dimensions",ann.get("size"))

        if (center is None or dimensions is None):
            return None

        center = np.asarray(center,dtype=np.float32).reshape(3)
        dimensions = np.asarray(dimensions,dtype=np.float32).reshape(3)
        yaw = float(ann.get("yaw",0.0))
        dx, dy, dz = dimensions / 2.0
        local_corners = np.array([[-dx, -dy, -dz],[ dx, -dy, -dz],[ dx,  dy, -dz],[-dx,  dy, -dz],[-dx, -dy,  dz],[ dx, -dy,  dz],[ dx,  dy,  dz],[-dx,  dy,  dz],],dtype=np.float32)
        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        rotation = np.array([[cos_yaw, -sin_yaw, 0],[sin_yaw,  cos_yaw, 0],[0,        0,       1],],dtype=np.float32)
        corners = (local_corners @ rotation.T) + center

        return corners.astype(np.float32)
