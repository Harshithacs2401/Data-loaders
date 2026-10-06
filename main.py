import os 
from dependency import load_yaml
from torchvision import transforms
import numpy as np
 
data = load_yaml(r"C:\Users\TITAN\Desktop\Data-loaders_desktop\config.yaml")
print(data)

from pathlib import Path

from formates.pixel_level.parser_PixL import COCOPixelLevelParser
from formates.pixel_level.tensor_conversion_PixL import tf_tensor_conversion
from torchvision import transforms

image_transforms = transforms.Compose([transforms.ToTensor()])

def process_split(DATASET_ROOT,split_name):

    dataset  = COCOPixelLevelParser(dataset_dir = DATASET_ROOT, 
                                    split=split_name,
                                    transforms = image_transforms)
    processed_data = []
    for idx in range(len(dataset)):
        image, target = tf_tensor_conversion(dataset, idx)
        processed_data.append({"image": image,"target": target})

    
    return dataset,processed_data


if __name__ == "__main__":

    train_dataset,train_processed_data = process_split(data["full_path"],data["train_folder_name"])
    val_dataset,val_processed_data = process_split(data["full_path"],data["val_folder_name"])
    test_dataset,test_processed_data = process_split(data["full_path"],data["test_folder_name"])
    print("Train: ", len(train_processed_data), "\tDataset length: ", len(train_dataset))
    print("val: ", len(val_processed_data), "\tDataset length: ", len(val_dataset))
    print("test: ", len(test_processed_data), "\tDataset length: ", len(test_dataset))
