import os 
from dependency import load_yaml
from torchvision import transforms
import tensorflow as tf
import torch
import numpy as np
 
data = load_yaml(r"C:\Users\TITAN\Desktop\Data-loaders_desktop\config.yaml")
print(data)

from pathlib import Path

from formates.pixel_level.parser_PixL import COCOPixelLevelParser
from formates.pixel_level.tensor_conversion_PixL import tf_tensor_conversion,torch_tensor_conversion
from torchvision import transforms

image_transforms = transforms.Compose([transforms.ToTensor()])

def process_split(DATASET_ROOT,split_name,save_type = "tensor"):

    dataset  = COCOPixelLevelParser(dataset_dir = DATASET_ROOT, 
                                    split=split_name,
                                    transforms = image_transforms)
   

    if save_type == "tensor":
        processed_data = []
        for idx in range(len(dataset)):
            image, target = torch_tensor_conversion(dataset, idx)
            processed_data.append({"image": image,"target": target})
        save_dir = os.path.join(DATASET_ROOT, f"{save_type}_loader") 
        os.makedirs(save_dir, exist_ok=True)
        torch.save(processed_data,os.path.join(save_dir, f"{split_name}.pt"))
        return dataset,processed_data
    
    elif save_type == "tensorflow":
        tf_dataset = tf_tensor_conversion(dataset)
        save_dir = os.path.join(DATASET_ROOT, f"{save_type}_loader") 
        os.makedirs(save_dir, exist_ok=True)
        tf.data.Dataset.save(tf_dataset,os.path.join(save_dir, f"{split_name}"))
        return dataset,tf_dataset
    else:
        
        print("not saved")
        return None,None

    


if __name__ == "__main__":

    train_dataset,train_processed_data = process_split(data["full_path"],data["train_folder_name"],save_type =  "tensorflow")
    val_dataset,val_processed_data = process_split(data["full_path"],data["val_folder_name"],save_type =  "tensorflow")
    test_dataset,test_processed_data = process_split(data["full_path"],data["test_folder_name"],save_type =  "tensorflow")
    print("Train: ", len(train_processed_data), "\tDataset length: ", len(train_dataset))
    print("val: ", len(val_processed_data), "\tDataset length: ", len(val_dataset))
    print("test: ", len(test_processed_data), "\tDataset length: ", len(test_dataset))
