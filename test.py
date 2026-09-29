
import matplotlib.pyplot as plt
from formates.pixel_level.parser_PixL import COCOPixelLevelParser
from formates.pixel_level.tensor_conversion_PixL import tf_tensor_conversion
import tensorflow as tf
from torchvision import transforms
import random

def test_dataset(Dataset_path:str = None ):
    
    # train_dataset, class_len, total_train_batches = COCOImageLevelParser(DATASET_DIR=Dataset_path, SPLIT="train")
    # val_dataset, _, total_val_batches = COCOImageLevelParser(DATASET_DIR=Dataset_path, SPLIT="valid")

    image_transforms = transforms.Compose([transforms.ToTensor()])

    dataset  = COCOPixelLevelParser(dataset_dir = Dataset_path, split="train",transforms = image_transforms)
    idx = 0

    images, targets = tf_tensor_conversion(dataset, idx)

    if len(images.shape) == 3 and images.shape[0] == 3:
    
        image = tf.transpose(images, [1, 2, 0])

    else:

        image = images

    print("\nImage shape after conversion:", image.shape)

    print("Before conversion:")
    print("Image:", images.shape)
    print("Mask :", targets["masks"].shape)
    print("Label:", targets["labels"].shape)


    # images, targets = next(iter(train_dataset))
    # images, targets = next(iter(tensor_conversion(dataset, idx)))

    print("====================================")
    print("INPUT TO MODEL")
    print("====================================")

    print("\nImages:")
    print("  shape :", images.shape)
    print("  dtype :", images.dtype)
    print("  min   :", tf.reduce_min(images).numpy())
    print("  max   :", tf.reduce_max(images).numpy())

    print("\nTargets:")
    print("  type  :", type(targets))
    print("  keys  :", targets.keys())

    masks = targets["masks"]
    labels = targets["labels"]


    print("\nMask:")
    print("  shape :", masks.shape)
    print("  dtype :", masks.dtype)
    print("  min   :", tf.reduce_min(masks).numpy())
    print("  max   :", tf.reduce_max(masks).numpy())

    print("\nMasks shape:", masks.shape)
    print("Labels shape:", labels.shape)

    # Number of masks
    num_masks = masks.shape[0]

    print("Number of masks:", num_masks)

    for i in range(num_masks):

        print(f"\nMask {i} shape:", masks[i].shape)
        print(f"Mask {i} label:", labels[i].numpy())

    print("\nUnique classes in masks:")

    for i in range(num_masks):

        mask = masks[i]

        # Flatten mask
        mask_flat = tf.reshape(mask, [-1])

        # Get unique values
        unique_classes = tf.unique(mask_flat).y.numpy()

        print(f"Mask {i}:", unique_classes)

    

    random_indices = random.sample(range(len(dataset)), 5)

    fig, axes = plt.subplots(
        5, 2,
        figsize=(10, 25)
)

    random_indices = random.sample(range(len(dataset)), 5)

    fig, axes = plt.subplots(
        5, 2,
        figsize=(10, 25)
    )

    for row, idx in enumerate(random_indices):

        # Get sample
        images, targets = tf_tensor_conversion(dataset, idx)

        masks = targets["masks"]
        labels = targets["labels"]

        # CHW -> HWC
        image = tf.transpose(images, [1, 2, 0])

        # -------------------------
        # Image
        # -------------------------
        axes[row, 0].imshow(image.numpy())
        axes[row, 0].set_title(f"Image {idx}")
        axes[row, 0].axis("off")

        # -------------------------
        # Combine all masks
        # -------------------------
        combined_mask = tf.reduce_max(masks, axis=0)

        axes[row, 1].imshow(
            combined_mask.numpy(),
            cmap="tab10",
            vmin=0,
            vmax=1
        )

        axes[row, 1].set_title(
            f"Mask | Labels: {labels.numpy().tolist()}"
        )

        axes[row, 1].axis("off")

    plt.tight_layout()
    plt.show()

test_dataset(r"C:\Users\TITAN\Desktop\jwellery\dataset\datas")