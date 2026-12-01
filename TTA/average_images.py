import argparse
import cv2
import numpy as np
import pandas as pd
import shutil
from pathlib import Path

def delete_dir_content(dir:Path):
    for item in dir.iterdir():
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item)
        else:
            item.unlink()


def revert_transform(df_row, mask_dir:Path):
    img_path = mask_dir / (Path(df_row.transformed_path).name)

    forward_transform = np.float32([
        [df_row.A, df_row.B, df_row.C],
        [df_row.D, df_row.E, df_row.F],
        [0, 0, 1],
    ])

    backward_transform = np.linalg.inv(forward_transform)[:2,:]

    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    height, width = img.shape[:2]
    transformed_img = cv2.warpAffine(img, backward_transform, (width, height))
    return transformed_img


def main(args):
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise argparse.ArgumentTypeError(f"Csv file does not exist: '{csv_path}'")

    saliency_path = Path(args.mask_dir)
    if not saliency_path.exists():
        raise argparse.ArgumentTypeError(f"Saliency directory does not exist: '{saliency_path}'")

    output_path = Path(args.output_dir)
    if output_path.exists():
        if args.overwrite:
            delete_dir_content(output_path)
        else:
            raise argparse.ArgumentTypeError(f"Output Path already exists: '{output_path}'. Call the script with --overwrite to overwrite it.")

    output_path.mkdir(parents=True, exist_ok=True, )

    df = pd.read_csv(csv_path)

    unique_files = df['original_path'].unique()

    for f in unique_files:
        augmented_images = df[df['original_path'] == f]

        images_to_average = []

        for row in augmented_images.itertuples(index=False):
            img = revert_transform(row, saliency_path)
            images_to_average.append(img)

        out_img = np.mean(images_to_average, axis=0)

        if args.majority_vote:
            majority_mask = (out_img/255) > 0.5
            out_img = majority_mask.astype(np.uint8) * 255 #convert back into pixels

            # we only want 1 masked object
            n, labels, stats, _ = cv2.connectedComponentsWithStats(out_img, connectivity=8)

            if n == 1: # only background, no overlap in masks
                identity_row = augmented_images[augmented_images['transformed_path'].str.contains('identity', case=False, na=False)].iloc[0]
                out_img = revert_transform(identity_row, saliency_path)
            else:
                largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]) #pick largest mask if there are more than 1 masked object
                out_img = np.where(labels == largest, 255, 0).astype(np.uint8)
        else:
            out_img = out_img.round().astype(np.uint8) #convert back into integer pixels
        out_img_path = output_path / Path(f).name
        cv2.imwrite(out_img_path, out_img)




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="Csv file describing the input images")
    parser.add_argument("mask_dir", help="Directory containing the binary masks")
    parser.add_argument("output_dir", help="Directory where to write the averaged saliency maps")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output dir if it exists.")
    parser.add_argument("--majority_vote", action="store_true", help="Outputs a binary mask using majority vote instead of averging pixels.")

    args = parser.parse_args()

    main(args)