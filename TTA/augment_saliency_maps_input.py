import argparse
import cv2
import json
import numpy as np
import shutil
from pathlib import Path

def delete_dir_content(dir:Path):
    for item in dir.iterdir():
        if item.is_dir() and not item.is_symlink():
            shutil.rmtree(item)
        else:
            item.unlink()

def rotate_mat(angle_deg, img_width, img_height):
    return cv2.getRotationMatrix2D(center=(img_width / 2, img_height / 2), angle=angle_deg, scale=1.0)

def scale_mat(scale, img_width, img_height):
    return cv2.getRotationMatrix2D(center=(img_width / 2, img_height / 2), angle=0, scale=scale)

def h_flip_mat(img_width):
    return np.float32([
        [-1, 0, img_width-1],
        [ 0, 1, 0]
    ])

def identity_mat():
    return np.float32([
        [1, 0,  0],
        [0,  1, 0]
    ])


def write_augmentation(img, img_path, transform, new_name, csv):
    height, width = img.shape[:2]

    transformed_img = cv2.warpAffine(img, transform, (width, height))

    cv2.imwrite(new_name, transformed_img)
    csv.write(f"{img_path},{new_name},{','.join(f'{v:.10g}' for v in transform.flatten())}\n")

def parse_transforms(transforms, width, height):
    pairs = []
    for t in transforms:
        if "identity" in t:
            matrix =identity_mat()
        elif "flip_h" in t:
            matrix = h_flip_mat(width)
        elif "rot_" in t:
            rot_angle = float(t.split('_')[1])
            matrix = rotate_mat(rot_angle, width, height)

        elif "scale_" in t:
            scale_factor = float(t.split('_')[1])
            matrix = scale_mat(scale_factor, width, height)
        else:
            raise ValueError(f"Transform '{t}' is not supported")
        pairs.append((matrix, "_"+t))
    return pairs

def main(args):
    input_path = Path(args.input_dir)
    if not input_path.exists():
        raise argparse.ArgumentTypeError(f"Path does not exist: '{input_path}'")

    output_path = Path(args.output_dir)
    if output_path.exists():
        if args.overwrite:
            delete_dir_content(output_path)
        else:
            raise argparse.ArgumentTypeError(f"Output Path already exists: '{output_path}'. Call the script with --overwrite to overwrite it.")

    

    if args.json:
        json_path = Path(args.json)
        if not json_path.exists():
            raise argparse.ArgumentTypeError(f"Json file specified but Path does not exist: '{json_path}'")


        with open(json_path, "r") as file:
            json_data = json.load(file)
    
    output_image_dir = output_path / 'images'
    output_path.mkdir(parents=True, exist_ok=True)
    output_image_dir.mkdir(parents=True, exist_ok=True)

    output_augment_file = output_path / 'transforms.csv'




    with open(output_augment_file, 'w') as csv:
        csv.write("original_path,transformed_path,A,B,C,D,E,F\n")

        for img_path in input_path.glob("*.png"):
            img = cv2.imread(img_path)
            height, width = img.shape[:2]

            # returns (transform matrix, suffix) pairs
            pairs = parse_transforms(args.transforms, width, height)


            for transform, suffix in pairs:
                new_name = (output_image_dir / img_path.name).with_stem(img_path.stem + suffix)
                write_augmentation(img, img_path, transform, new_name, csv)
                if args.json:
                    json_data[new_name.name] = json_data[img_path.name] 

    if args.json:
        with open(output_path / 'prompts.json', 'w') as file:
            json.dump(json_data, file, sort_keys=True, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", help="Directory containing the input images")
    parser.add_argument("output_dir", help="Directory containing the output augmented dataset")
    parser.add_argument('--transforms', nargs='+', help='List of transforms to use. Allowed values are: identity, flip_h, rot_{angle in degree}, scale_{scale value}')
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output dir if it exists.")
    parser.add_argument("--json", help="Optional json file. will duplicate the entrie for the new augmented images")

    args = parser.parse_args()

    main(args)