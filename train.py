import argparse
import os
import shutil
import sys
import yaml
from pathlib import Path
import numpy as np
from datasets import load_dataset
from tqdm import tqdm
from ultralytics import YOLO


def download_and_convert_dataset(output_dir: str = "data"):
    print("Загрузка датасета keremberke/hard-hat-detection...")
    dataset = load_dataset("keremberke/hard-hat-detection", name="full")

    for split in ['train', 'valid', 'test']:
        (Path(output_dir) / 'images' / split).mkdir(parents=True, exist_ok=True)
        (Path(output_dir) / 'labels' / split).mkdir(parents=True, exist_ok=True)

    for split in ['train', 'valid', 'test']:
        print(f"Обработка {split}...")
        split_data = dataset[split]

        for idx, item in enumerate(tqdm(split_data)):
            image = item['image']
            image_path = Path(output_dir) / 'images' / split / f"{idx}.jpg"
            image.save(image_path)

            annotations = item['objects']
            bboxes = annotations['bbox']
            labels = annotations['category']

            yolo_annotations = []
            img_width, img_height = image.size

            for bbox, label in zip(bboxes, labels):
                x, y, w, h = bbox
                center_x = (x + w / 2) / img_width
                center_y = (y + h / 2) / img_height
                width = w / img_width
                height = h / img_height
                class_id = 0 if label == 'hardhat' else 1
                yolo_annotations.append(f"{class_id} {center_x} {center_y} {width} {height}")

            label_path = Path(output_dir) / 'labels' / split / f"{idx}.txt"
            with open(label_path, 'w') as f:
                f.write("\n".join(yolo_annotations))

    print("Конвертация завершена!")


def create_yaml_file(data_dir: str = "data"):
    yaml_content = {
        'path': data_dir,
        'train': 'images/train',
        'val': 'images/valid',
        'nc': 2,
        'names': ['hardhat', 'no-hardhat']
    }

    yaml_path = Path(data_dir) / 'dataset.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f, default_flow_style=False)

    print(f"Файл {yaml_path} создан.")


def main():
    parser = argparse.ArgumentParser(description="Обучение YOLOv8 на датасете hard-hat-detection")
    parser.add_argument("--epochs", type=int, default=50, help="Количество эпох")
    parser.add_argument("--batch", type=int, default=16, help="Размер батча")
    parser.add_argument("--img", type=int, default=640, help="Размер входного изображения")
    parser.add_argument("--model", type=str, default="yolov8s.pt", help="Базовая модель")
    parser.add_argument("--device", type=str, default="auto", help="cpu, cuda или auto")
    parser.add_argument("--project", type=str, default="runs/train", help="Папка для результатов")
    parser.add_argument("--name", type=str, default="exp", help="Имя эксперимента")
    args = parser.parse_args()

    data_dir = "data"
    if not (Path(data_dir) / 'dataset.yaml').exists():
        download_and_convert_dataset(data_dir)
        create_yaml_file(data_dir)
    else:
        print("Датасет уже существует. Пропускаем загрузку и конвертацию.")

    if not (Path(data_dir) / 'images/train').exists():
        print(f"Ошибка: папка {Path(data_dir) / 'images/train'} не найдена.")
        sys.exit(1)
    if not (Path(data_dir) / 'labels/train').exists():
        print(f"Ошибка: папка {Path(data_dir) / 'labels/train'} не найдена.")
        sys.exit(1)

    print("Загрузка предобученной модели...")
    model = YOLO(args.model)

    print("Начало обучения...")
    model.train(
        data=str(Path(data_dir) / 'dataset.yaml'),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.img,
        device=args.device,
        project=args.project,
        name=args.name,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        perspective=0.0,
        shear=0.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
    )

    exp_dir = Path(args.project) / args.name
    best_weights = exp_dir / "weights" / "best.pt"
    if best_weights.exists():
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        dest = models_dir / "best.pt"
        shutil.copy(best_weights, dest)
        print(f"Лучшие веса скопированы в {dest}")
    else:
        print(f"Предупреждение: {best_weights} не найден. Веса не скопированы.")

    print("Обучение завершено!")

if __name__ == "__main__":
    main()