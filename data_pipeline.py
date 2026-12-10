"""Load all 16 fruit classes and check training-only preprocessing.

The datasets contain resized RGB float32 images in [0, 255].
Attach make_preprocessing() ONCE at the start of the model. It applies
augmentation during training and rescales to [-1, 1] in every mode.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime
import argparse
import json
import sys

import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
DEFAULT_SPLIT = HERE / 'data' / 'fruit_split_cleaned'
DEFAULT_ORIGINAL = HERE / 'data' / 'Original Image' / 'Original Image'
FRUITS = ['Apple', 'Banana', 'Grape', 'Guava', 'Jujube', 'Orange', 'Pomegranate', 'Strawberry']
CLASS_NAMES = sorted(condition + fruit for condition in ['Fresh', 'Rotten'] for fruit in FRUITS)
IMAGE_SIZE = (224, 224)
SPLITS = ['train', 'validation', 'test']
SUPPORTED = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
OTHER_IMAGES = {'.tif', '.tiff', '.webp'}


def list_images(folder):
    unsupported = sorted(p for p in folder.rglob('*')
                         if p.is_file() and p.suffix.lower() in OTHER_IMAGES)
    if unsupported:
        raise ValueError(f'Image format needs conversion before Keras loading: {unsupported[0]}')
    return sorted(p for p in folder.rglob('*')
                  if p.is_file() and p.suffix.lower() in SUPPORTED)


def check_layout(split_root, original_root=None):
    split_root = Path(split_root).resolve()
    indexed = {}
    counts = {}
    per_class = {}
    for split in SPLITS:
        folder = split_root / split
        if not folder.is_dir():
            raise ValueError(f'Split folder not found: {folder}')
        found = sorted(p.name for p in folder.iterdir() if p.is_dir())
        if found != CLASS_NAMES:
            raise ValueError(f'{split} class folders differ from the expected 16 classes. Found: {found}')
        per_class[split] = {}
        for class_name in CLASS_NAMES:
            class_root = folder / class_name
            images = list_images(class_root)
            if not images:
                raise ValueError(f'No images in: {class_root}')
            per_class[split][class_name] = len(images)
            for path in images:
                key = (class_name, path.relative_to(class_root).as_posix())
                if key in indexed:
                    raise ValueError(f'The same original filename appears in more than one split: {key}')
                indexed[key] = path
        counts[split] = sum(per_class[split].values())
    if original_root is not None:
        original_root = Path(original_root).resolve()
        originals = {}
        for class_name in CLASS_NAMES:
            folder = original_root / class_name
            if not folder.is_dir():
                raise ValueError(f'Original class folder not found: {folder}')
            for path in list_images(folder):
                originals[(class_name, path.relative_to(folder).as_posix())] = path
        missing = set(originals) - set(indexed)
        extra = set(indexed) - set(originals)

        # Report images excluded during dataset cleaning
        if missing:
            print(f'Original images excluded from splits: {len(missing)}')

        # Reject images that do not exist in the original dataset
        if extra:
            raise ValueError(
                f'Split images not found in original dataset: {len(extra)}'
            )

        # Verify retained images against their original copies
        for key, path in indexed.items():
            original = originals[key]

            if original.stat().st_size != path.stat().st_size:
                raise ValueError(
                    f'An original and its split copy differ in file size: {key}.'
                )
    return counts, per_class


def load_raw_datasets(split_root=DEFAULT_SPLIT, batch_size=16, original_root=None):
    """Return (datasets, class_names, counts). Do NOT scale these datasets separately."""
    if batch_size < 1:
        raise ValueError('Batch size must be positive.')
    counts, _ = check_layout(split_root, original_root)
    datasets = {}
    options = tf.data.Options()
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 1
    for split in SPLITS:
        dataset = tf.keras.utils.image_dataset_from_directory(
            str(Path(split_root) / split), labels='inferred', label_mode='int',
            class_names=CLASS_NAMES, color_mode='rgb', image_size=IMAGE_SIZE,
            batch_size=batch_size, shuffle=(split == 'train'), seed=42,
            interpolation='bilinear')
        if len(dataset.file_paths) != counts[split]:
            raise ValueError(f'Keras did not index every image in {split}.')
        datasets[split] = dataset.with_options(options).prefetch(1)
    return datasets, list(CLASS_NAMES), counts


def make_preprocessing():
    """Saved with the model: augmentation in training; scaling in every mode."""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal', seed=42),
        tf.keras.layers.RandomRotation(
            factor=(-15 / 360, 15 / 360), fill_mode='reflect', seed=43),
        tf.keras.layers.RandomZoom(
            height_factor=(-0.10, 0.0), width_factor=None,
            fill_mode='reflect', seed=44),
        tf.keras.layers.Rescaling(1 / 127.5, offset=-1, dtype='float32')
    ], name='fruit_preprocessing')


def save_preview(images, processed, labels, class_names, destination):
    count = min(4, int(tf.shape(images)[0]))
    canvas = Image.new('RGB', (count * 240, 560), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), 'Resized RGB training images', fill='black')
    draw.text((8, 288), 'Random training augmentation (display values restored)', fill='black')
    for index in range(count):
        before = np.clip(images[index].numpy(), 0, 255).astype('uint8')
        after = np.clip((processed[index].numpy() + 1) * 127.5, 0, 255).astype('uint8')
        x = index * 240 + 8
        label = class_names[int(labels[index].numpy())]
        canvas.paste(Image.fromarray(before), (x, 32))
        canvas.paste(Image.fromarray(after), (x, 312))
        draw.text((x, 262), label, fill='black')
        draw.text((x, 542), label, fill='black')
    canvas.save(destination, quality=95)


def check_all_batches(datasets, class_names, counts, preprocessing, output):
    reports = {}
    preview_saved = False
    for split in SPLITS:
        seen, labels_seen = 0, Counter()
        minimum, maximum = float('inf'), float('-inf')
        print(f'\nChecking {split}: {counts[split]} images', flush=True)
        for batch_index, (images, labels) in enumerate(datasets[split], 1):
            processed = preprocessing(images, training=(split == 'train'))
            tf.debugging.assert_type(processed, tf.float32)
            tf.debugging.assert_equal(tf.shape(processed)[1:], [224, 224, 3])
            tf.debugging.assert_all_finite(processed, 'Non-finite pixel values')
            tf.debugging.assert_greater_equal(processed, -1.00001)
            tf.debugging.assert_less_equal(processed, 1.00001)
            tf.debugging.assert_greater_equal(labels, 0)
            tf.debugging.assert_less(labels, len(class_names))
            if batch_index == 1:
                print('  Batch shape:', tuple(processed.shape), flush=True)
                print('  Dtype:', processed.dtype.name, flush=True)
                if split != 'train':
                    repeated = preprocessing(images, training=False)
                    tf.debugging.assert_near(processed, repeated)
                    tf.debugging.assert_near(processed, images / 127.5 - 1.0)
                elif not preview_saved:
                    save_preview(images, processed, labels, class_names, output / 'training_preprocessing_preview.jpg')
                    preview_saved = True
            seen += int(tf.shape(images)[0])
            labels_seen.update(int(value) for value in labels.numpy())
            minimum = min(minimum, float(tf.reduce_min(processed)))
            maximum = max(maximum, float(tf.reduce_max(processed)))
            if batch_index % 20 == 0:
                print(f'  Processed {seen}/{counts[split]}', flush=True)
        if seen != counts[split]:
            raise ValueError(f'{split} count mismatch: processed {seen}, expected {counts[split]}')
        reports[split] = dict(images=seen, pixel_min=minimum, pixel_max=maximum,
                              dtype='float32', image_shape=[224, 224, 3],
                              random_augmentation=(split == 'train'),
                              per_class={class_names[i]: labels_seen[i] for i in range(len(class_names))})
        print(f'  Complete: {seen} images | range [{minimum:.4f}, {maximum:.4f}]', flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split-root', type=Path, default=DEFAULT_SPLIT)
    parser.add_argument('--original-root', type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    counts, _ = check_layout(args.split_root, args.original_root)
    print('TensorFlow:', tf.__version__, flush=True)
    print('Classes:', len(CLASS_NAMES), flush=True)
    print('Dataset counts:', counts, flush=True)
    datasets, class_names, counts = load_raw_datasets(args.split_root, args.batch_size)
    output = args.output or HERE / ('pipeline_check_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    preprocessing = make_preprocessing()
    reports = check_all_batches(datasets, class_names, counts, preprocessing, output)
    (output / 'class_names.json').write_text(json.dumps(class_names, indent=2), encoding='utf-8')
    report = dict(tensorflow_version=tf.__version__, split_root=str(args.split_root.resolve()),
                  classes=len(class_names), total_images=sum(counts.values()), splits=reports,
                  status='all_batches_preprocessed_successfully',
                  note='Preprocessing check only. No model has been trained; source image files were retained.')
    (output / 'pipeline_report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('\nAll images processed successfully.', flush=True)
    print('Total images:', sum(counts.values()), flush=True)
    print('Results saved to:', output.resolve(), flush=True)
    print('No model training has run. Training will reapply this preprocessing to loaded batches.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
