import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras
from keras import layers

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    from data_pipeline import (CLASS_NAMES, DEFAULT_SPLIT, IMAGE_SIZE,
                               load_raw_datasets, make_preprocessing)
except ImportError as e:
    sys.exit(f"[ERROR] Cannot import data_pipeline.py ({e}). "
             "Put train_model.py in the same folder as data_pipeline.py.")

IMG_SIZE = tuple(IMAGE_SIZE)
SEED = 42

def parse_args():
    p = argparse.ArgumentParser(description="Train MobileNetV2 fruit freshness classifier")
    p.add_argument("--split-root", type=Path, default=DEFAULT_SPLIT,
                   help="Folder that contains train/ validation/ test/")
    p.add_argument("--out", type=Path, default=None,
                   help="Output folder (default: training_run_<date_time>)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs-head", type=int, default=20, help="Max epochs, stage 1")
    p.add_argument("--epochs-ft", type=int, default=15, help="Max epochs, stage 2")
    p.add_argument("--lr-head", type=float, default=1e-3, help="Learning rate, stage 1")
    p.add_argument("--lr-ft", type=float, default=1e-5, help="Learning rate, stage 2")
    p.add_argument("--unfreeze", type=int, default=30,
                   help="How many of the last backbone layers to unfreeze in stage 2")
    p.add_argument("--patience", type=int, default=4, help="Early-stopping patience")
    p.add_argument("--no-finetune", action="store_true", help="Skip stage 2")
    p.add_argument("--weights", default="imagenet",
                   help="'imagenet' for the real run. 'none' only for a quick code test.")
    return p.parse_args()

def load_data(split_root, batch):
    try:
        datasets, class_names, counts = load_raw_datasets(split_root, batch_size=batch)
    except ValueError as e:
        sys.exit(f"[ERROR] {e}\nCheck that train/ validation/ test/ sit directly inside "
                 f"{Path(split_root).resolve()}")
       
    opts = tf.data.Options()
    opts.threading.private_threadpool_size = 0      # 0 = TensorFlow default
    opts.threading.max_intra_op_parallelism = 0     # 0 = TensorFlow default
    train_ds = datasets["train"].with_options(opts).prefetch(tf.data.AUTOTUNE)
    val_ds = datasets["validation"].with_options(opts).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds, class_names, counts

def build_model(num_classes, weights):
    inputs = keras.Input(shape=IMG_SIZE + (3,), name="image_rgb_0_255")

    x = make_preprocessing()(inputs)

    base = keras.applications.MobileNetV2(
        input_shape=IMG_SIZE + (3,),
        include_top=False,          
        weights=weights,
    )
    base.trainable = False         
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.2, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="softmax_16")(x)

    model = keras.Model(inputs, outputs, name="fruit_freshness_mobilenetv2")
    return model, base


def count_params(model):
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    frozen = int(sum(np.prod(w.shape) for w in model.non_trainable_weights))
    return trainable, frozen


def callbacks(out_dir, stage, patience):
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=2, min_lr=1e-7, verbose=1),
        keras.callbacks.CSVLogger(str(out_dir / f"history_{stage}.csv")),
    ]

def plot_curves(hist, ft_start, out_dir):
    epochs = range(1, len(hist["accuracy"]) + 1)
    for metric, label in [("accuracy", "Accuracy"), ("loss", "Loss")]:
        plt.figure(figsize=(7, 4.5))
        plt.plot(epochs, hist[metric], marker="o", ms=3, label=f"Training {label.lower()}")
        plt.plot(epochs, hist[f"val_{metric}"], marker="o", ms=3, label=f"Validation {label.lower()}")
        if ft_start is not None:
            plt.axvline(ft_start + 0.5, color="grey", ls="--", lw=1)
            plt.text(ft_start + 0.7, 0.5, "fine-tuning starts", color="grey", fontsize=8,
                     transform=plt.gca().get_xaxis_transform())
        plt.gca().xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        plt.xlabel("Epoch")
        plt.ylabel(label)
        plt.title(f"MobileNetV2 training and validation {label.lower()}")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"curve_{metric}.png", dpi=200)
        plt.close()

def main():
    args = parse_args()
    keras.utils.set_random_seed(SEED)
    weights = None if str(args.weights).lower() == "none" else args.weights

    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__}")
    print(f"GPU found: {tf.config.list_physical_devices('GPU') or 'none (CPU training)'}")

    train_ds, val_ds, class_names, counts = load_data(args.split_root, args.batch)
    num_classes = len(class_names)
    print(f"\nImages: {counts}")
    print(f"Classes ({num_classes}): {class_names}")
    out_dir = args.out or HERE / f"training_run_{datetime.now():%Y%m%d_%H%M}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {out_dir.resolve()}\n")

    model, base = build_model(num_classes, weights)
    model.compile(optimizer=keras.optimizers.Adam(args.lr_head),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    tr1, fr1 = count_params(model)
    with open(out_dir / "model_summary.txt", "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda s, **k: f.write(s + "\n"))
        f.write(f"\nStage 1 trainable params: {tr1:,} | frozen: {fr1:,}\n")
    model.summary()

    print("\n=== Stage 1: training the classification head (backbone frozen) ===")
    t0 = time.time()
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head,
                   callbacks=callbacks(out_dir, "stage1", args.patience))
    hist = {k: list(map(float, v)) for k, v in h1.history.items()}
    stage1_epochs = len(hist["loss"])
    stage1_val = model.evaluate(val_ds, verbose=0)

    ft_start, tr2, fr2, stage2_epochs = None, None, None, 0
    if not args.no_finetune and args.epochs_ft > 0:
        print(f"\n=== Stage 2: fine-tuning the last {args.unfreeze} backbone layers ===")
        base.trainable = True
        for layer in base.layers[:-args.unfreeze]:
            layer.trainable = False
        for layer in base.layers:                     
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
        model.compile(optimizer=keras.optimizers.Adam(args.lr_ft),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        tr2, fr2 = count_params(model)
        print(f"Stage 2 trainable params: {tr2:,} | frozen: {fr2:,}")
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_ft,
                       callbacks=callbacks(out_dir, "stage2", args.patience))
        for k in hist:
            hist[k] += list(map(float, h2.history.get(k, [])))
        ft_start = stage1_epochs
        stage2_epochs = len(h2.history["loss"])
    train_minutes = (time.time() - t0) / 60

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    y_true, y_pred = [], []
    for x, y in val_ds:
        y_true.append(y.numpy().astype(int))
        y_pred.append(np.argmax(model.predict(x, verbose=0), 1))
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    is_rotten = np.array([n.lower().startswith("rotten") for n in class_names])
    t_rot, p_rot = is_rotten[y_true], is_rotten[y_pred]
    fr_acc = float(np.mean(t_rot == p_rot))
    rot_recall = float(np.sum(t_rot & p_rot) / max(np.sum(t_rot), 1))

    model_path = out_dir / "fruit_mobilenetv2.keras"
    model.save(model_path)
    with open(out_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    with open(out_dir / "history_full.json", "w", encoding="utf-8") as f:
        json.dump(hist, f, indent=2)
    plot_curves(hist, ft_start, out_dir)

    reloaded = keras.models.load_model(model_path)
    xb, _ = next(iter(val_ds))
    same = bool(np.allclose(model.predict(xb, verbose=0), reloaded.predict(xb, verbose=0), atol=1e-5))

    results = {
        "date": f"{datetime.now():%Y-%m-%d %H:%M}",
        "environment": {"python": platform.python_version(), "tensorflow": tf.__version__,
                        "keras": keras.__version__, "os": platform.platform(),
                        "gpu": [d.name for d in tf.config.list_physical_devices("GPU")] or "none"},
        "data": {"split_root": str(args.split_root), "num_classes": num_classes,
                 "image_size": list(IMG_SIZE), "batch_size": args.batch,
                 "train_images": int(counts["train"]),
                 "validation_images": int(len(y_true)), "test_images_reserved": int(counts["test"]), "test_set_used": False,
                 "loader": "data_pipeline.load_raw_datasets + make_preprocessing"},
        "model": {"backbone": "MobileNetV2", "weights": str(weights),
                  "head": "GlobalAveragePooling2D -> Dropout(0.2) -> Dense(16, softmax)",
                  "input_expected": "RGB, 224x224, values 0-255 (scaling is inside the model)"},
        "stage1": {"optimizer": "Adam", "learning_rate": args.lr_head,
                   "max_epochs": args.epochs_head, "epochs_run": stage1_epochs,
                   "trainable_params": tr1, "frozen_params": fr1,
                   "val_loss": float(stage1_val[0]), "val_accuracy": float(stage1_val[1])},
        "stage2": None if ft_start is None else {
                   "optimizer": "Adam", "learning_rate": args.lr_ft,
                   "unfrozen_backbone_layers": args.unfreeze, "batchnorm": "kept frozen",
                   "max_epochs": args.epochs_ft, "epochs_run": stage2_epochs,
                   "trainable_params": tr2, "frozen_params": fr2},
        "loss": "sparse_categorical_crossentropy (integer labels)",
        "callbacks": f"EarlyStopping(val_loss, patience={args.patience}, restore_best_weights) "
                     "+ ReduceLROnPlateau(val_loss, factor=0.5, patience=2)",
        "final_validation": {"loss": float(val_loss), "accuracy_16class": float(val_acc),
                             "fresh_vs_rotten_accuracy": fr_acc, "rotten_recall": rot_recall},
        "training_time_minutes": round(train_minutes, 1),
        "saved_model_reload_check": "passed" if same else "FAILED",
    }
    with open(out_dir / "training_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n================ SUMMARY ================")
    print(f"Stage 1 epochs: {stage1_epochs} | val acc after stage 1: {stage1_val[1]:.4f}")
    if ft_start is not None:
        print(f"Stage 2 epochs: {stage2_epochs}")
    print(f"Final validation accuracy (16 classes): {val_acc:.4f}")
    print(f"Fresh vs rotten accuracy (validation): {fr_acc:.4f} | rotten recall: {rot_recall:.4f}")
    print(f"Training time: {train_minutes:.1f} min")
    print(f"Reload check: {'passed' if same else 'FAILED'}")
    print(f"All files saved in: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
