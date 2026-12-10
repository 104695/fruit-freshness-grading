import json, numpy as np, keras
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

class_names = json.load(open("class_names.json"))
test_ds = keras.utils.image_dataset_from_directory(
    "data/test", labels="inferred", label_mode="int", class_names=class_names,
    color_mode="rgb", image_size=(224, 224), batch_size=32, shuffle=False,
    interpolation="bilinear")
paths = test_ds.file_paths
model = keras.models.load_model("fruit_mobilenetv2.keras")
print("Test images:", len(paths))

y_true, y_pred, conf = [], [], []
for x, y in test_ds:
    p = model.predict(x, verbose=0)
    y_true.append(y.numpy().astype(int)); y_pred.append(p.argmax(1)); conf.append(p.max(1))
y_true, y_pred, conf = map(np.concatenate, (y_true, y_pred, conf))

acc = float(np.mean(y_true == y_pred))
report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
print(f"\nTest accuracy (16 classes): {acc:.4f}  ({int((y_true==y_pred).sum())}/{len(y_true)})\n"); print(report)

is_rot = np.array([n.startswith("Rotten") for n in class_names])
t, p = is_rot[y_true], is_rot[y_pred]
fr_acc = float(np.mean(t == p)); rot_rec = float((t & p).sum() / t.sum())
rot_prec = float((t & p).sum() / max(p.sum(), 1))
fresh_rec = float((~t & ~p).sum() / (~t).sum())
print(f"Fresh vs Rotten accuracy: {fr_acc:.4f}\nRotten recall: {rot_rec:.4f}\nRotten precision: {rot_prec:.4f}\nFresh recall: {fresh_rec:.4f}")
fr_cm = confusion_matrix(t, p)
print("Fresh/Rotten matrix [[FF, FR],[RF, RR]]:", fr_cm.tolist())

cm = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(16)); ax.set_yticks(range(16))
ax.set_xticklabels(class_names, rotation=90); ax.set_yticklabels(class_names)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("Confusion matrix (test set, 480 images)")
for i in range(16):
    for j in range(16):
        if cm[i, j]: ax.text(j, i, cm[i, j], ha="center", va="center",
                             color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=8)
fig.colorbar(im); plt.tight_layout(); plt.savefig("confusion_matrix_test.png", dpi=200)

print("\nMisclassified images:")
rows = []
for i in np.where(y_true != y_pred)[0]:
    rows.append(f"{paths[i].split('/')[-1]} | actual {class_names[y_true[i]]} -> predicted {class_names[y_pred[i]]} ({conf[i]*100:.1f}%)")
print("\n".join(rows) or "none")

mist = sorted(((cm[i,j], class_names[i], class_names[j]) for i in range(16) for j in range(16) if i!=j and cm[i,j]), reverse=True)
print("\nMost common confusions:"); [print(f"  {a} -> {b}: {n}") for n,a,b in mist[:10]]

json.dump({"test_images": len(y_true), "test_accuracy_16class": acc,
           "fresh_vs_rotten_accuracy": fr_acc, "rotten_recall": rot_rec,
           "rotten_precision": rot_prec, "fresh_recall": fresh_rec,
           "fresh_rotten_confusion": fr_cm.tolist(),
           "misclassified": rows}, open("test_results.json", "w"), indent=2)
open("classification_report_test.txt", "w").write(report)
