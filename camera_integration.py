import cv2
import numpy as np
import tensorflow as tf
import json
import time

from pathlib import Path
from data_pipeline import IMAGE_SIZE

HERE = Path(__file__).resolve().parent

TRAINING_ROOT = HERE / "results" / "revised" / "training"

MODEL_PATH = TRAINING_ROOT / "fruit_mobilenetv2.keras"
CLASS_NAMES_PATH = TRAINING_ROOT / "class_names.json"

def prepare_camera_frame(frame):
    """Convert an OpenCV frame into a batch of resized RGB images."""

    # 1. Convert OpenCV BGR format to RGB.
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 2. Convert pixel values to float32.
    image = tf.cast(rgb, tf.float32)

    # 3. Resize with the same method used by the dataset loader.
    image = tf.image.resize(
        image,
        IMAGE_SIZE,
        method="bilinear"
    )

    # 4. Add the batch dimension.
    # (224, 224, 3) becomes (1, 224, 224, 3).
    raw_batch = tf.expand_dims(image, axis=0)

    return raw_batch

def get_roi_coordinates(frame):
    """Calculate the coordinates of a centred square ROI."""

    height, width = frame.shape[:2]

    roi_size = int(min(height, width) * 0.8)

    x1 = (width - roi_size) // 2
    y1 = (height - roi_size) // 2

    x2 = x1 + roi_size
    y2 = y1 + roi_size

    return x1, y1, x2, y2

def main():
    #load the revised trained model.
    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        compile=False
    )

    # Load the corresponding class mapping.
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        class_names = json.load(file)

    print("Model loaded successfully.")
    print("Number of classes:", len(class_names))

    # 0 usually selects the default webcam.
    while True:
        try:
            camera_index = int(
                input("Enter camera index (0, 1, 2): ")
            )

            if camera_index >= 0:
                break

            print("Camera index must be non-negative.")

        except ValueError:
            print("Please enter a valid integer.")

    camera = cv2.VideoCapture(camera_index)

    try:
        if not camera.isOpened():
            raise RuntimeError(
                "Cannot open camera. Check camera permissions."
            )

        print("Camera opened.")
        print("Click the camera window.")
        print("Press C to capture and classify.")
        print("Press Q to quit.")

        while True:
            success, frame = camera.read()

            if not success:
                print("Cannot read a camera frame.")
                break

            # Calculate the ROI coordinates.
            x1, y1, x2, y2 = get_roi_coordinates(frame)

            # Create a separate frame for the framing guide.
            display_frame = frame.copy()

            # Draw the ROI boundary.
            cv2.rectangle(
                display_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                display_frame,
                "Position fruit inside the square",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA
            )

            cv2.imshow(
                "Camera - C: classify | Q: quit",
                display_frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("c"):
                # RGB, float32, 224 x 224, range [0, 255].
                # Extract the region of interest.
                roi = frame[y1:y2, x1:x2]

                # Prepare the cropped region for model inference.
                raw_batch = prepare_camera_frame(roi)

                # Verify the model input.
                tf.debugging.assert_equal(
                    tf.shape(raw_batch),
                    [1, 224, 224, 3]
                )
                tf.debugging.assert_type(
                    raw_batch,
                    tf.float32
                )
                tf.debugging.assert_all_finite(
                    raw_batch,
                    "Invalid pixel values"
                )
                tf.debugging.assert_greater_equal(
                    raw_batch,
                    0.0
                )
                tf.debugging.assert_less_equal(
                    raw_batch,
                    255.0
                )

                # Perform model inference.
                start_time = time.perf_counter()

                predictions = model.predict(raw_batch, verbose=0)

                end_time = time.perf_counter()

                inference_time = (end_time - start_time) * 1000

                print(f"Inference time: {inference_time:.2f} ms")

                # Get the predicted class and confidence.
                predicted_index = np.argmax(predictions[0])
                predicted_class = class_names[predicted_index]
                confidence = float(predictions[0][predicted_index])

                print("\nCamera frame classified successfully.")
                print("Shape:", tuple(raw_batch.shape))
                print("Dtype:", raw_batch.dtype.name)
                print(
                    "Pixel range:",
                    f"{tf.reduce_min(raw_batch).numpy():.4f}",
                    "to",
                    f"{tf.reduce_max(raw_batch).numpy():.4f}"
                )
                print("Predicted class:", predicted_class)
                print(f"Confidence: {confidence * 100:.2f}%")

                # Create a copy of the captured frame for display.
                result_frame = roi.copy()

                # Format the prediction label.
                label = f"{predicted_class}: {confidence * 100:.2f}%"

                # Display the prediction on the captured image.
                cv2.putText(
                    result_frame,
                    label,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

                cv2.imshow("Classification Result", result_frame)

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()