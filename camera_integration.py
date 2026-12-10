import cv2
import numpy as np
import tensorflow as tf
import json
import time
from datetime import datetime

from pathlib import Path
from data_pipeline import IMAGE_SIZE

HERE = Path(__file__).resolve().parent

TRAINING_ROOT = HERE / "results" / "revised" / "training"

MODEL_PATH = TRAINING_ROOT / "fruit_mobilenetv2.keras"
CLASS_NAMES_PATH = TRAINING_ROOT / "class_names.json"
CAMERA_OUTPUT_ROOT = HERE / "results" / "revised" / "camera_testing"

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

def classify_roi(roi, model, class_names):
    """Preprocess and classify the selected region of interest."""

    raw_batch = prepare_camera_frame(roi)

    # Verify the model input.
    tf.debugging.assert_equal(
        tf.shape(raw_batch),
        [1, 224, 224, 3]
    )
    tf.debugging.assert_type(raw_batch, tf.float32)
    tf.debugging.assert_all_finite(
        raw_batch,
        "Invalid pixel values"
    )
    tf.debugging.assert_greater_equal(raw_batch, 0.0)
    tf.debugging.assert_less_equal(raw_batch, 255.0)

    # Perform model inference and measure latency.
    start_time = time.perf_counter()

    predictions = model.predict(raw_batch, verbose=0)

    end_time = time.perf_counter()

    inference_time = (end_time - start_time) * 1000

    # Extract the predicted class and confidence.
    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[0][predicted_index])

    return predicted_class, confidence, inference_time

def draw_prediction(frame, predicted_class, confidence, inference_time):
    """Create an information panel for the latest prediction."""

    # Create a dark result panel.
    panel = np.full(
        (480, 320, 3),
        30,
        dtype=np.uint8
    )

    # Display the panel heading.
    cv2.putText(
        panel,
        "Latest Classification",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # Display a placeholder before the first classification.
    if frame is None:
        cv2.putText(
            panel,
            "No prediction yet",
            (15, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (180, 180, 180),
            1,
            cv2.LINE_AA
        )

        return panel

    # Resize the classified ROI for display.
    preview = cv2.resize(frame, (224, 224))

    # Place the classified image inside the panel.
    panel[50:274, 48:272] = preview

    # Separate fruit type and freshness condition.
    if predicted_class.startswith("Fresh"):
        condition = "Fresh"
        fruit = predicted_class[len("Fresh"):]
        colour = (0, 255, 0)

    else:
        condition = "Rotten"
        fruit = predicted_class[len("Rotten"):]
        colour = (0, 0, 255)

    lines = [
        (f"Fruit: {fruit}", (255, 255, 255)),
        (f"Condition: {condition}", colour),
        (f"Confidence: {confidence * 100:.2f}%", (255, 255, 255)),
        (f"Inference: {inference_time:.2f} ms", (255, 255, 255))
    ]

    for index, (label, text_colour) in enumerate(lines):
        cv2.putText(
            panel,
            label,
            (15, 310 + index * 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            text_colour,
            2,
            cv2.LINE_AA
        )

    return panel

def save_prediction(roi, predicted_class, confidence, inference_time):
    """Save the classified ROI and its prediction evidence."""

    # Create the output directory if it does not exist.
    CAMERA_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Generate a unique filename using the current timestamp.
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"{timestamp}_{predicted_class}"

    roi_path = CAMERA_OUTPUT_ROOT / f"{filename}_roi.jpg"
    result_path = CAMERA_OUTPUT_ROOT / f"{filename}_result.jpg"

    # Generate the prediction panel.
    result_frame = draw_prediction(
        roi,
        predicted_class,
        confidence,
        inference_time
    )

    # Save both images.
    roi_saved = cv2.imwrite(str(roi_path), roi)
    result_saved = cv2.imwrite(str(result_path), result_frame)

    if roi_saved and result_saved:
        print("\nClassification results saved successfully.")
        print("Captured ROI:", roi_path)
        print("Prediction result:", result_path)
    else:
        print("Failed to save one or more images.")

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

    # Real-time classification settings.
    realtime_mode = False
    classification_interval = 0.5
    last_classification_time = 0.0

    # Store the latest classification result.
    latest_roi = None
    latest_class = None
    latest_confidence = None
    latest_inference_time = None

    try:
        if not camera.isOpened():
            raise RuntimeError(
                "Cannot open camera. Check camera permissions."
            )

        print("Camera opened.")
        print("Click the camera window.")
        print("Press C to capture and classify.")
        print("Press R to toggle real-time classification.")
        print("Press S to save the latest classification result.")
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

            # Display the current operating mode.
            mode_label = "Mode: Real-time" if realtime_mode else "Mode: Manual"

            cv2.putText(
                display_frame,
                mode_label,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            # Resize the live preview while preserving its aspect ratio.
            height, width = display_frame.shape[:2]

            preview_height = 480
            preview_width = int(width * preview_height / height)

            live_preview = cv2.resize(
                display_frame,
                (preview_width, preview_height)
            )

            # Create the latest prediction panel.
            prediction_panel = draw_prediction(
                latest_roi,
                latest_class,
                latest_confidence,
                latest_inference_time
            )

            # Combine the live preview and prediction panel.
            combined_frame = np.hstack(
                (live_preview, prediction_panel)
            )

            # Display the combined interface.
            cv2.imshow(
                "Fruit Freshness Classification - C: Capture | R: Toggle | S: Save | Q: Quit",
                combined_frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("s"):
                if latest_roi is None:
                    print("No classification result to save yet.")
                else:
                    save_prediction(
                        latest_roi,
                        latest_class,
                        latest_confidence,
                        latest_inference_time
                    )

            if key == ord("r"):
                realtime_mode = not realtime_mode
                last_classification_time = 0.0

                print(
                    "Real-time classification:",
                    "ON" if realtime_mode else "OFF"
                )

            current_time = time.perf_counter()

            manual_capture = key == ord("c")

            automatic_capture = (
                realtime_mode
                and current_time - last_classification_time
                >= classification_interval
            )

            if manual_capture or automatic_capture:
                last_classification_time = current_time
                # Extract the region of interest.
                roi = frame[y1:y2, x1:x2]

                # Classify the selected region.
                predicted_class, confidence, inference_time = classify_roi(
                    roi,
                    model,
                    class_names
                )
                if manual_capture:
                    print("\nCamera frame classified successfully.")
                    print("Predicted class:", predicted_class)
                    print(f"Confidence: {confidence * 100:.2f}%")
                    print(f"Inference time: {inference_time:.2f} ms")

                # Store the classified image and its corresponding results.
                latest_roi = roi.copy()
                latest_class = predicted_class
                latest_confidence = confidence
                latest_inference_time = inference_time           

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()