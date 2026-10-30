import cv2
import numpy as np
import tensorflow as tf

from data_pipeline import IMAGE_SIZE, make_preprocessing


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


def main():
    # Reuse the existing preprocessing function.
    preprocessing = make_preprocessing()

    # 0 usually selects the default webcam.
    camera = cv2.VideoCapture(0)

    try:
        if not camera.isOpened():
            raise RuntimeError(
                "Cannot open camera. Check camera permissions."
            )

        print("Camera opened.")
        print("Click the camera window.")
        print("Press C to capture and preprocess.")
        print("Press Q to quit.")

        while True:
            success, frame = camera.read()

            if not success:
                print("Cannot read a camera frame.")
                break

            cv2.imshow("Camera - C: capture | Q: quit", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("c"):
                # RGB, float32, 224 x 224, range [0, 255].
                raw_batch = prepare_camera_frame(frame)

                # Prediction mode:
                # random augmentation OFF, normalisation ON.
                processed_batch = preprocessing(
                    raw_batch,
                    training=False
                )

                # Verify the processed input.
                tf.debugging.assert_equal(
                    tf.shape(processed_batch),
                    [1, 224, 224, 3]
                )
                tf.debugging.assert_type(
                    processed_batch,
                    tf.float32
                )
                tf.debugging.assert_all_finite(
                    processed_batch,
                    "Invalid pixel values"
                )
                tf.debugging.assert_greater_equal(
                    processed_batch,
                    -1.00001
                )
                tf.debugging.assert_less_equal(
                    processed_batch,
                    1.00001
                )

                print("\nCamera frame preprocessed successfully.")
                print("Shape:", tuple(processed_batch.shape))
                print("Dtype:", processed_batch.dtype.name)
                print(
                    "Pixel range:",
                    f"{tf.reduce_min(processed_batch).numpy():.4f}",
                    "to",
                    f"{tf.reduce_max(processed_batch).numpy():.4f}"
                )
                print("Random augmentation: OFF")

                # Restore [0, 255] only for displaying the preview.
                preview_rgb = np.clip(
                    (processed_batch[0].numpy() + 1.0) * 127.5,
                    0,
                    255
                ).astype(np.uint8)

                # OpenCV displays colour images in BGR format.
                preview_bgr = cv2.cvtColor(
                    preview_rgb,
                    cv2.COLOR_RGB2BGR
                )

                cv2.imshow(
                    "Processed preview - 224 x 224",
                    preview_bgr
                )

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()