import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("model/sign_model.h5")

classes = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z','del','nothing','space'
]

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    roi = cv2.resize(frame, (64,64))

    roi = roi / 255.0

    roi = np.expand_dims(roi, axis=0)

    prediction = model.predict(roi, verbose=0)

    index = np.argmax(prediction)

    label = classes[index]

    cv2.putText(
        frame,
        f"Sign: {label}",
        (20,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Sign Language Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()