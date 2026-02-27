import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from PIL import Image, ImageDraw, ImageFont

# ==============================
# 1. CUSTOM ATTENTION LAYER
# ==============================
@tf.keras.utils.register_keras_serializable()
class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        # input_shape: (batch, timesteps, features)
        self.W = self.add_weight(
            name="attention_weight",
            shape=(input_shape[-1], 1),
            initializer="glorot_uniform",
            trainable=True,
        )
        self.b = self.add_weight(
            name="attention_bias",
            shape=(input_shape[1], 1),
            initializer="zeros",
            trainable=True,
        )
        super(Attention, self).build(input_shape)

    def call(self, x):
        # x: (batch, timesteps, features)
        e = tf.tanh(tf.matmul(x, self.W) + self.b)  # (batch, timesteps, 1)
        a = tf.nn.softmax(e, axis=1)                # (batch, timesteps, 1)
        output = x * a                              # (batch, timesteps, features)
        return tf.reduce_sum(output, axis=1)       # (batch, features)

# ==============================
# 2. LABELS (GUJARATI)
# ==============================
actions = np.array([
    'કોઈ સંકેત નથી', 'હા', 'ના', 'તમે', 'હું', 'હફ્તો', 'કાર', 'આભાર', 'બહેરાપણું', 'સારું',
    'ખરાબ', 'ખુશ', 'ઉદાસ', 'ગુસ્સા', 'ભાઈ', 'બહેન', 'પરિવાર', 'બાળક', 'છોકરો', 'છોકરી',
    'પસંદ', 'ના પસંદ', 'પ્રેમ', 'ઘણું નફોકો', 'સાચું', 'ખોટું', 'મદદ', 'ઘર', 'કામ', 'શાળા',
    'શીખો', 'લાલ', 'વાદળી', 'લીલો', 'સફેદ', 'કાળો', 'દિવસ', 'રાત', 'સાંજ', 'સવાર', 'હવે',
    'કાલે', 'ગઈકા', 'સાઈકલ', 'ટ્રેન', 'પગપાળા', 'દુકાન', 'સસ્તું', 'મહંગું', 'ચા', 'પાણી',
    'કોણ', 'કયો', 'ક્યારે', 'ક્યાં', 'કેમ', 'સરળ', 'મુશ્કેલ', 'સમજાયું'
])

# ==============================
# 3. LOAD MODEL
# ==============================
MODEL_PATH = "final_model.keras"

print(f"[INFO] Loading model from: {MODEL_PATH}")
try:
    model = load_model(MODEL_PATH, custom_objects={"Attention": Attention})
    print("[INFO] Model loaded successfully.")
except Exception as e:
    print("[ERROR] Could not load model:")
    print(e)
    raise SystemExit

# ==============================
# 4. MEDIAPIPE SETUP
# ==============================
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# ==============================
# 5. KEYPOINT EXTRACTION
# ==============================
def extract_keypoints(results):
    # Face: 468 * 3
    if results.face_landmarks:
        face = np.array([[lm.x, lm.y, lm.z] for lm in results.face_landmarks.landmark]).flatten()
    else:
        face = np.zeros(468 * 3, dtype=np.float32)

    # Pose: 33 * 4
    if results.pose_landmarks:
        pose = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]).flatten()
    else:
        pose = np.zeros(33 * 4, dtype=np.float32)

    # Left hand: 21 * 3
    if results.left_hand_landmarks:
        lh = np.array([[lm.x, lm.y, lm.z] for lm in results.left_hand_landmarks.landmark]).flatten()
    else:
        lh = np.zeros(21 * 3, dtype=np.float32)

    # Right hand: 21 * 3
    if results.right_hand_landmarks:
        rh = np.array([[lm.x, lm.y, lm.z] for lm in results.right_hand_landmarks.landmark]).flatten()
    else:
        rh = np.zeros(21 * 3, dtype=np.float32)

    return np.concatenate([pose, face, lh, rh]).astype(np.float32)

# ==============================
# 6. GUJARATI TEXT DRAWING
# ==============================
def draw_gujarati_text(image, text, position=(10, 10), font_size=36):
    """
    Draw Gujarati text using PIL; fallback to default font if .ttf not found.
    """
    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    try:
        font = ImageFont.truetype("NotoSansGujarati-Regular.ttf", font_size)
    except IOError:
        # If font not found, fallback – might not render Gujarati perfectly, but won't crash
        print("[WARN] Gujarati TTF font not found. Using default font.")
        font = ImageFont.load_default()

    draw.text(position, text, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# ==============================
# 7. RUNTIME PIPELINE SETTINGS
# ==============================
sequence = []                 # last 30 frames
sentence = []                 # last accepted sign (we keep size 1)
threshold = 0.80              # min confidence to accept prediction

PREDICTION_WINDOW = 15        # number of recent predictions to smooth
prediction_buffer = []        # class indices
confidence_buffer = []        # confidences

SMOOTHING_ALPHA = 0.6         # for exponential smoothing of landmarks
prev_keypoints = None         # previous frame's keypoints

# ==============================
# 8. MAIN LOOP
# ==============================
def main():
    global prev_keypoints

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    with mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read from webcam.")
                break

            # Convert BGR → RGB for Mediapipe
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_rgb.flags.writeable = False
            results = holistic.process(img_rgb)
            img_rgb.flags.writeable = True
            image = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

            # Draw landmarks (optional – comment out if slow)
            mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION)
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
            mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)

            # --- Extract keypoints ---
            raw_kp = extract_keypoints(results)

            # --- Exponential smoothing of landmarks ---
            if prev_keypoints is None:
                smoothed_kp = raw_kp
            else:
                smoothed_kp = SMOOTHING_ALPHA * raw_kp + (1 - SMOOTHING_ALPHA) * prev_keypoints

            prev_keypoints = smoothed_kp

            # --- Build temporal sequence (30 frames) ---
            sequence.append(smoothed_kp)
            sequence[:] = sequence[-30:]   # keep last 30

            # =========================
            #      MODEL PREDICTION
            # =========================
            if len(sequence) == 30:
                seq = np.expand_dims(np.array(sequence, dtype=np.float32), axis=0)

                try:
                    probs = model.predict(seq, verbose=0)[0]  # shape: (num_classes,)
                except Exception as e:
                    print("[ERROR] During model.predict:")
                    print(e)
                    break

                pred_class = int(np.argmax(probs))
                pred_conf = float(probs[pred_class])

                # store into buffers
                prediction_buffer.append(pred_class)
                confidence_buffer.append(pred_conf)

                if len(prediction_buffer) > PREDICTION_WINDOW:
                    prediction_buffer[:] = prediction_buffer[-PREDICTION_WINDOW:]
                    confidence_buffer[:] = confidence_buffer[-PREDICTION_WINDOW:]

                if len(prediction_buffer) == PREDICTION_WINDOW:
                    # majority class
                    most_common_pred = max(set(prediction_buffer), key=prediction_buffer.count)
                    avg_conf = float(np.mean(confidence_buffer))

                    # accept only if above threshold
                    if avg_conf > threshold:
                        current_sign = actions[most_common_pred]
                        sentence[:] = [current_sign]  # keep latest only

            # =========================
            #    DISPLAY RESULT BAR
            # =========================
            cv2.rectangle(image, (0, 0), (1000, 60), (245, 117, 16), -1)
            display_text = sentence[0] if sentence else "..."
            image = draw_gujarati_text(image, display_text, position=(10, 10), font_size=36)

            cv2.imshow("GSL Detection (Gujarati - Stable)", image)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
