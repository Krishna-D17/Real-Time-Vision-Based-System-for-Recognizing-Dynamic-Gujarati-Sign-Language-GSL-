# It is best working code.

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer
from PIL import Image, ImageDraw, ImageFont

# 1. DEFINE THE CUSTOM ATTENTION CLASS
@tf.keras.utils.register_keras_serializable()
class Attention(Layer):
    def _init_(self, **kwargs):
        super(Attention, self)._init_(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], 1),
            initializer='normal',
            trainable=True
        )
        self.b = self.add_weight(
            name='attention_bias',
            shape=(input_shape[1], 1),
            initializer='zeros',
            trainable=True
        )
        super(Attention, self).build(input_shape)

    def call(self, x):
        # alignment scores
        e = tf.tanh(tf.matmul(x, self.W) + self.b)
        # weights
        a = tf.nn.softmax(e, axis=1)
        # context vector
        output = x * a
        return tf.reduce_sum(output, axis=1)

# 2. SETUP MEDIAPIPE
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# 3. DEFINE YOUR 59 SIGNS
actions = np.array([
    'કોઈ સંકેત નથી (No signal)', 'હા (Yes)', 'ના (No)', 'તમે (You)', 'હું (I)', 'હફ્તો (Week)', 'કાર (Car)', 'આભાર (Thank you)', 'બહેરાપણું (Deafness)', 'સારું (Good)',
'ખરાબ (Bad)', 'ખુશ (Happy)', 'ઉદાસ (Sad)', 'ગુસ્સા (Angry)', 'ભાઈ (Brother)', 'બહેન (Sister)', 'પરિવાર (Family)', 'બાળક (Child)', 'છોકરો (Boy)', 'છોકરી (Girl)',
'પસંદ (Like)', 'નાપસંદ (Dislike)', 'પ્રેમ (Love)', 'ઘણું નફોકો (Hate a lot)', 'સાચું (True/Right)', 'ખોટું (False/Wrong)', 'મદદ (Help)', 'ઘર (Home)', 'કામ (Work)', 'શાળા (School)',
'શીખો (Learn)', 'લાલ (Red)', 'વાદળી (Blue)', 'લીલો (Green)', 'સફેદ (White)', 'કાળો (Black)', 'દિવસ (Day)', 'રાત (Night)', 'સાંજ (Evening)', 'સવાર (Morning)', 'હવે (Now)',
'કાલે (Tomorrow)', 'ગઈકાલે (Yesterday)', 'સાઈકલ (Bicycle)', 'ટ્રેન (Train)', 'પગપાળા (On foot)', 'દુકાન (Shop)', 'સસ્તું (Cheap)', 'મહંગું (Expensive)', 'ચા (Tea)', 'પાણી (Water)',
'કોણ (Who)', 'કયો (Which)', 'ક્યારે (When)', 'ક્યાં (Where)', 'કેમ (Why)', 'સરળ (Easy)', 'મુશ્કેલ (Difficult)', 'સમજાયું (Understood)'
])

# 4. LOAD TRAINED MODEL WITH CUSTOM OBJECTS
model_path = 'final_model.keras'  # change if needed

print(f"Loading model from {model_path}...")
try:
    model = load_model(model_path, custom_objects={'Attention': Attention})
    print("SUCCESS: Model loaded!")
except Exception as e:
    print("Error loading model:", e)
    exit()

# 5. HELPER FUNCTION: EXTRACT KEYPOINTS
def extract_keypoints(results):
    if results.face_landmarks:
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten()
    else:
        face = np.zeros(468 * 3)

    if results.pose_landmarks:
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten()
    else:
        pose = np.zeros(33 * 4)

    if results.left_hand_landmarks:
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
    else:
        lh = np.zeros(21 * 3)

    if results.right_hand_landmarks:
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
    else:
        rh = np.zeros(21 * 3)

    return np.concatenate([pose, face, lh, rh])

# -----------------------------
# DRAW GUJARATI TEXT USING PIL
# -----------------------------
def draw_gujarati_text(image, text, position=(10, 5), font_size=32):
    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    try:
        font = ImageFont.truetype("NotoSansGujarati-Regular.ttf", font_size)
    except:
        font = ImageFont.load_default()
    
    draw.text(position, text, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

# -----------------------------
# DRAW PREDICTION BOX
# -----------------------------
def draw_prediction_box(image, predictions, actions, top_n=5):
    """
    Draw a semi-transparent box showing top predictions with percentages using Gujarati text
    """
    h, w = image.shape[:2]
    box_width = 550
    box_height = 50 + (top_n * 50)  # Header + predictions
    box_x = w - box_width - 20
    box_y = 20
    
    # Create overlay for transparency
    overlay = image.copy()
    
    # Draw semi-transparent background
    cv2.rectangle(overlay, (box_x, box_y), (box_x + box_width, box_y + box_height), 
                  (40, 40, 40), -1)
    
    # Blend with original image
    alpha = 0.85
    image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)
    
    # Convert to PIL for Gujarati text
    pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    
    try:
        font_header = ImageFont.truetype("NotoSansGujarati-Regular.ttf", 32)
        font_label = ImageFont.truetype("NotoSansGujarati-Regular.ttf", 26)
        font_percent = ImageFont.truetype("NotoSansGujarati-Regular.ttf", 24)
    except:
        font_header = ImageFont.load_default()
        font_label = ImageFont.load_default()
        font_percent = ImageFont.load_default()
    
    # Draw header
    draw.text((box_x + 20, box_y + 10), "Top Predictions:", font=font_header, fill=(255, 255, 255))
    
    # Get top N predictions
    top_indices = np.argsort(predictions)[-top_n:][::-1]
    
    # Convert back to OpenCV for drawing bars
    image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    # Draw each prediction with percentage bar
    y_offset = box_y + 58
    for idx in top_indices:
        label = actions[idx]
        confidence = predictions[idx]
        percentage = confidence * 100
        
        # Truncate label if too long
        if len(label) > 32:
            display_label = label[:29] + "..."
        else:
            display_label = label
        
        # Convert to PIL to draw Gujarati text
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)
        
        # Draw label
        draw.text((box_x + 20, y_offset - 3), display_label, font=font_label, fill=(255, 255, 255))
        
        # Draw percentage
        draw.text((box_x + box_width - 95, y_offset - 3), f"{percentage:.1f}%", font=font_percent, fill=(255, 255, 255))
        
        # Convert back to OpenCV for drawing bar
        image = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
        # Draw percentage bar
        bar_width = int((box_width - 120) * confidence)
        bar_color = (0, 255, 0) if confidence > 0.8 else (0, 165, 255) if confidence > 0.5 else (0, 100, 255)
        cv2.rectangle(image, (box_x + 20, y_offset + 26), 
                     (box_x + 20 + bar_width, y_offset + 32), bar_color, -1)
        
        y_offset += 50
    
    return image


# 6. REAL-TIME DETECTION LOOP

sequence = []
threshold = 0.8

# smoothing + "only after silence"
raw_labels = []
window_size = 7          # check last N predictions
silence_required = 6     # how many "No sign" windows before new word

last_accepted = None     # last accepted word
silence_counter = 999    # start large so first word can appear

current_word = ""        # THIS is what we display (single word)
current_predictions = np.zeros(len(actions))  # Store current predictions

cap = cv2.VideoCapture(0)

# Set camera resolution for better display on 15 inch laptop
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1366)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 768)

with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Camera not detected.")
            break

        # Mediapipe processing
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = holistic.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Draw landmarks
        mp_drawing.draw_landmarks(
            image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION,
            mp_drawing.DrawingSpec(color=(80, 110, 10), thickness=1, circle_radius=1),
            mp_drawing.DrawingSpec(color=(80, 256, 121), thickness=1, circle_radius=1)
        )
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS
        )
        mp_drawing.draw_landmarks(
            image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
        )
        mp_drawing.draw_landmarks(
            image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
        )

        # Extract keypoints & keep last 30 frames
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:]

        # Predict when we have 30 frames
        if len(sequence) == 30:
            try:
                res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                current_predictions = res  # Store for display
                
                pred_idx = int(np.argmax(res))
                conf = float(res[pred_idx])
                pred_label = actions[pred_idx]

                # Turn low-confidence / unwanted preds into "No sign"
                if conf < threshold or pred_label == 'No sign':
                    label = 'No sign'
                else:
                    label = pred_label

                raw_labels.append(label)

                if len(raw_labels) >= window_size:
                    window = raw_labels[-window_size:]
                    stable_label = max(set(window), key=window.count)

                    if stable_label == 'No sign':
                        # building "silence"
                        silence_counter += 1
                    else:
                        # accept only if:
                        # - different from last accepted
                        # - enough silence before it
                        if stable_label != last_accepted and silence_counter >= silence_required:
                            current_word = stable_label       # OVERWRITE previous word
                            last_accepted = stable_label
                            silence_counter = 0               # reset silence

            except Exception as e:
                print(f"Prediction error: {e}")
                pass

        # # Draw prediction box with percentages
        # image = draw_prediction_box(image, current_predictions, actions, top_n=5)

        # # Draw top bar with ONLY current word
        # cv2.rectangle(image, (0, 0), (640, 40), (245, 117, 16), -1)
        # image = draw_gujarati_text(image, current_word, position=(10, 5), font_size=36)

        # cv2.imshow('GSL Detection', image)

        # Draw prediction box with percentages
        image = draw_prediction_box(image, current_predictions, actions, top_n=5)

        cv2.imshow('GSL Detection', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()