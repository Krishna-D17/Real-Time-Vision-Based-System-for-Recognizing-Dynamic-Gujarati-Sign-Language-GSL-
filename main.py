import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Layer

# 1. DEFINE THE CUSTOM ATTENTION CLASS
# This explains to Keras what "Attention" means
@tf.keras.utils.register_keras_serializable()
class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name='attention_weight', 
                                 shape=(input_shape[-1], 1), 
                                 initializer='normal', 
                                 trainable=True)
        self.b = self.add_weight(name='attention_bias', 
                                 shape=(input_shape[1], 1), 
                                 initializer='zeros', 
                                 trainable=True)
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
    'No sign', 'Deaf', 'Family', 'True', 'Blue', 'Yes', 'Good', 'No', 'Bad', 'You', 
    'Happy', 'Baby', 'Boy', 'Girl', 'Lie', 'Green', 'Help', 'White', 'Home', 'Black', 
    'I', 'Sad', 'Like', 'Work', 'Day', 'Week', 'Angry', "Don't like", 'School', 'Night', 
    'Car', 'Brother', 'Love', 'Learn', 'Evening', 'Thank you', 'Sister', 'Hate', 'Red', 
    'Morning', 'Now', 'Train', 'Expensive', 'Which', 'Easy', 'Tomorrow', 'Walk', 'Tea', 
    'When', 'Hard', 'Yesterday', 'Shop', 'Water', 'Where', 'Understand', 'Bicycle', 
    'Cheap', 'Who', 'Why'
])

# actions = np.array(['કોઈ સંકેત નથી', 'હા', 'ના', 'તમે', 'હું', 'હફ્તો', 'કાર', 'આભાર', 'બહેરાપણું', 'સારું', 'ખરાબ', 'ખુશ','ઉદાસ','ગુસ્સા','ભાઈ', 'બહેન', 'પરિવાર', 'બાળક', 'છોકરો', 'છોકરી', 'પસંદ', 'ના પસંદ', 'પ્રેમ', 'ઘણું નફોકો', 'સાચું','ખોટું', 'મદદ', 'ઘર', 'કામ', 'શાળા', 'શીખો', 'લાલ', 'વાદળી', 'લીલો', 'સફેદ', 'કાળો', 'દિવસ', 'રાત', 'સાંજ', 'સવાર', 'હવે', 'કાલે', 'ગઈકા','સાઈકલ', 'ટ્રેન', 'પગપાળા', 'દુકાન', 'સસ્તું', 'મહંગું', 'ચા', 'પાણી', 'કોણ','કયો', 'ક્યારે', 'ક્યાં', 'કેમ', 'સરળ', 'મુશ્કેલ', 'સમજાયું'])

# 4. LOAD TRAINED MODEL WITH CUSTOM OBJECTS
# model_path = 'final_cnn_bilstm_attention.keras' #date 22/11/2025
model_path='final_model.keras'  # Update with your model path at date 23/11/2025

print(f"Loading model from {model_path}...")
# WE PASS THE CUSTOM CLASS HERE
try:
    model = load_model(model_path, custom_objects={'Attention': Attention})
    print("SUCCESS: Model loaded!")
except Exception as e:
    print("Error loading model:", e)
    print("If this fails, you must copy the 'class Attention' code from your training script.")
    exit()

# 5. HELPER FUNCTION: EXTRACT KEYPOINTS
def extract_keypoints(results):
    if results.face_landmarks:
        face = np.array([[res.x, res.y, res.z] for res in results.face_landmarks.landmark]).flatten()
    else:
        face = np.zeros(468*3)
    
    if results.pose_landmarks:
        pose = np.array([[res.x, res.y, res.z, res.visibility] for res in results.pose_landmarks.landmark]).flatten()
    else:
        pose = np.zeros(33*4)
    
    if results.left_hand_landmarks:
        lh = np.array([[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]).flatten()
    else:
        lh = np.zeros(21*3)

    if results.right_hand_landmarks:
        rh = np.array([[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]).flatten()
    else:
        rh = np.zeros(21*3)
    
    return np.concatenate([pose, face, lh, rh])

# 6. REAL-TIME DETECTION LOOP
sequence = []
sentence = []
threshold = 0.8 

cap = cv2.VideoCapture(0)

with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Camera not detected.")
            break

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) 
        image.flags.writeable = False                  
        results = holistic.process(image)                 
        image.flags.writeable = True                   
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) 
        
        mp_drawing.draw_landmarks(image, results.face_landmarks, mp_holistic.FACEMESH_TESSELATION, 
                                 mp_drawing.DrawingSpec(color=(80,110,10), thickness=1, circle_radius=1), 
                                 mp_drawing.DrawingSpec(color=(80,256,121), thickness=1, circle_radius=1)) 
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(image, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        
        keypoints = extract_keypoints(results)
        sequence.append(keypoints)
        sequence = sequence[-30:] 

        if len(sequence) == 30:
            try:
                res = model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
                
                if res[np.argmax(res)] > threshold: 
                    current_sign = actions[np.argmax(res)]
                    if len(sentence) > 0: 
                        if current_sign != sentence[-1]:
                            sentence.append(current_sign)
                    else:
                        sentence.append(current_sign)

                if len(sentence) > 5: 
                    sentence = sentence[-5:]
            except Exception as e:
                pass # Ignore prediction errors during startup

        cv2.rectangle(image, (0,0), (640, 40), (245, 117, 16), -1)
        cv2.putText(image, ' '.join(sentence), (3,30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
        
        cv2.imshow('GSL Detection', image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()