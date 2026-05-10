import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import random   
st.title("Emotion Music App 🎵")

model = load_model("emotion_model.h5")

emotions = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

if st.button("Start Camera"):
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()

    if ret:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray, (48,48))
        face = face / 255.0
        face = face.reshape(1,48,48,1)

        pred = model.predict(face)
        emotion = emotions[np.argmax(pred)]

        st.image(frame, channels="BGR")
        st.write("Emotion:", emotion)


        music = {
            "Happy": ["https://youtu.be/ZbZSe6N_BXs"],
            "Sad": ["https://youtu.be/2Vv-BfVoq4g"],
            "Angry": ["https://youtu.be/fLexgOxsZu0"],
            "Surprise": ["https://youtu.be/kJQP7kiw5Fk"]
            
        }

        if emotion in music:
            st.write("🎵 Recommended Song:")
            st.write(random.choice(music[emotion]))


        query = emotion + " mood songs"
        youtube_url = f"https://www.youtube.com/results?search_query={query}"

        st.write("🔎 More songs:")
        st.write(youtube_url)

    cap.release()