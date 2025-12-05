import tkinter as tk
from tkinter import messagebox
# import streamlit as st
import tensorflow as tf
import numpy as np
import pickle

MAX_LEN = 100



model = tf.keras.models.load_model("sentiment_model.h5", compile=False)
model.compile(
    loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    optimizer='adam',
    metrics=['accuracy']
)


with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)




def predict_sentiment():
    text = input_box.get("1.0", "end").strip()

    if text == "":
        messagebox.showwarning("Warning", "Please enter text!")
        return

    # Convert text → sequence → padding
    seq = tokenizer.texts_to_sequences([text])
    padded = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=MAX_LEN)

    # Predict
    logits = model.predict(padded)
    prob = tf.sigmoid(logits).numpy()[0][0]


    if prob > 0.5:
        result = f"Positive 😊\n\nConfidence: {prob:.4f}"
    else:
        result = f"Negative 😡\n\nConfidence: {prob:.4f}"

    output_label.config(text=result)





root = tk.Tk()
root.title("Sentiment Analysis App")
root.geometry("480x420")
root.config(bg="white")

title = tk.Label(root, text="Sentiment Analysis (LSTM Model)", font=("Arial", 16, "bold"), bg="white")
title.pack(pady=10)



input_box = tk.Text(root, height=5, width=50, font=("Arial", 12))
input_box.pack(pady=10)


predict_button = tk.Button(root, text="Predict Sentiment", font=("Arial", 14), bg="lightblue",
                           command=predict_sentiment)
predict_button.pack(pady=10)



output_label = tk.Label(root, text="", font=("Arial", 14), bg="white", fg="green")
output_label.pack(pady=10)

root.mainloop()