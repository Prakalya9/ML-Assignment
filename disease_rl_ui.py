import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import messagebox

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("Training.csv")

# Adjust if your target column is named differently
TARGET_COL = "disease"

X = df.drop(TARGET_COL, axis=1)
y = df[TARGET_COL]

symptoms = X.columns.tolist()

# Encode diseases
disease_encoder = LabelEncoder()
y_encoded = disease_encoder.fit_transform(y)

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X.values,
    y_encoded,
    test_size=0.2,
    random_state=42
)

# ==========================
# SIMPLE Q-LEARNING
# ==========================

num_states = len(X_train)
num_actions = len(np.unique(y_encoded))

Q = np.zeros((num_states, num_actions))

alpha = 0.1
gamma = 0.9
epsilon = 0.1

episodes = 1000

for episode in range(episodes):

    state = np.random.randint(0, num_states)

    if np.random.rand() < epsilon:
        action = np.random.randint(num_actions)
    else:
        action = np.argmax(Q[state])

    reward = 10 if action == y_train[state] else -5

    next_state = np.random.randint(num_states)

    Q[state, action] = Q[state, action] + alpha * (
        reward +
        gamma * np.max(Q[next_state]) -
        Q[state, action]
    )

print("Q-Learning Training Completed")

# ==========================
# PREDICTION FUNCTION
# ==========================

def predict_disease_rl(user_input):

    similarities = []

    for i in range(len(X_train)):
        sim = np.sum(user_input == X_train[i])
        similarities.append(sim)

    best_state = np.argmax(similarities)

    action = np.argmax(Q[best_state])

    disease = disease_encoder.inverse_transform([action])[0]

    return disease

# ==========================
# UI
# ==========================

window = tk.Tk()
window.title("Disease Prediction using Reinforcement Learning")
window.geometry("700x650")

title = tk.Label(
    window,
    text="Disease Prediction using Q-Learning",
    font=("Arial", 16, "bold")
)
title.pack(pady=10)

info = tk.Label(
    window,
    text="Enter 1 if symptom is present else 0",
    font=("Arial", 11)
)
info.pack()

# Scrollable area
canvas = tk.Canvas(window)
scrollbar = tk.Scrollbar(window, orient="vertical",
                         command=canvas.yview)

scroll_frame = tk.Frame(canvas)

scroll_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(
        scrollregion=canvas.bbox("all")
    )
)

canvas.create_window((0, 0),
                     window=scroll_frame,
                     anchor="nw")

canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left",
            fill="both",
            expand=True)

scrollbar.pack(side="right",
               fill="y")

entries = {}

for symptom in symptoms:

    row = tk.Frame(scroll_frame)
    row.pack(fill="x", pady=2)

    label = tk.Label(
        row,
        text=symptom,
        width=30,
        anchor="w"
    )
    label.pack(side="left")

    entry = tk.Entry(row, width=5)
    entry.insert(0, "0")
    entry.pack(side="left")

    entries[symptom] = entry

# ==========================
# BUTTON FUNCTION
# ==========================

def rl_prediction():

    try:

        values = [
            int(entries[s].get())
            for s in symptoms
        ]

        values = np.array(values)

        disease = predict_disease_rl(values)

        messagebox.showinfo(
            "RL Prediction",
            f"Predicted Disease:\n\n{disease}"
        )

    except ValueError:
        messagebox.showerror(
            "Input Error",
            "Enter only 0 or 1"
        )

predict_btn = tk.Button(
    window,
    text="Predict Disease (Q-Learning)",
    command=rl_prediction,
    bg="lightblue",
    width=35
)

predict_btn.pack(pady=10)

window.mainloop()