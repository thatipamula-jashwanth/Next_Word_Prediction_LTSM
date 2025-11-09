import pandas as pd 
import numpy as np
import json
from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding

with open('tokenizer.json','r') as f:
    tokenizer_data = f.read()

tokenizer = tokenizer_from_json(tokenizer_data)

vocab_size = len(tokenizer.word_index) + 1

X_train = np.load('X_test.npy')
y_train = np.load('y_test.npy')
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')

max_len = X_train.shape[1] + 1

model = Sequential([
    Embedding(
        input_dim = vocab_size, output_dim = 64, input_length = max_len - 1
    ),
    LSTM(
        128, activation = 'tanh', recurrent_activation = 'sigmoid', return_sequences = False
    ),
    Dense(
        vocab_size, activation = 'softmax'
    )
])

model.compile(
    loss = 'categorical_crossentropy', optimizer = 'adam', metrics = ['accuracy']
)

model.fit(
    X_train,y_train,
    epochs=40,
    batch_size = 32,
    validation_data = (X_test,y_test)
)

model.save('lstm_nextword_model.keras')