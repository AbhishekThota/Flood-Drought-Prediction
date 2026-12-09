"""LSTM + GRU network with two outputs.

- z_next:     next month's rainfall as a standardised score (regression)
- flood_prob: probability that next month is a 'large excess' monsoon month

The second head exists because a regression model trained on average error
learns to stay close to the mean and almost never predicts extremes. Training a
classifier on the rare flood months directly (with class weighting) gives a
usable early-warning signal.
"""


def build_model(window, n_features, lstm_units=64, gru_units=32, dropout=0.2, flood_weight=1.0):
    from tensorflow import keras
    from tensorflow.keras import layers

    seq_in = keras.Input(shape=(window, n_features), name="history")
    x = layers.LSTM(lstm_units, return_sequences=True, name="lstm")(seq_in)
    x = layers.Dropout(dropout)(x)
    x = layers.GRU(gru_units, name="gru")(x)
    x = layers.Dropout(dropout)(x)
    shared = layers.Dense(16, activation="relu")(x)

    z_out = layers.Dense(1, name="z_next")(shared)
    flood_out = layers.Dense(1, activation="sigmoid", name="flood_prob")(shared)

    model = keras.Model(seq_in, [z_out, flood_out], name="lstm_gru_rainfall")
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss={"z_next": "huber", "flood_prob": "binary_crossentropy"},
                  loss_weights={"z_next": 1.0, "flood_prob": flood_weight},
                  metrics={"z_next": ["mae"], "flood_prob": [keras.metrics.AUC(name="auc")]})
    return model
