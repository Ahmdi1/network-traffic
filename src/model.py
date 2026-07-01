"""
model.py
--------
Defines the Transformer-Enhanced LSTM model and the plain-LSTM baseline.
Import these functions in train.py to build the models.
"""

import tensorflow as tf
from tensorflow.keras import layers, models, Input


def build_transformer_lstm(timesteps, n_features, n_classes,
                            lstm_units=64, num_heads=4,
                            key_dim=32, dropout_rate=0.3):
    """
    Proposed model: Transformer-Enhanced LSTM.

    Architecture:
    Input → LSTM (return_sequences=True) → Dropout
          → Multi-Head Self-Attention → Add + LayerNorm
          → Feed-Forward Block → Add + LayerNorm
          → GlobalAveragePooling → Dropout
          → Dense(32, ReLU) → Output (Softmax)

    Parameters
    ----------
    timesteps    : int — sequence length (79 for Darknet, 10 for host)
    n_features   : int — features per timestep (1 for Darknet, 5 for host)
    n_classes    : int — number of output classes
    lstm_units   : int — LSTM hidden units
    num_heads    : int — number of attention heads
    key_dim      : int — dimension of each attention head
    dropout_rate : float — dropout probability
    """
    inputs = Input(shape=(timesteps, n_features))

    # Step 1: LSTM learns sequential patterns across the feature sequence
    lstm_out = layers.LSTM(lstm_units, return_sequences=True)(inputs)
    lstm_out = layers.Dropout(dropout_rate)(lstm_out)

    # Step 2: Multi-Head Self-Attention — the Transformer part
    # Learns which timesteps/features are most important relative to each other
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=key_dim
    )(lstm_out, lstm_out)

    # Residual connection + normalization (standard Transformer encoder block)
    attn_out = layers.Add()([lstm_out, attn_out])
    attn_out = layers.LayerNormalization()(attn_out)

    # Step 3: Position-wise Feed-Forward block
    ff = layers.Dense(lstm_units, activation='relu')(attn_out)
    ff = layers.Dense(lstm_units)(ff)
    ff = layers.Add()([attn_out, ff])
    ff = layers.LayerNormalization()(ff)

    # Step 4: Collapse sequence → single vector per sample
    pooled = layers.GlobalAveragePooling1D()(ff)
    pooled = layers.Dropout(dropout_rate)(pooled)

    # Step 5: Classification head
    dense   = layers.Dense(32, activation='relu')(pooled)
    outputs = layers.Dense(n_classes, activation='softmax')(dense)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


def build_simple_lstm(timesteps, n_features, n_classes,
                       lstm_units=64, dropout_rate=0.3):
    """
    Baseline model: plain LSTM with no attention.
    Used to prove the Transformer block adds real value.

    Architecture:
    Input → LSTM (last hidden state only) → Dropout
          → Dense(32, ReLU) → Output (Softmax)
    """
    inputs  = Input(shape=(timesteps, n_features))
    x       = layers.LSTM(lstm_units)(inputs)     # return_sequences=False
    x       = layers.Dropout(dropout_rate)(x)
    x       = layers.Dense(32, activation='relu')(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model
