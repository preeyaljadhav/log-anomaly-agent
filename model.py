# model.py
# Goal: define the LSTM autoencoder (the model blueprint)
# and do a quick test that data flows through it correctly.

import torch
import torch.nn as nn

# --- Define the LSTM Autoencoder ---
class LSTMAutoencoder(nn.Module):
    def __init__(self, seq_len=50, n_features=1, hidden_size=32, code_size=16):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features

        # ENCODER: reads the sequence and squeezes it into a small "code"
        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=code_size,
            batch_first=True
        )

        # DECODER: takes the code and rebuilds the full sequence
        self.decoder = nn.LSTM(
            input_size=code_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        # Final layer: turns decoder output back into single numbers per step
        self.output_layer = nn.Linear(hidden_size, n_features)

    def forward(self, x):
        # x comes in as (batch, seq_len). Add a feature dimension -> (batch, seq_len, 1)
        x = x.unsqueeze(-1)

        # --- Encode ---
        # We only need the final summary (the "code") from the encoder
        _, (hidden, _) = self.encoder(x)
        # hidden shape: (1, batch, code_size) -> the compressed summary

        # --- Prepare the code to be rebuilt into a full sequence ---
        # Repeat the code once per time step so the decoder can expand it
        code = hidden.repeat(self.seq_len, 1, 1).permute(1, 0, 2)

        # --- Decode ---
        decoded, _ = self.decoder(code)

        # Turn decoder output into a rebuilt sequence
        out = self.output_layer(decoded)

        # Remove the feature dimension -> back to (batch, seq_len)
        return out.squeeze(-1)


# --- Quick test: make sure data flows through without errors ---
if __name__ == "__main__":
    print("Building model...")
    model = LSTMAutoencoder()
    print(model)

    # Make a tiny fake batch: 4 sequences of length 50
    fake_batch = torch.rand(4, 50)
    print("\nInput shape:", fake_batch.shape)

    # Pass it through the model
    output = model(fake_batch)
    print("Output shape:", output.shape)

    print("\nIf input and output shapes match, the model works!")