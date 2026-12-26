import numpy as np
import torch, torch.nn

def get_features(waveform, Fs):
    '''
    Returns features (NFRAMES, NFEATS) and labels, as described in the assignment.
    '''
    waveform = np.asarray(waveform, dtype=float)

    def frame(x, length, step):
        nframes = 1 + (len(x) - length) // step
        return np.stack([x[i*step : i*step+length] for i in range(nframes)])

    # Features: pre-emphasis, then magnitude spectrogram (4ms frames, 2ms step)
    emphasized = np.append(waveform[0], waveform[1:] - 0.97 * waveform[:-1])
    L, S = int(0.004 * Fs), int(0.002 * Fs)
    spectrum = np.abs(np.fft.fft(frame(emphasized, L, S), axis=1))
    features = spectrum[:, :L//2]

    # Labels: energy VAD (25ms window, 10ms skip) on the original waveform
    frames = frame(waveform, int(0.025 * Fs), int(0.01 * Fs))
    energy = np.sum(frames**2, axis=1)
    speech = energy > 0.1 * np.max(energy)   # threshold is an assumption

    vad_labels = np.zeros(len(speech), dtype=int)   # 0 = silence
    segment = 0
    previous = False
    for i, active in enumerate(speech):
        if active:
            if not previous:
                segment += 1
            vad_labels[i] = segment
        previous = active

    labels = np.repeat(vad_labels, 5)
    return features, labels

def train_neuralnet(features, labels, iterations):
    '''
    Trains Sequential(LayerNorm, Linear) with cross-entropy loss.
    '''
    n = min(len(features), len(labels))
    X = torch.tensor(features[:n], dtype=torch.float32)
    y = torch.tensor(labels[:n], dtype=torch.long)

    nfeats = X.shape[1]
    nlabels = int(np.max(labels)) + 1
    model = torch.nn.Sequential(
        torch.nn.LayerNorm(nfeats),
        torch.nn.Linear(nfeats, nlabels)
    )

    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    lossvalues = np.zeros(iterations)
    for i in range(iterations):
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()
        lossvalues[i] = loss.item()

    return model, lossvalues

def test_neuralnet(model, features):
    '''
    Returns softmax probabilities (NFRAMES, NLABELS).
    '''
    X = torch.tensor(features, dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(X), dim=1)
    return probabilities.detach().numpy()
