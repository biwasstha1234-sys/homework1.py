import numpy as np

def VAD(waveform, Fs):
    '''
    Extract the segments that have energy greater than 10% of maximum.
    Calculate the energy in frames that have 25ms frame length and 10ms frame step.
    
    @params:
    waveform (np.ndarray(N)) - the waveform
    Fs (scalar) - sampling rate
    
    @returns:
    segments (list of arrays) - list of the waveform segments where energy is 
       greater than 10% of maximum energy
    '''
    frame_length = int(0.025 * Fs)
    step = int(0.01 * Fs)
    num_frames = 1 + (len(waveform) - frame_length) // step
    # energy of a frame is the sum of its squared samples
    energy = np.array([np.sum(np.square(waveform[i*step : i*step+frame_length], dtype=float))
                       for i in range(num_frames)])
    active = energy > 0.1 * np.max(energy)
    # pad with False so every loud run has a start and an end
    changes = np.diff(np.concatenate(([False], active, [False])).astype(int))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]   # first quiet frame after each run
    segments = [waveform[s*step : (e-1)*step + frame_length]
                for s, e in zip(starts, ends)]
    return segments

def segments_to_models(segments, Fs):
    '''
    Create a model spectrum from each segment:
    Pre-emphasize each segment, then calculate its spectrogram with 4ms frame length and 2ms step,
    then keep only the low-frequency half of each spectrum, then average the low-frequency spectra
    to make the model.
    
    @params:
    segments (list of arrays) - waveform segments that contain speech
    Fs (scalar) - sampling rate
    
    @returns:
    models (list of arrays) - average log spectra of pre-emphasized waveform segments
    '''
    frame_length = int(0.004 * Fs)
    step = int(0.002 * Fs)
    models = []
    for segment in segments:
        x = np.asarray(segment, dtype=float)
        # pre-emphasis boosts high frequencies: y[n] = x[n] - 0.97*x[n-1]
        y = np.append(x[0], x[1:] - 0.97 * x[:-1])
        num_frames = 1 + (len(y) - frame_length) // step
        frames = np.array([y[i*step : i*step+frame_length] for i in range(num_frames)])
        mstft = np.abs(np.fft.fft(frames, axis=1))
        # decibels, with a floor 60 dB below the peak
        spectrogram = 20 * np.log10(np.maximum(0.001 * np.max(mstft), mstft))
        # the upper half mirrors the lower half, so drop it
        low = spectrogram[:, :frame_length // 2]
        models.append(np.mean(low, axis=0))
    return models

def recognize_speech(testspeech, Fs, models, labels):
    '''
    Chop the testspeech into segments using VAD, convert it to models using segments_to_models,
    then compare each test segment to each model using cosine similarity,
    and output the label of the most similar model to each test segment.
    
    @params:
    testspeech (array) - test waveform
    Fs (scalar) - sampling rate
    models (list of Y arrays) - list of model spectra
    labels (list of Y strings) - one label for each model
    
    @returns:
    sims (Y-by-K array) - cosine similarity of each model to each test segment
    test_outputs (list of strings) - recognized label of each test segment
    '''
    test_models = segments_to_models(VAD(testspeech, Fs), Fs)
    sims = np.zeros((len(models), len(test_models)))
    for y, model in enumerate(models):
        for k, test in enumerate(test_models):
            # cosine similarity: dot product divided by both lengths
            sims[y, k] = np.dot(model, test) / (np.linalg.norm(model) * np.linalg.norm(test))
    # for each test segment (column), pick the best model (row)
    test_outputs = [labels[i] for i in np.argmax(sims, axis=0)]
    return sims, test_outputs
