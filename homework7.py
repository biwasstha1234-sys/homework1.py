import numpy as np

def major_chord(f, Fs):
    '''
    Generate a one-half-second major chord, based at frequency f, with sampling frequency Fs.

    @param:
    f (scalar): frequency of the root tone, in Hertz
    Fs (scalar): sampling frequency, in samples/second

    @return:
    x (array): a one-half-second waveform containing the chord
    
    A major chord is three notes, played at the same time:
    (1) The root tone (f)
    (2) A major third, i.e., four semitones above f
    (3) A major fifth, i.e., seven semitones above f
    '''
    # time in seconds of each sample, for half a second
    t = np.arange(int(0.5 * Fs)) / Fs
    # each semitone multiplies the frequency by 2**(1/12)
    third = f * 2 ** (4 / 12)
    fifth = f * 2 ** (7 / 12)
    x = (np.cos(2 * np.pi * f * t)
         + np.cos(2 * np.pi * third * t)
         + np.cos(2 * np.pi * fifth * t))
    return x

def dft_matrix(N):
    '''
    Create a DFT transform matrix, W, of size N.
    
    @param:
    N (scalar): number of columns in the transform matrix
    
    @result:
    W (NxN array): a matrix of dtype='complex' whose (k,n)^th element is:
           W[k,n] = cos(2*np.pi*k*n/N) - j*sin(2*np.pi*k*n/N)
    '''
    n = np.arange(N)
    # np.outer(n, n) builds the table of k*n; Euler's formula gives cos - j*sin
    W = np.exp(-2j * np.pi * np.outer(n, n) / N)
    return W

def spectral_analysis(x, Fs):
    '''
    Find the three loudest frequencies in x.

    @param:
    x (array): the waveform
    Fs (scalar): sampling frequency (samples/second)

    @return:
    f1, f2, f3: The three loudest frequencies (in Hertz)
      These should be sorted so f1 < f2 < f3.
    '''
    # magnitude of each frequency from 0 to Fs/2
    mag = np.abs(np.fft.rfft(x))
    # keep only local peaks, so one tone isn't counted twice
    padded = np.concatenate(([0], mag, [0]))
    peaks = np.where((mag > padded[:-2]) & (mag >= padded[2:]))[0]
    # take the three tallest peaks and put them in frequency order
    top = peaks[np.argsort(mag[peaks])[-3:]]
    f1, f2, f3 = np.sort(top) * Fs / len(x)
    return f1, f2, f3
