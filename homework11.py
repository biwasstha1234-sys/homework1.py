import speech_recognition as sr

def transcribe_wavefile(filename, language):
    '''
    Read an audio file and return the recognized speech as text.

    @params:
    filename (str) - the filename from which to read the audio
    language (str) - the language of the audio, e.g. "en-US" or "ja-JP"

    @returns:
    text (str) - the recognized speech
    '''
    recognizer = sr.Recognizer()
    with sr.AudioFile(filename) as source:
        audio = recognizer.record(source)   # read the whole file
    return recognizer.recognize_google(audio, language=language)
