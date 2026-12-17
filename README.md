# Weather Talking Bot

A Python voice assistant that listens for a weather question, extracts the location and date, and reads the response aloud. Try asking about tomorrow’s forecast or comparing temperatures in two cities.

## Request flow

| Step | Implementation in [a.py](a.py) |
| --- | --- |
| Listen | SpeechRecognition captures microphone audio and uses Google speech recognition for transcription. |
| Interpret | The script extracts dates and locations and selects a weather query. |
| Retrieve | OpenWeather helpers request forecasts, air quality, sunrise and sunset data. |
| Respond | The response generator prepares an answer and pyttsx3 speaks it. |

## Local prerequisites

Use a Python virtual environment with a working microphone, speakers and network access.

```sh
python -m pip install SpeechRecognition PyAudio pyttsx3 requests google-generativeai pytz nltk python-dateutil
```

PyAudio may require PortAudio on your system. The script also downloads NLTK resources at startup.

Review the OpenWeather and Gemini configuration in a private working copy before running `python a.py`. Use your own service configuration, keep credentials out of commits and verify that the requested APIs are available on your plan. Some requests use plain HTTP in this version. Avoid sensitive locations and review the transport before sending live requests.

Use a generic city name for the first test. If transcription fails, check the default input device and microphone permissions before troubleshooting the forecast service.
