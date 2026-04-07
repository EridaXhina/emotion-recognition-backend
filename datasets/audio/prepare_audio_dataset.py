import os
import shutil


BASE_PATH = os.getcwd()  
RAVDESS_PATH = os.path.join(BASE_PATH, "datasets", "audio", "audio_speech_actors_01-24")

OUTPUT_PATH = r"datasets/audio"


emotion_map = {
    "01": "neutral",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",   
    "08": "surprise"  
}

os.makedirs(OUTPUT_PATH, exist_ok=True)

for actor in os.listdir(RAVDESS_PATH):
    actor_path = os.path.join(RAVDESS_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    for file in os.listdir(actor_path):
        if not file.endswith(".wav"):
            continue

        emotion_code = file.split("-")[2]

        if emotion_code in emotion_map:
            emotion = emotion_map[emotion_code]
            emotion_folder = os.path.join(OUTPUT_PATH, emotion)
            os.makedirs(emotion_folder, exist_ok=True)

            shutil.copy(
                os.path.join(actor_path, file),
                os.path.join(emotion_folder, file)
            )

print("✅ Dataset gati")
