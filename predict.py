from ultralytics import YOLO
from pytubefix import YouTube

# Download YouTube video
url = "https://youtu.be/ICETolJBkFA?si=lJehI_iZ7FEYbOk"
yt = YouTube(url)
stream = yt.streams.get_highest_resolution()
video_path = stream.download(output_path=r"C:\Users\devap\OneDrive\Desktop\helmetDetection\test")

model = YOLO("runs/detect/helmet_train/weights/best.pt")

# Predict on downloaded video
results = model.predict(
    source=video_path,
    show=True,
    save=True
)



# from ultralytics import YOLO

# model = YOLO("runs/detect/helmet_train/weights/best.pt")

# # YouTube video prediction
# results = model.predict(
#     source="https://youtu.be/ICETolJBkFA?si=lJehI_iZ7FEYbOk",
#     show=True,
#     save=True
# )


