FROM isu-challenge-base

# The generator needs OpenCV on top of the base image (torch, torchvision, numpy, Pillow are already there).
# Everything else (student, camera and LED models, decoder tables) is in this folder, mounted at /submission:
# nothing is downloaded at run time.
RUN pip install opencv-python-headless==4.10.0.84
