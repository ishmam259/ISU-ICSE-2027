FROM isu-challenge-base

# The generator needs OpenCV on top of the base image (torch, torchvision, numpy, Pillow, transformers are already there).
# The student, camera and LED models and the decoder tables are in this folder, mounted at /submission.
RUN pip install opencv-python-headless==4.10.0.84
