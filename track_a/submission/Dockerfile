FROM isu-challenge-base

# The generator needs OpenCV on top of the base image (torch, torchvision, numpy, Pillow, transformers are already there).
# The student, camera and LED models and the decoder tables are in this folder, mounted at /submission.
RUN pip install opencv-python-headless==4.10.0.84

# qwen_attack.py (the run-time check of the garage scenes' perturbation, translator.HYBRID) uses Qwen2.5-VL-3B-Instruct at a
# pinned revision. It is downloaded here, at build time, into HF_HOME (set by the base image); nothing is downloaded at run time.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct', revision='66285546d2b821cf421d4f5eb2576359d3770cd3')"  && chmod -R a+rwX "$HF_HOME"
ENV HF_HUB_OFFLINE=1
