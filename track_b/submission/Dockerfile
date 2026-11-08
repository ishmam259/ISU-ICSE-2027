FROM isu-challenge-base

# Qwen3-VL-4B at the revision in iut_system.py (VLM_REVISION), into the image's Hugging Face cache (HF_HOME of the base
# image): the evaluation has no network. The classifier weights are in this folder, mounted at /submission.
RUN hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
 && chmod -R a+rX "$HF_HOME"
