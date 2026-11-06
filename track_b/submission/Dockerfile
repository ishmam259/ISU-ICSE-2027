FROM isu-challenge-base

# InternVL3-2B and Qwen3-VL-4B at the revisions in iut_system.py (VLM_REVISION, EMO_REVISION), into the image's
# Hugging Face cache (HF_HOME of the base image): the evaluation has no network. The classifier weights are in this
# folder, mounted at /submission.
RUN hf download OpenGVLab/InternVL3-2B-hf --revision cb57a075cb75a2e6d1b668b128d48bb00ae321d2 \
 && hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
 && chmod -R a+rX "$HF_HOME"
