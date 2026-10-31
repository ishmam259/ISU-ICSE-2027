FROM isu-challenge-base

# InternVL3-2B at the revision in iut_system.py (VLM_REVISION), into the image's Hugging Face cache (HF_HOME of the
# base image): the evaluation has no network. The classifier weights are in this folder, mounted at /submission.
RUN hf download OpenGVLab/InternVL3-2B-hf --revision cb57a075cb75a2e6d1b668b128d48bb00ae321d2 \
 && chmod -R a+rX "$HF_HOME"
