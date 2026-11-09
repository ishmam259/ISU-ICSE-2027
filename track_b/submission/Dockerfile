FROM isu-challenge-base

# Qwen3-VL-4B and Qwen3-VL-2B at the revisions in iut_system.py (VLM_REVISION, REAL_VLM_REVISION), into the image's
# Hugging Face cache (HF_HOME of the base image): the evaluation has no network. The classifier weights are in this
# folder, mounted at /submission.
RUN hf download Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
 && hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 \
 && chmod -R a+rX "$HF_HOME"
