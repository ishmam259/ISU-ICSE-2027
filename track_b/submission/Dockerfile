FROM isu-challenge-base

# C34: Qwen3-VL-2B only (iut_system.NO_MAIN_VLM, the 4B is not used), at REAL_VLM_REVISION in iut_system.py, repacked by
# pack_vlm.py into /opt/iut: chunks of about 256 MB, the vocabulary cut to the token ids of our fixed questions
# (vocab_cut.json) and large bf16 tensors stored in an exact 12-bit form. The evaluation has no network. The original
# downloads are deleted in the same step, so the image keeps only the packed copy. The classifier weights are in this
# folder, mounted at /submission.
COPY pack_vlm.py vocab_cut.json /opt/iut/
RUN hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir /tmp/q2b \
 && python /opt/iut/pack_vlm.py /tmp/q2b /opt/iut/qwen3vl2b /opt/iut/vocab_cut.json qwen3vl2b 12 \
 && rm -rf /tmp/q2b \
 && chmod -R a+rX /opt/iut
