FROM isu-challenge-base

# C35 (C34 2B-only + C33 fast loader/safetensors/cascade): Qwen3-VL-2B at REAL_VLM_REVISION
COPY pack_vlm.py vocab_cut.json /opt/iut/
RUN hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir /tmp/q2b \
 && python /opt/iut/pack_vlm.py /tmp/q2b /opt/iut/qwen3vl2b /opt/iut/vocab_cut.json qwen3vl2b 8lm \
 && rm -rf /tmp/q2b \
 && chmod -R a+rX /opt/iut
