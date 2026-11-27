# Track B weight files (not in git)

Put these files in one folder and pass it to `submission/build_folder.py --weights` (run from `track_b/`); the script checks every SHA-256 and repacks the 12 `.pt` files into two safetensors files. Classifiers, specialists, towers and gates were fitted on renders and the real photos 0-29 only.

| File | SHA-256 |
|---|---|
| `trackb_b17_512_s0_ft30_fp16.pt` | `faf1a92dd4772fb9439f2964c292f5e372587d282856d0b0e4be8d64d887224e` |
| `trackb_b17_512_s1_ft30_fp16.pt` | `9e4e5b6c7cc76dd43e4d01cb41686e05aa47f5f65bb73780e5f7df531db4d723` |
| `trackb_b17_512_s2_ft30_fp16.pt` | `252934038b2ec1c73ffeac74a18a8fcf0fe1332fe63696112f6f597bf3ad1a0c` |
| `trackb_b18_512_s0_ft30_fp16.pt` | `a034429b1fed0f011eea1dde2cff1e8126437c84044040cb791a70f5dc639220` |
| `trackb_b18_512_s1_ft30_fp16.pt` | `409a9c60fcd828f3c73ab24812c90a10522b8b9df4e1bd6942ed5664902bd3cd` |
| `trackb_b18_512_s2_ft30_fp16.pt` | `ece575868f961802051d057ade79ac62f1946b163851903fbac63071be8cc9c6` |
| `trackb_suitpose_s0_ft30_fp16.pt` | `d830fcc6d2c2985f81b189fa79f1827db7ed4811098ce5c38990c00eedcb9d07` |
| `trackb_suitpose_s1_ft30_fp16.pt` | `8d9d1d8e86d33b7b69073a87de72055bbf0717a1b66feb2325b9c1ebe3f5f836` |
| `trackb_suitpose_s2_ft30_fp16.pt` | `1a6066d1302c0b4d74fcd24183eb117f9191e8980e95459c1db313c5fbc515b9` |
| `trackb_phone_siglip2_s0_int8.pt` | `0c9be18b721b4b562108161c1661e8976346283303ee19561d881b6d873ac19a` |
| `trackb_phone_siglip2_s1_int8.pt` | `7431f4156e6d29ec5a569acbb2f9826ea8f75680f32a6b3b30a8f2ca213e600b` |
| `trackb_phone_siglip2_s2_int8.pt` | `4cc1509aef07da6c6e7c1c60f6b5a76826a90646c16f4d8da8a4b45f105991d0` |
| `siglip2_vision_config.json` | `943579728da536148ea6744a4bca2f78611031cf73e58dc1b7b957ae03aa159b` |
| `b1_space.json` | `788a232ed91df794b79aa461e03cda0fcb2339057bc09acabab63bf1eb622b11` |
| `garage_gate.json` | `e69384ab40539c27ad76fe309a17963071886d4fd96717ae2daafa9d259410a4` |
| `real_gate.json` | `ed64b535375a313b1b0d29e09c216eafbc7fa4705e20b70ba0529ac072621a63` |
| `real_gate_b17.json` | `2c7dc6f5a1d2841e4c09e95847199a4264f4d434ce99c1a7d510587b301a6f22` |
| `cascade_gate_b18_s0.json` (in git: `track_b/weights_extra/`) | `3ee05c8bc96841f88a2117f3df1b83a6a1360729512504e443358e7334d70df6` |

Qwen3-VL-2B-Instruct (revision `89644892e4d85e24eaac8bacfd4f463576704203`) is downloaded and repacked by the `Dockerfile` at build time (`pack_vlm.py ... 8lm`).
