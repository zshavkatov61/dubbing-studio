# gpu/ — the pipeline steps that run on the GPU host

`scripts/` are the step scripts the GPU worker runs (`backend/apps/dubbing/runner.py`), each in its own model
environment under `DUBBING_BENCH_DIR` (`~/stt_bench/envs/<name>`); `envs/*.txt` are those environments' package
lists. They come from the Uzbek STT / diarization / dubbing research repo (`stt_benchmark/scripts`), where every
choice was benchmarked (Ovoz, 3D-Speaker CAM++ + 1 s overlap, GLM with the whole episode script, OmniVoice);
keep the two in sync when a step changes. Not part of the Docker image (`.dockerignore`) and not linted with the
backend's ruff config.
