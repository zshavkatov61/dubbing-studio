#!/usr/bin/env bash
# One command for a new GPU host (`make gpu-setup`): everything the studio's pipeline steps need outside Docker, then
# `make gpu-check`. Runs again safely: what is present and right is left alone.
#   1. tools   uv (pinned release) into $BENCH/bin
#   2. envs    the 10 model environments in $BENCH/envs from gpu/envs/<name>.txt, each on its Python and with torch
#              from the CUDA build its list names (+cu121, +cu124, ... or PyPI's default); an existing env that differs
#              from its list is only reported, `--repair` syncs it to the list
#   3. tools   ffmpeg (the static build shipped in the tools env) linked as $BENCH/bin/ffmpeg; yt-dlp is in the env
#   4. diar    CAM++ ONNX model (sherpa-onnx release, checksum checked) and the 3D-Speaker repo at a pinned commit
#   5. models  the weights of every model the steps load, into the caches they read (HF_HOME = $BENCH/models/hf,
#              ModelScope's default ~/.cache/modelscope) - ~40 GB, so the first job does not download mid-run
# The LLM key is not set up here (it never goes into files of this repo): see the end of the run.
# Usage: scripts/gpu_setup.sh [--repair] [--skip-models] [--only tools,envs,diar,models]
# Logs: $BENCH/logs/gpu_setup_*.log
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
if [ -f .env ]; then set -a; . ./.env; set +a; fi
BENCH=$(eval echo "${DUBBING_BENCH_DIR:-$HOME/stt_bench}")
REPAIR=no SKIP_MODELS=no ONLY=tools,envs,diar,models
while [ $# -gt 0 ]; do
  case "$1" in
    --repair) REPAIR=yes ;;
    --skip-models) SKIP_MODELS=yes ;;
    --only) ONLY=$2; shift ;;
    *) echo "unknown option $1 (see the header of $0)"; exit 2 ;;
  esac
  shift
done
want() { case ",$ONLY," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

# name:python - the versions the working host runs (2026-12)
ENVS="3dspeaker:3.10 cohere:3.12 dub:3.11 fw:3.12 hf4:3.12 hf5:3.12 nemotron:3.12 omnivoice:3.11 qwenasr:3.12 tools:3.12"
UV_VERSION=0.13.10
CAMPP_URL=https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx
CAMPP_SHA256=53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b
SPEAKERLAB_REPO=https://github.com/modelscope/3D-Speaker.git
SPEAKERLAB_COMMIT=065629c313eaf1a01c65c640c46d77e61e9607b4

mkdir -p "$BENCH/bin" "$BENCH/envs" "$BENCH/logs" "$BENCH/models/hf" "$BENCH/diar/models" "$BENCH/diar/repos"
export PATH="$BENCH/bin:$PATH" HF_HOME="$BENCH/models/hf" HF_HUB_ENABLE_HF_TRANSFER=0
say() { printf '\n== %s\n' "$*"; }

# ---------------------------------------------------------------- 1. uv
if want tools; then
  say "uv"
  if UV=$(command -v uv); then
    echo "uv: $($UV --version) ($UV)"
  else
    url=https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-x86_64-unknown-linux-gnu.tar.gz
    curl -fsSL "$url" | tar -xz -C "$BENCH/bin" --strip-components 1
    echo "uv: installed $("$BENCH/bin/uv" --version) into $BENCH/bin"
  fi
fi
UV=$(command -v uv || echo "$BENCH/bin/uv")

# ---------------------------------------------------------------- 2. model environments
if want envs; then
  say "model environments ($BENCH/envs)"
  pids=()
  for spec in $ENVS; do
    name=${spec%%:*}; py=${spec#*:}; req="$REPO/gpu/envs/$name.txt"; env="$BENCH/envs/$name"
    tag=$(sed -nE 's/^torch==[^+]+\+(cu[0-9]+|cpu)$/\1/p' "$req")
    backend=(); [ -n "$tag" ] && backend=(--torch-backend "$tag")
    if [ -x "$env/bin/python" ]; then
      # compared without the build tag (+cu132 / +cpu): the CUDA build of a package is the same release
      strip() { sed -E 's/\+(cu[0-9]+|cpu)$//' | sort; }
      if diff -q <(VIRTUAL_ENV="$env" "$UV" pip freeze 2>/dev/null | strip) <(strip < "$req") >/dev/null; then
        echo "$name: ok (matches gpu/envs/$name.txt)"
        continue
      fi
      if [ "$REPAIR" != yes ]; then
        echo "$name: present, differs from gpu/envs/$name.txt - left as is (--repair syncs it)"
        continue
      fi
    fi
    echo "$name: installing (Python $py, torch ${tag:-from PyPI}) - log: $BENCH/logs/gpu_setup_env_$name.log"
    (
      set -x
      [ -x "$env/bin/python" ] || "$UV" venv --python "$py" "$env"
      VIRTUAL_ENV="$env" "$UV" pip sync "${backend[@]}" "$req"
    ) > "$BENCH/logs/gpu_setup_env_$name.log" 2>&1 &
    pids+=("$!:$name")
  done
  failed=0
  for p in "${pids[@]}"; do
    if wait "${p%%:*}"; then echo "${p#*:}: installed"; else echo "${p#*:}: FAILED - see $BENCH/logs/gpu_setup_env_${p#*:}.log"; failed=1; fi
  done
  [ $failed = 0 ] || { echo "Some environments failed; fix and run again."; exit 1; }
fi

# ---------------------------------------------------------------- 3. ffmpeg
if want tools; then
  say "ffmpeg"
  if [ -x "$BENCH/envs/tools/bin/python" ]; then
    exe=$("$BENCH/envs/tools/bin/python" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
    ln -sfn "$exe" "$BENCH/bin/ffmpeg"
    echo "ffmpeg: $("$BENCH/bin/ffmpeg" -version | head -1)"
  else
    echo "ffmpeg: needs the tools env first (run with --only envs,tools)"
  fi
fi

# ---------------------------------------------------------------- 4. diarization files
if want diar; then
  say "diarization files"
  m="$BENCH/diar/models/campp.onnx"
  if [ -f "$m" ] && [ "$(sha256sum "$m" | cut -d' ' -f1)" = "$CAMPP_SHA256" ]; then
    echo "CAM++ model: ok"
  else
    curl -fsSL "$CAMPP_URL" -o "$m.part"
    [ "$(sha256sum "$m.part" | cut -d' ' -f1)" = "$CAMPP_SHA256" ] || { echo "CAM++ model: checksum mismatch"; exit 1; }
    mv "$m.part" "$m"; echo "CAM++ model: downloaded"
  fi
  r="$BENCH/diar/repos/3D-Speaker"
  if [ -d "$r/.git" ] && [ "$(git -C "$r" rev-parse HEAD)" = "$SPEAKERLAB_COMMIT" ]; then
    echo "3D-Speaker repo: ok"
  else
    [ -d "$r/.git" ] || git clone -q "$SPEAKERLAB_REPO" "$r"
    git -C "$r" fetch -q origin "$SPEAKERLAB_COMMIT" 2>/dev/null || git -C "$r" fetch -q --unshallow origin 2>/dev/null || true
    git -C "$r" checkout -q "$SPEAKERLAB_COMMIT"
    echo "3D-Speaker repo: at ${SPEAKERLAB_COMMIT:0:7}"
  fi
fi

# ---------------------------------------------------------------- 5. model weights
if want models && [ "$SKIP_MODELS" != yes ]; then
  say "model weights (HF cache $HF_HOME, ModelScope ~/.cache/modelscope)"
  # a token for gated models: the usual place is ~/.cache/huggingface/token, HF_HOME moves where it is looked for
  if [ ! -f "$HF_HOME/token" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
    install -m 600 "$HOME/.cache/huggingface/token" "$HF_HOME/token"
  fi
  fetch() {  # fetch <env> <label> <python code>: download only, nothing is loaded on the GPU
    echo "$1: $2"
    "$BENCH/envs/$1/bin/python" -c "$3" >> "$BENCH/logs/gpu_setup_models.log" 2>&1 \
      || { echo "  FAILED - see $BENCH/logs/gpu_setup_models.log"; return 1; }
  }
  HF='from huggingface_hub import snapshot_download as download'
  MS='from modelscope import snapshot_download as download'
  fetch hf5 "Ovoz (STT Uzbek)" "$HF; download('ali10x/ovoz-stt-v1-600m')"
  fetch hf4 "GigaAM-Multilingual v2 (check by ear: Kyrgyz, Tajik, Turkmen)" \
    "$HF; download('ai-sage/GigaAM-Multilingual-v2', revision='rnnt')"
  fetch cohere "Cohere Transcribe 2.0 (STT English)" "$HF; download('CohereLabs/cohere-transcribe-2.0')"
  fetch qwenasr "Qwen3-ASR + forced aligner (STT ru/zh/fr/es)" \
    "$HF; download('Qwen/Qwen3-ASR-1.7B'); download('Qwen/Qwen3-ForcedAligner-0.6B')"
  fetch fw "faster-whisper large-v3 (STT Arabic, English second ASR)" "$HF; download('Systran/faster-whisper-large-v3')"
  fetch omnivoice "OmniVoice + Whisper large-v3-turbo (voicing, check by ear)" \
    "$HF; download('k2-fsa/OmniVoice'); download('openai/whisper-large-v3-turbo')"
  fetch dub "Demucs htdemucs_ft (voice / background)" "from demucs.pretrained import get_model; get_model('htdemucs_ft')"
  fetch dub "emotion2vec+ large (emotions)" "$MS; download('iic/emotion2vec_plus_large')"
  fetch 3dspeaker "3D-Speaker CAM++ + FSMN VAD (who speaks when)" \
    "$MS; download('iic/speech_campplus_sv_zh_en_16k-common_advanced', revision='v1.0.0'); download('iic/speech_fsmn_vad_zh-cn-16k-common-pytorch', revision='v2.0.4')"
  echo "Silero VAD ships inside the silero-vad package (hf4); no download."
fi

# ---------------------------------------------------------------- the LLM key and the check
if [ ! -s "$BENCH/.secrets/llm_url" ] || [ ! -s "$BENCH/.secrets/llm_key" ]; then
  say "LLM key (by hand, never in this repo)"
  echo "mkdir -p $BENCH/.secrets && chmod 700 $BENCH/.secrets"
  echo "printf '%s\\n' 'https://<llm server>/v1' > $BENCH/.secrets/llm_url"
  echo "read -rs KEY && printf '%s\\n' \"\$KEY\" > $BENCH/.secrets/llm_key && chmod 600 $BENCH/.secrets/llm_*"
fi
say "check"
python3 "$REPO/scripts/gpu_check.py"
