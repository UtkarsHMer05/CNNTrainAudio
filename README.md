# CNNTrainAudio

End-to-end audio classification system for ESC-50 style environmental sounds, built with:
- PyTorch CNN training on Modal GPU
- Serverless GPU inference endpoint with Modal FastAPI
- Next.js + React dashboard for waveform, spectrogram, and internal CNN feature-map visualization

## Table of Contents

- Project Goals
- Feature Set
- Repository Structure
- Architecture Overview
- Deep Learning Model Architecture
- Training System (`train.py`)
- Inference System (`main.py`)
- Frontend Dashboard (`audio-cnn`)
- API Input/Output Example
- API Status and Smoke Tests
- Runbook
- Command Cheat Sheet
- Troubleshooting Matrix
- Operational Notes and Gotchas
- Current Implementation Quality Notes
- Production Hardening Checklist
- FAQ
- Suggested Next Improvements
- Additional Docs

## 5-Minute Quick Start

From repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
npm --prefix audio-cnn install

# terminal 1 (inference)
modal serve main.py

# terminal 2 (frontend)
npm run dev
```

Then upload a `.wav` file from the dashboard.

## Project Goals

This project is designed to:
- Train a deep audio CNN on ESC-50 audio classes
- Serve low-latency GPU inference through a serverless endpoint
- Return explainability artifacts (feature maps + input spectrogram)
- Visualize predictions and internals in a browser UI

## Feature Set

Implemented features in the current codebase:
- Deep audio CNN for sound classification
- ResNet-style architecture with residual blocks
- Mel Spectrogram audio-to-image conversion
- Data augmentation with Mixup and Time/Frequency Masking
- Serverless GPU inference with Modal
- Interactive Next.js and React dashboard
- Visualization of internal CNN feature maps
- Real-time audio classification with confidence scores
- Waveform and Spectrogram visualization
- FastAPI inference endpoint (Modal decorator)
- Optimized training with AdamW and OneCycleLR scheduler
- TensorBoard integration for training analysis
- Batch Normalization for stable and fast training
- Tailwind CSS + shadcn-style UI primitives
- Pydantic request validation for inference payload

## Repository Structure

```text
.
├── model.py                  # AudioCNN + ResidualBlock definition
├── train.py                  # Modal GPU training pipeline
├── main.py                   # Modal GPU inference endpoint
├── requirements.txt          # Python dependencies for train/inference images
├── package.json              # Root scripts delegating to audio-cnn
├── 1.wav                     # Sample WAV used by local entrypoint in main.py
├── tensorboard_logs/         # Local TensorBoard event logs (if produced locally)
└── audio-cnn/
    ├── package.json          # Next.js app scripts + deps
    ├── next.config.js        # Turbopack root configuration
    ├── src/app/page.tsx      # Main dashboard page + upload + API call
    ├── src/app/layout.tsx    # App shell and metadata
    ├── src/components/       # Waveform, FeatureMap, ColorScale, UI primitives
    ├── src/lib/              # Color mapping + utility helpers
    ├── src/styles/globals.css# Tailwind v4 theme and global styles
    └── src/env.js            # Runtime env validation scaffold
```

## Architecture Overview

### 1) System component diagram

```mermaid
flowchart LR
  U[User WAV Upload] --> FE[Next.js Dashboard\naudio-cnn/src/app/page.tsx]
  FE -->|Base64 JSON POST| API[Modal FastAPI Endpoint\nAudioClassifier.inference]
  API --> PRE[Audio Preprocessing\nDecode -> Mono -> 22050 Hz -> Mel + dB]
  PRE --> MODEL[AudioCNN\nResNet-style residual backbone]
  MODEL --> TOP3[Top-3 class predictions]
  MODEL --> FMAPS[Intermediate feature maps]
  PRE --> SPEC[Input spectrogram]
  API --> RESP[JSON response payload]
  RESP --> FE
  FE --> UI1[Confidence bars]
  FE --> UI2[Spectrogram heatmap]
  FE --> UI3[Waveform plot]
  FE --> UI4[Layer and block feature maps]

  subgraph ModalTraining[Modal Training App]
    TD[ESC-50 dataset]
    TT[Augmentation\nMixup + Freq/Time masking]
    TL[Training loop\nAdamW + OneCycleLR]
    TS[Best checkpoint\n/models/best_model.pth]
    TD --> TT --> TL --> TS
  end

  TS -. model weights .-> MODEL
```

### 2) Inference sequence diagram

```mermaid
sequenceDiagram
  autonumber
  participant User as Browser User
  participant FE as Next.js Frontend
  participant Modal as Modal Endpoint
  participant Proc as AudioProcessor
  participant Net as AudioCNN

  User->>FE: Select WAV file
  FE->>FE: Read file as ArrayBuffer
  FE->>FE: Base64 encode
  FE->>Modal: POST { audio_data }
  Modal->>Modal: Pydantic validation
  Modal->>Modal: base64 decode + soundfile read
  Modal->>Proc: mono + resample 22050 + MelSpectrogram + dB
  Proc-->>Modal: spectrogram tensor
  Modal->>Net: forward(return_feature_maps=True)
  Net-->>Modal: logits + feature maps
  Modal->>Modal: softmax + top3 + map aggregation
  Modal-->>FE: predictions + waveform + spectrogram + feature maps
  FE-->>User: Render dashboard cards and visualizations
```

### 3) Training pipeline diagram

```mermaid
flowchart TD
  A[Modal train function starts] --> B[Prepare ESC-50 data in image]
  B --> C[Build train and val datasets]
  C --> D[Audio load with soundfile]
  D --> E[Mono conversion + resample 22050]
  E --> F[MelSpectrogram + dB]
  F --> G[Train augmentation\nFreqMasking + TimeMasking]
  G --> H[Forward pass through AudioCNN]
  H --> I[Mixup branch or standard CE loss]
  I --> J[Backward + AdamW step]
  J --> K[OneCycleLR step]
  K --> L[Validation pass]
  L --> M[TensorBoard logging]
  M --> N{Best accuracy?}
  N -- yes --> O[Save /models/best_model.pth]
  N -- no --> P[Next epoch]
  O --> P
```

### 4) Deployment topology (dev vs production)

```mermaid
flowchart LR
  subgraph LocalMachine[Developer machine]
    FE[Next.js app\nnpm run dev]
    CLI[Modal CLI]
  end

  subgraph ModalCloud[Modal cloud]
    DEVURL[Dev endpoint\nmodal serve main.py]
    PRODURL[Deployed endpoint\nmodal deploy main.py]
    INFER[AudioClassifier.inference\nA10G + FastAPI endpoint]
    VOL[(esc-model volume)]
    INFER --> VOL
    DEVURL --> INFER
    PRODURL --> INFER
  end

  FE -->|POST audio_data| DEVURL
  FE -. switch frontend URL .-> PRODURL
  CLI -->|serve| DEVURL
  CLI -->|deploy| PRODURL
```

### 5) Tensor-shape flow through model

```mermaid
flowchart LR
  I[Input waveform]
  I --> M[MelSpectrogram + dB]
  M --> X0[Tensor: Bx1x128xT]
  X0 --> S[Stem conv7x7 + maxpool]
  S --> X1[Feature map]
  X1 --> L1[layer1 residual blocks]
  L1 --> L2[layer2 residual blocks]
  L2 --> L3[layer3 residual blocks]
  L3 --> L4[layer4 residual blocks]
  L4 --> GAP[AdaptiveAvgPool 1x1]
  GAP --> FLAT[Flatten Bx512]
  FLAT --> DO[Dropout]
  DO --> FC[Fully connected]
  FC --> O[Logits Bx50]
```

## Deep Learning Model Architecture

### Core model
Defined in `model.py`:
- `ResidualBlock`
  - Conv(3x3) -> BN -> ReLU -> Conv(3x3) -> BN
  - Residual shortcut path (identity or 1x1 projection when shape changes)
  - Post-add ReLU
- `AudioCNN`
  - Stem: `Conv2d(1->64, 7x7, stride=2) + BN + ReLU + MaxPool`
  - Stages (ResNet-34 style depth):
    - `layer1`: 3 blocks at 64 channels
    - `layer2`: 4 blocks at 128 channels (first block downsampling)
    - `layer3`: 6 blocks at 256 channels (first block downsampling)
    - `layer4`: 3 blocks at 512 channels (first block downsampling)
  - Head: AdaptiveAvgPool -> Dropout(0.5) -> Linear(512 -> num_classes)

### Explainability path
`AudioCNN.forward(x, return_feature_maps=True)` returns:
- logits
- intermediate feature maps from stem, stage outputs, and per-block conv/relu snapshots

Those maps power the frontend visualizations.

## Training System (`train.py`)

### Modal app and resources
- Modal app name: `cnntrainaudio`
- Image setup:
  - pip install from `requirements.txt`
  - apt packages: `wget`, `unzip`, `ffmpeg`, `libsndfile1`
  - Downloads ESC-50 zip and places dataset under `/opt/esc50-data`
- Volumes:
  - `esc50-data` for dataset persistence
  - `esc-model` for model checkpoints and TensorBoard logs
- Training function config:
  - GPU: `A10G`
  - Timeout: 3 hours

### Dataset and split logic
`ESC50Dataset`:
- Reads metadata CSV
- Training split: folds not equal to 5
- Validation split: fold equals 5
- Builds `class_to_idx` mapping from sorted category names

### Audio preprocessing in training
- Load with `soundfile` (`float32`, 2D)
- Convert to torch tensor and transpose to `[channels, samples]`
- Convert multi-channel to mono by channel mean
- Resample to `22050` Hz using `torchaudio.functional.resample`
- Transform chain:
  - `MelSpectrogram(sample_rate=22050, n_fft=1024, hop=512, n_mels=128, f_max=11025)`
  - `AmplitudeToDB`
- Train-only augmentation:
  - `FrequencyMasking(freq_mask_param=30)`
  - `TimeMasking(time_mask_param=80)`

### Optimization strategy
- Epochs: `100`
- Batch size: `32`
- Loss: `CrossEntropyLoss(label_smoothing=0.1)`
- Optimizer: `AdamW(lr=5e-4, weight_decay=0.01)`
- Scheduler: `OneCycleLR(max_lr=0.002, pct_start=0.1)`
- Mixup:
  - Beta(alpha=0.2, alpha=0.2)
  - Applied with probability around 30 percent (`np.random.random() > 0.7`)

### Metrics and artifacts
- Tracks train loss, val loss, val accuracy
- Logs to TensorBoard (`SummaryWriter`)
- Saves best checkpoint to `/models/best_model.pth` with:
  - `model_state_dict`
  - `accuracy`
  - `epoch`
  - `classes`

## Inference System (`main.py`)

### Modal app and endpoint
- Modal app name: `audio-cnn-inference`
- Inference class: `AudioClassifier`
- Decorators:
  - `@app.cls(..., gpu="A10G", volumes={"/models": model_volume})`
  - `@modal.fastapi_endpoint(method="POST")`

### Cold-start initialization (`@modal.enter`)
- Selects CUDA if available
- Loads checkpoint from `/models/best_model.pth`
- Restores class list from checkpoint
- Builds model and puts it in eval mode

### Request contract
Pydantic model:
- `InferenceRequest`
  - `audio_data: str` (base64 WAV bytes)

### Inference preprocessing
- Base64 decode
- Read WAV bytes with `soundfile`
- Downmix to mono if needed
- Resample to `22050` Hz with `librosa.resample`
- Convert to Mel Spectrogram + dB in `AudioProcessor`

### Response payload
Returns JSON containing:
- `predictions`: top-3 class probabilities
- `visualization`: aggregated feature maps
  - each tensor `[B,C,H,W]` is reduced by channel mean -> `[H,W]`
- `input_spectrogram`: model input spectrogram values
- `waveform`: downsampled waveform points, sample rate, duration

### Local entrypoint behavior
`@app.local_entrypoint()` in `main.py`:
- Reads local file `1.wav`
- Encodes and posts to own inference URL
- Prints waveform preview and top predictions

This is useful as a smoke test but depends on `1.wav` existing in project root.

## Frontend Dashboard (`audio-cnn`)

### Stack
- Next.js 15 (App Router, Turbopack)
- React 19
- TypeScript (strict)
- Tailwind CSS v4
- shadcn-style component primitives

### Main UI flow (`src/app/page.tsx`)
1. User selects a WAV file
2. Browser reads file into ArrayBuffer
3. Data is base64-encoded in the browser
4. `fetch` POST to inference endpoint
5. UI renders:
   - Top-3 predictions with confidence bars
   - Input spectrogram heatmap
   - Waveform chart
   - Layer-level and internal feature maps

### Visualization components
- `FeatureMap.tsx`
  - SVG rect grid rendering for 2D map values
  - color mapping from `src/lib/colors.ts`
- `Waveform.tsx`
  - Generates SVG line path from waveform samples
- `ColorScale.tsx`
  - Gradient legend used under heatmaps

### Styling system
- `src/styles/globals.css`
  - Tailwind v4 imports
  - CSS variable-driven design tokens
  - light/dark palette definitions

## API Input/Output Example

### Request
```json
{
  "audio_data": "<base64-encoded-wav>"
}
```

### Response (shape)
```json
{
  "predictions": [
    { "class": "dog", "confidence": 0.23 },
    { "class": "cow", "confidence": 0.09 },
    { "class": "snoring", "confidence": 0.06 }
  ],
  "visualization": {
    "conv1": { "shape": [H, W], "values": [[...], ...] },
    "layer1": { "shape": [H, W], "values": [[...], ...] }
  },
  "input_spectrogram": {
    "shape": [128, T],
    "values": [[...], ...]
  },
  "waveform": {
    "values": [...],
    "sample_rate": 22050,
    "duration": 2.71
  }
}
```

## API Status and Smoke Tests

### Common HTTP statuses you may see

- `200`: Success, response contains predictions and visualization payload.
- `400`: Bad payload shape (for example invalid or missing `audio_data`).
- `422`: Validation failure (FastAPI/Pydantic schema mismatch).
- `500`: Server-side runtime failure during preprocessing or model forward.
- `502/503`: Upstream availability issue (usually transient when using proxy layers).

### Endpoint smoke test with curl

This checks endpoint liveness and schema validation:

```bash
curl -s -o /dev/null -w "%{http_code}\n" \
  -X POST "<YOUR_MODAL_ENDPOINT>" \
  -H "Content-Type: application/json" \
  -d '{}'
```

Expected for empty body is usually `422`, which confirms endpoint is reachable.

### Full request smoke test from local WAV

```bash
python - <<'PY'
import base64, json, requests
from pathlib import Path

endpoint = "<YOUR_MODAL_ENDPOINT>"
wav_path = Path("1.wav")
payload = {"audio_data": base64.b64encode(wav_path.read_bytes()).decode("utf-8")}

r = requests.post(endpoint, json=payload, timeout=60)
print(r.status_code)
print(json.dumps(r.json(), indent=2)[:2000])
PY
```

## Runbook

## 1) Prerequisites
- Python 3.12+
- Node.js 20+
- npm 10+
- Modal account + CLI auth

## 2) Python setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3) Frontend setup
```bash
npm --prefix audio-cnn install
```

## 4) Train model on Modal
```bash
source .venv/bin/activate
modal run train.py
```

## 5) Start inference endpoint (dev)
```bash
source .venv/bin/activate
modal serve main.py
```
Copy the endpoint printed in terminal and make sure `audio-cnn/src/app/page.tsx` points to it in the `fetch` call.

## 6) Start frontend
From project root:
```bash
npm run dev
```
This delegates to `audio-cnn` via root `package.json` scripts.

## 7) Optional local smoke test for inference
```bash
source .venv/bin/activate
modal run main.py
```
This executes local entrypoint and sends `1.wav` to the live inference URL.

## 8) TensorBoard logs
Training writes logs under Modal model volume path `/models/tensorboard_logs/...`.
If logs are available locally under `tensorboard_logs/`, run:
```bash
tensorboard --logdir tensorboard_logs
```

## Command Cheat Sheet

| Goal | Command |
|---|---|
| Start frontend from root | `npm run dev` |
| Build frontend | `npm run build` |
| Frontend lint + typecheck | `npm --prefix audio-cnn run check` |
| Train on Modal | `source .venv/bin/activate && modal run train.py` |
| Serve inference (dev URL) | `source .venv/bin/activate && modal serve main.py` |
| Deploy inference (stable URL) | `source .venv/bin/activate && modal deploy main.py` |
| Local inference smoke test | `source .venv/bin/activate && modal run main.py` |
| Verify port in use | `lsof -nP -iTCP:3000 -sTCP:LISTEN` |
| Stop Next.js quickly | `pkill -f "next dev"` |
| Stop Modal serve quickly | `pkill -f "modal serve main.py"` |

## Troubleshooting Matrix

| Symptom | Most likely cause | Fix |
|---|---|---|
| `API error Not Found` in UI | Frontend points to wrong/stale endpoint URL | Update endpoint in `audio-cnn/src/app/page.tsx` and keep `modal serve` running |
| Upload works, but predictions look off | Training/inference preprocessing mismatch | Ensure both resample to 22050 and Mel params match |
| `TorchCodec`/audio loader issues | Backend image/runtime dependency mismatch | Use soundfile-based loading path as in current code |
| `modal run main.py` fails on file read | Local sample WAV missing | Ensure `1.wav` exists or update local entrypoint |
| Frontend `npm run dev` missing script at root | Running at root without root script shim | Keep root `package.json` scripts delegating to `audio-cnn` |
| Next.js root warning with multiple lockfiles | Turbopack root inference | Keep `turbopack.root` set in `audio-cnn/next.config.js` |

## Operational Notes and Gotchas

- Sample-rate consistency is critical:
  - Training and inference are both set to 22050 Hz.
  - If they diverge, predictions degrade significantly.
- Endpoint URL in frontend is currently hardcoded in `audio-cnn/src/app/page.tsx`.
  - If `modal serve` restarts with a new URL, update that file.
  - For stable URL, use `modal deploy main.py` and switch frontend to deployed URL.
- `modal run main.py` and `modal serve main.py` are different:
  - `run`: executes local entrypoint once
  - `serve`: keeps web endpoint live and watches code
- Local smoke test depends on `1.wav` existing in project root.

## Current Implementation Quality Notes

What is production-ready in this repo:
- End-to-end train -> save checkpoint -> serve inference -> visualize internals
- Strict TypeScript frontend checks and linting
- Reproducible Modal image definitions for train/inference

What is still tightly coupled / dev-oriented:
- Frontend endpoint URL is not env-driven yet
- Inference class currently always requests GPU (higher cold start/cost)
- Local entrypoint is tied to one sample file

## Production Hardening Checklist

- Move frontend endpoint to env-driven config instead of hardcoded URL.
- Add authentication for inference endpoint.
- Add request size limits and timeout policy.
- Add structured logging and request correlation IDs.
- Add monitoring for p95 latency and error rate.
- Add model version metadata in API response.
- Add integration tests for upload -> inference -> render path.
- Add regression tests for preprocessing parity (train vs inference).
- Add fallback/circuit-breaker behavior for endpoint outages.

## FAQ

### Why can a dog bark clip still show a different top class?

Low confidence predictions indicate uncertainty. Environmental sounds can be noisy, clipped, or mixed with other events, and ESC-50 style labels are coarse classes.

### Should I use `modal run` or `modal serve` during UI testing?

Use `modal serve main.py` for UI testing because it keeps the endpoint live while you upload files. `modal run main.py` is a one-shot local entrypoint execution.

### What is the safest way to get a stable endpoint URL?

Use `modal deploy main.py` and point frontend fetch to the deployed URL rather than the dev serve URL.

### Where are classes stored for inference?

Class names are loaded from checkpoint metadata (`classes`) in `/models/best_model.pth` during `@modal.enter`.

## Suggested Next Improvements

- Move inference endpoint URL to env var (for local/dev/prod switch)
- Add request timeout + retry logic in frontend fetch
- Add model version metadata to response for observability
- Add top-1/ top-5 validation summary export after training
- Add API authentication/rate limits for deployed endpoint
- Add tests for preprocessing parity between `train.py` and `main.py`

## Additional Docs

- Frontend-focused README: `audio-cnn/README.md`
