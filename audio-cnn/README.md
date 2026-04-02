# audio-cnn Frontend

This folder contains the interactive dashboard for the CNN audio classifier.

It is responsible for:
- uploading a WAV file from the browser
- calling the inference endpoint with base64 audio payload
- rendering model predictions
- visualizing waveform, input spectrogram, and internal CNN feature maps

## Table of Contents

- Stack
- Frontend Architecture
- Folder Map
- Important Runtime Behavior
- Endpoint Switching Commands
- API Contract Expected by Frontend
- Development Commands
- Troubleshooting
- Frontend Hardening Checklist
- Related Documentation

## Stack

- Next.js 15 App Router
- React 19 + TypeScript (strict)
- Tailwind CSS v4
- shadcn-style UI primitives (`badge`, `button`, `card`, `progress`)

## Frontend Architecture

### 1) Component and data-flow diagram

```mermaid
flowchart TD
  U["User"] --> P["page.tsx"];
  P --> F["File input WAV"];
  F --> R["FileReader to ArrayBuffer"];
  R --> B64["Base64 encode"];
  B64 --> API["POST inference endpoint"];
  API --> RES["JSON response"];
  RES --> S1["Top predictions card"];
  RES --> S2["Input spectrogram card"];
  RES --> S3["Waveform card"];
  RES --> S4["Feature-map grid card"];
  S1 --> PR["Progress bars and confidence badges"];
  S2 --> FM["FeatureMap component"];
  S3 --> WF["Waveform component"];
  S4 --> FM2["FeatureMap internal layers"];
```

### 2) Upload and render sequence

```mermaid
sequenceDiagram
  autonumber
  participant User as User
  participant UI as page.tsx
  participant Reader as FileReader
  participant API as Modal endpoint
  participant Viz as React components

  User->>UI: Select WAV file
  UI->>Reader: readAsArrayBuffer(file)
  Reader-->>UI: ArrayBuffer
  UI->>UI: Convert to base64
  UI->>API: POST audio_data payload
  API-->>UI: Predictions plus visualization plus waveform
  UI->>Viz: setVizData(response)
  Viz-->>User: Render predictions and charts
```

### 3) Deployment topology (local dev and deployed)

```mermaid
flowchart LR
  SUB["Browser user"] --> FE["Next.js frontend (npm run dev)"];

  subgraph LocalMachine["Developer machine"]
    FE
    CLI["Modal CLI"]
  end

  subgraph ModalCloud["Modal cloud"]
    DEVURL["Dev endpoint (modal serve main.py)"]
    PRODURL["Deployed endpoint (modal deploy main.py)"]
    INFER["AudioClassifier.inference"]
    DEVURL --> INFER
    PRODURL --> INFER
  end

  FE -->|POST audio_data| DEVURL;
  FE -. switch to stable URL .-> PRODURL;
  CLI -->|serve| DEVURL;
  CLI -->|deploy| PRODURL;
```

## Folder Map

```text
audio-cnn/
├── src/app/layout.tsx          # App shell, metadata, fonts
├── src/app/page.tsx            # Main dashboard logic and fetch call
├── src/components/ColorScale.tsx
├── src/components/FeatureMap.tsx
├── src/components/Waveform.tsx
├── src/components/ui/*         # Reusable UI building blocks
├── src/lib/colors.ts           # Heatmap color conversion
├── src/lib/utils.ts            # Tailwind class merging helper
├── src/styles/globals.css      # Theme tokens + global styles
├── src/env.js                  # Environment schema scaffold
└── next.config.js              # Turbopack root config
```

## Important Runtime Behavior

- The dashboard currently calls a hardcoded Modal endpoint URL from `src/app/page.tsx`.
- If you restart `modal serve`, that URL may change and uploads will fail until updated.
- For a stable URL, use `modal deploy` and set that deployed endpoint in `page.tsx`.

## Endpoint Switching Commands

### Dev flow (ephemeral URL)

```bash
source .venv/bin/activate
modal serve main.py
```

Copy printed `*.modal.run` URL and update the fetch URL in `src/app/page.tsx`.

### Production-like flow (stable URL)

```bash
source .venv/bin/activate
modal deploy main.py
```

Use the deployed endpoint URL in `src/app/page.tsx`.

### Frontend restart after URL change

```bash
npm run dev
```

## API Contract Expected by Frontend

The response is expected to include:
- `predictions`: array of `{ class, confidence }`
- `input_spectrogram`: `{ shape, values }`
- `visualization`: feature-map dictionary by layer name
- `waveform`: `{ values, sample_rate, duration }`

Typical response statuses:
- `200`: inference and visualization payload returned
- `404`: URL/path mismatch (usually stale endpoint URL)
- `422`: invalid request shape
- `500`: backend runtime failure

## Development Commands

From repository root:

```bash
npm run dev
```

From this folder directly:

```bash
npm install
npm run dev
```

Quality checks:

```bash
npm run check
npm run lint
npm run typecheck
```

Production preview:

```bash
npm run build
npm run start
```

## Troubleshooting

### 404 on upload

Usually means the endpoint URL in `src/app/page.tsx` is wrong or no longer active.

### API error Not Found

Most likely causes:
- Modal server is not running (`modal serve main.py`)
- frontend is still pointed at an old `*.modal.run` URL

### Predictions seem wrong

Check backend preprocessing parity with training:
- resample target should be `22050`
- Mel transform params must match training

### Quick troubleshooting matrix

| Symptom | Likely cause | Fast fix |
|---|---|---|
| Upload shows `API error Not Found` | Stale or invalid endpoint URL | Replace fetch URL in `src/app/page.tsx` with current serve/deploy URL |
| Upload hangs too long | Modal cold start on GPU | Retry after warm-up; prefer deployed endpoint for stable usage |
| UI builds but upload fails | Modal endpoint not running | Start with `modal serve main.py` |
| Charts look blank | Missing visualization fields in response | Inspect API response JSON in browser network tab |

## Frontend Hardening Checklist

- Move endpoint URL to environment variable rather than hardcoded fetch URL.
- Add request timeout and user-facing retry action.
- Add loading skeletons for feature-map cards.
- Add stricter runtime validation of API payload shape.
- Add e2e test for upload and visualization render.
- Add error boundary around visualization components.

## Related Documentation

For full system architecture (training + inference + frontend), see the root `README.md`.
