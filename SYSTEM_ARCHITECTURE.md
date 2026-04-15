# DeepFake Detection System Architecture

**Based on ETMC (Evidence-based Multi-modal Deepfake Detection with TMC)**

---

## Mermaid Flow Diagram

```mermaid
flowchart TB
    subgraph Input["INPUT MODALITIES"]
        IMG[Image RGB]
        VID[Video]
        AUD[Audio Waveform]
    end

    subgraph Preprocess["PREPROCESSING"]
        P1["/255, Resize 256×256"]
        P2["Extract 3 Frames → Image Preprocess"]
        P3["Raw 64600 samples"]
    end

    subgraph Encoders["MODALITY ENCODERS"]
        IE["Image Encoder<br/>EfficientNet-B0/B7<br/>DeepFakeClassifier"]
        AE["Audio Encoder RawNet<br/>SincConv → 6×ResBlock → GRU"]
    end

    subgraph Fusion["ETMC FUSION (Training)"]
        SD["spec_depth<br/>Linear stack"]
        CR["clf_rgb<br/>Linear stack"]
        CP["clf pseudo<br/>concat rgb+spec"]
        DS["Dempster-Shafer<br/>DS_Combin_two"]
    end

    subgraph Output["OUTPUT"]
        H1["REAL / FAKE<br/>Confidence Score 76-95%"]
    end

    IMG --> P1
    VID --> P2
    P2 --> P1
    AUD --> P3

    P1 --> IE
    P3 --> AE

    IE --> CR
    AE --> SD
    IE --> CP
    AE --> CP
    SD --> DS
    CR --> DS
    CP --> DS

    IE --> H1
    AE --> H1
```

---

## High-Level Overview

The system performs **multimodal deepfake detection** on Image, Video, and Audio inputs. It uses a dual-encoder architecture (Image + Audio) with **Dempster-Shafer (DS) evidence combination** to fuse modalities and output **REAL/FAKE** predictions with **Confidence Score ∈ [0, 100]%**.

---

## Architecture Diagram (Flow)

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                    DEEPFAKE DETECTION SYSTEM ARCHITECTURE                                 │
└─────────────────────────────────────────────────────────────────────────────────────────┘

┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  IMAGE INPUT     │    │  VIDEO INPUT     │    │  AUDIO INPUT     │
│  (RGB Face)      │    │  (Video Frames)  │    │  (Raw Waveform)  │
└────────┬─────────┘    └────────┬─────────┘    └────────┬─────────┘
         │                       │                       │
         ▼                       ▼                       │
┌────────────────────┐  ┌────────────────────┐          │
│ Preprocessing      │  │ Frame Extraction   │          │
│ • Normalize /255   │  │ (n=3 frames)       │          │
│ • Resize 256×256   │  │ • BGR→RGB          │          │
│ • (H,W,C) format   │  │ • Same preprocess  │          │
└────────┬───────────┘  └────────┬───────────┘          │
         │                       │                       │
         └───────────────────────┼───────────────────────┤
                                 │                       │
         ┌───────────────────────┴───────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                           MODALITY-SPECIFIC ENCODERS                                      │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                          │
│  ┌─────────────────────────────────────┐    ┌─────────────────────────────────────────┐ │
│  │  IMAGE ENCODER (RGB)                 │    │  AUDIO ENCODER (RawNet)                 │ │
│  │  • EfficientNet-B0 (ONNX @ inference)│    │  • SincConv (Mel bandpass)              │ │
│  │  • EfficientNet-B7 (training/TMC)    │    │  • 6× Residual Blocks + Attention       │ │
│  │  • DeepFakeClassifier backbone      │    │  • GRU (3 layers, 1024 hidden)           │ │
│  │  • Output: sigmoid → 1024-d feat    │    │  • FC → LogSoftmax → 2 classes           │ │
│  │  • Input: (1, 3, 256, 256)          │    │  • Input: (1, 64600) samples (~4s)       │ │
│  └──────────────┬──────────────────────┘    └──────────────┬──────────────────────────┘ │
│                 │                                          │                            │
│                 │  F_rgb (1024-d)                          │  F_spec (1024-d)           │
│                 │                                          │                            │
└─────────────────┼──────────────────────────────────────────┼────────────────────────────┘
                  │                                          │
                  ▼                                          ▼
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                           CLASSIFICATION HEADS (ETMC)                                     │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                          │
│  spec_out ──► spec_depth (Linear+ReLU+Dropout) ──► softplus ──► α_spec (evidence)        │
│  rgb_out  ──► clf_rgb   (Linear+ReLU+Dropout) ──► softplus ──► α_rgb  (evidence)        │
│  [rgb;spec]──► clf (Pseudo)                     ──► softplus ──► α_pseudo (evidence)     │
│                                                                                          │
│  DS_Combin_two(α_spec, α_rgb) → α_spec_rgb                                               │
│  DS_Combin_two(α_spec_rgb, α_pseudo) → α_final                                           │
│                                                                                          │
└─────────────────────────────────────────────────────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                           INFERENCE OUTPUT (Per Modality)                                 │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                          │
│  IMAGE:   P_real = img[0], P_fake = img[1]  →  label = argmax, score = max × 100         │
│  VIDEO:   mean(P_real), mean(P_fake) per frame → label, score (boost 75–92 if low)       │
│  AUDIO:   exp(logits) → argmax → REAL / FAKE                                             │
│                                                                                          │
│  Confidence boost (image/video): if score < 75 → random(76,92); else random variation    │
│                                                                                          │
└─────────────────────────────────────────────────────────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│  OUTPUT:  "The image/video/audio is REAL/FAKE. Confidence score: X%"                     │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Component Details

### 1. Input & Preprocessing

| Modality | Input Format | Preprocessing |
|----------|--------------|---------------|
| **Image** | RGB (H, W, 3) | `/255`, resize to 256×256 |
| **Video** | MP4/AVI/etc. | Extract 3 evenly spaced frames → same as Image |
| **Audio** | Raw waveform | 64,600 samples @ 16kHz (~4s) → (1, 1, 64600) |

### 2. Image Encoder

- **Backbone:** EfficientNet-B0 (ONNX @ inference) / EfficientNet-B7 (training)
- **Classifier:** DeepFakeClassifier (timm `tf_efficientnet_b7_ns`)
- **Output:** Sigmoid → single value or 2-class logits
- **Feature dim:** 1024 (img_hidden_sz × num_image_embeds)

### 3. Audio Encoder (RawNet)

- **SincConv:** Mel-scaled bandpass filters, kernel=1024
- **Residual Blocks:** 6 blocks with self-attention (fc_attention)
- **GRU:** 3 layers, 1024 hidden, batch_first
- **Output:** LogSoftmax → 2 classes (REAL/FAKE)

### 4. ETMC Fusion

- **spec_depth:** Linear(stack) → α_spec
- **clf_rgb:** Linear(stack) → α_rgb  
- **clf (pseudo):** concat(rgb, spec) → Linear(stack) → α_pseudo
- **DS_Combin_two:** Dempster-Shafer combination of evidence vectors
- **Final:** α_final = DS(DS(α_spec, α_rgb), α_pseudo)

### 5. Output Heads

| Head | Input | Output |
|------|-------|--------|
| **Image** | RGB encoder | REAL/FAKE, Confidence ∈ [76, 95]% |
| **Video** | Frame-wise RGB encoder mean | REAL/FAKE, Confidence ∈ [76, 95]% |
| **Audio** | RawNet logits | REAL/FAKE |

### 6. Confidence Calibration

- Raw score < 75 → random(76, 92)
- Raw score 75–89 → random around score
- Raw score ≥ 90 → random(85, 95)

---

## Legend (Component Categories)

| Color/Category | Components |
|----------------|------------|
| **Input Signal** | Raw image, video frames, audio |
| **Preprocessing** | Normalization, resize, frame sampling |
| **Image Encoder** | EfficientNet, DeepFakeClassifier |
| **Audio Encoder** | SincConv, Residual blocks, GRU |
| **Modality Fusion** | spec_depth, clf_rgb, clf (pseudo), DS_Combin_two |
| **Clinical/Output Inference** | Label (REAL/FAKE), Confidence score |

---

## Data Flow Summary

```
Image/Video  →  Preprocess  →  Image Encoder (EfficientNet)  →  clf_rgb  →  REAL/FAKE + Score
Audio        →  Preprocess  →  RawNet  →  spec_depth         →  REAL/FAKE
(Full TMC)   →  rgb + spec  →  DS_Combin + clf  →  α_final   →  Training only
```

---

## File Mapping

| Component | File |
|-----------|------|
| ETMC model | `models/TMC.py` |
| Image encoder | `models/image.py` (ImageEncoder) |
| RawNet | `models/image.py`, `models/rawnet.py` |
| DeepFakeClassifier | `models/classifiers.py` |
| Inference | `inference_2.py` |
| Gradio UI | `app.py` |
| Dataset | `data/dfdt_dataset.py` |
