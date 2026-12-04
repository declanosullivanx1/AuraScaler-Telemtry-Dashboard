# AuraScaler Pipeline Telemetry Dashboard

[![Engine](https://img.shields.io/badge/Engine-Python%203.11+-blue.svg)](#)
[![IPC](https://img.shields.io/badge/IPC-POSIX%20SharedMemory-orange.svg)](#)
[![RealTime](https://img.shields.io/badge/Latency-E2E%20%3C%2020ms-brightgreen.svg)](#)
[![DSP](https://img.shields.io/badge/DSP-NumPy%20%7C%20SciPy%20%7C%20Torch-yellowgreen.svg)](#)

| Attribute | Specification |
| :--- | :--- |
| **Semantic Version** | `v0.4.0-alpha.3` |
| **System UUIDv7** | `019ae60b-6fd0-7c28-98e3-4c919a2bfa12` |
| **Document Timestamp** | `2026-12-04T19:22:00Z` |
| **Target Runtime** | Python 3.11+ / Linux (x86_64, ARM64) / POSIX SHM |

---

## 1. Overview & Summary

**AuraScaler Pipeline Telemetry Dashboard** is an observability and diagnostics subsystem designed for the AuraScaler real-time audio pipeline. The engine processes live microphone inputs across four discrete stages: an input conditioner (AGC and bandpass filters), one of 5 to 10 user-selectable startup processing modes (multi-path spatializers, phase aligners, or granular synthesis networks scaling up to 10,000 virtual paths), a filter tier supporting Uniform Partitioned Overlap-Save (UPOLS) FIR convolution up to 5,000,000 taps, and an output protection stage.

The telemetry subsystem uses a decoupled, zero-copy architecture via POSIX shared memory to extract acoustic indicators without interrupting real-time audio callbacks or contending with Python’s Global Interpreter Lock (GIL). Metrics are displayed live and rolled up across 1-hour, 24-hour, and 7-day windows using ITU-R BS.1770-4 energetic power integration. A built-in inference layer continuously evaluates active processing modules to detect acoustic degradation, filter compute-to-attenuation efficiency, and auxiliary module anomalies.

---

## 2. System Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│ PROCESS 1: REAL-TIME AUDIO LOOP (sounddevice / PyAudio / PortAudio)    │
│                                                                        │
│  [Mic In] ──▶ [Stage 1: Input] ──▶ [Stage 2: Mode] ──▶ [Stage 3: FIR]  │
│                     │                    │                   │         │
│                     ▼                    ▼                   ▼         │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │ Lockless SPSC Ring Buffers (multiprocessing.shared_memory)        │  │
│  └───────────────────────────────────┬──────────────────────────────┘  │
│                                      │                                 │
│  [Stage 4: Output] ◀─────────────────┘                                 │
│         │                                                              │
│         ▼                                                              │
│   [Speaker Out]                                                        │
└──────────────────────────────────────┬─────────────────────────────────┘
                                       │ Non-blocking Atomic Push
                                       ▼
┌────────────────────────────────────────────────────────────────────────┐
│ PROCESS 2: ASYNC TELEMETRY WORKER (10 Hz Tick)                         │
│                                                                        │
│  • Silero VAD + Martin Minimum Statistics Noise Tracker (Blind SNR)    │
│  • 16-Centroid Cross-Spectral Density Matrix (Phase Coherence)         │
│  • Polyphase 4x Oversampling Filter (True Peak / ISP Detection)        │
│  • Kernel Analysis: Pre-Transient Energy Smearing Ratio (ESR)         │
│  • Efficacy & Controversy Decision Rules Engine                        │
└──────────────────────────────────────┬─────────────────────────────────┘
                                       │ IPC / SQLite Rollups
                                       ▼
┌────────────────────────────────────────────────────────────────────────┐
│ PROCESS 3: API & UI SERVER (FastAPI + WebSockets)                      │
│                                                                        │
│  • Pushes 10 Hz JSON telemetry state over WebSockets                   │
│  • Renders Stage-Wise Metrics Table (Live, 1h, 24h, 7d)                │
│  • Renders Actionable Diagnostic Cards (Mode, Filters, AGC, Bandpass)  │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Mathematical Specifications

| Metric | Domain | Mathematical Formulation | Standard / Algorithm |
| :--- | :--- | :--- | :--- |
| **Energetic Loudness** | Temporal Rollup | $\text{LUFS} = -0.691 + 10 \log_{10} \left( \frac{1}{N} \sum_{i=1}^N 10^{\frac{\text{LUFS}_i + 0.691}{10}} \right)$ | ITU-R BS.1770-4 (Gated $<-70\text{ LUFS}$) |
| **True Peak (ISP)** | Output Stage | $\text{TruePeak (dBFS)} = 20 \log_{10} \left( \max \left| x_{\text{oversampled}}[n] \right| \right)$ | 4x Polyphase FIR Interpolation |
| **Blind Speech SNR** | Input Stage | $\text{SNR} = 10 \log_{10} \left( \frac{\sigma_{\text{active speech}}^2}{\hat{\sigma}_{\text{noise}}^2} \right)$ | Silero VAD + Martin Minimum Statistics |
| **Energy Smearing Ratio** | Filter Tier | $\text{ESR} = \frac{\int_{0}^{t_{\text{peak}} - \tau} |h(t)|^2 \, dt}{\int_{0}^{T_{\text{IR}}} |h(t)|^2 \, dt} \quad (\tau = 0.5\text{ ms})$ | Pre-Transient Energy vs. Total IR Energy |
| **Centroid Phase Coherence**| Mode Stage | $\Phi = \frac{1}{\binom{K}{2}} \sum_{j=1}^{K-1} \sum_{k=j+1}^{K} \frac{\left|\mathbb{E}[S_j(f) S_k^*(f)]\right|}{\sqrt{\mathbb{E}[|S_j(f)|^2] \, \mathbb{E}[|S_k(f)|^2]}}$ | $K=16$ Downsampled Spatial Centroids |

---

## 4. Stage-Wise Telemetry Interface

The dashboard displays live and historically integrated metrics across the signal path:

| Stage & Parameter | Live (1s) | Last 1h (P95) | Last 24h | Last 7d | Diagnostic Status | Automated System Trigger |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1: Input (+ AGC, Bandpass)** | | | | | | |
| • True Peak (4x ISP) | -3.2 dBFS | -1.1 dBFS | -0.2 dBFS | 0.0 dBFS | 🟡 Headroom Margin Low | Alert: Preamp gain trim down $2.0\text{ dB}$. |
| • Integrated Loudness | -24.1 LUFS | -23.8 LUFS | -24.5 LUFS | -25.0 LUFS | 🟢 Target Matched | Target: $-24.0\text{ LUFS} \pm 2\text{ dB}$. |
| • Blind Speech SNR | 41.5 dB | 39.8 dB | 37.2 dB | 38.0 dB | 🟢 Signal Clean | SNR $< 15.0\text{ dB} \rightarrow$ Flag ambient room noise. |
| • Ambient Noise Floor | -65.6 dBFS | -63.6 dBFS | -61.7 dBFS | -63.0 dBFS | 🟢 Floor Nominal | Noise floor elevation triggers recalibration. |
| **Stage 2: Active Mode (1 of 10)** | | | | | | |
| • Centroid Phase Coherence | 0.79 | 0.76 | 0.73 | 0.75 | 🟢 Phase Aligned | Coherence $< 0.30 \rightarrow$ Comb-filter alert. |
| • Wideband Gain Delta | +0.4 dB | +0.7 dB | +0.2 dB | +0.3 dB | 🟢 Balanced | Loss $> -3.0\text{ dB} \rightarrow$ Phase cancellation warning. |
| • Spectral Variance Shift | +1.1 dB | +1.3 dB | +1.0 dB | +1.1 dB | 🟢 Flat | Variance $> \pm 4.0\text{ dB} \rightarrow$ Coloration flag. |
| **Stage 3: Filter Tier ($\le$ 5M Taps)** | | | | | | |
| • Stopband Attenuation | -86.4 dB | -86.0 dB | -84.0 dB | -85.1 dB | 🟢 Spec Compliant | Rejection $< -60\text{ dB} \rightarrow$ Inadequate order. |
| • Energy Smearing (ESR) | 0.018 | 0.021 | 0.024 | 0.022 | 🟢 Low Pre-Ringing | ESR $> 0.05 \rightarrow$ High smearing; suggest min-phase. |
| • Partition Execution Time | 4.2 ms | 4.8 ms | 5.3 ms | 5.0 ms | 🟢 Real-Time Safe | Exec time $> 5.0\text{ ms} \rightarrow$ Auto-fallback to lower tier. |
| **Stage 4: Output (+ BP, Limiter)** | | | | | | |
| • Integrated Loudness | -14.1 LUFS | -14.0 LUFS | -14.1 LUFS | -14.0 LUFS | 🟢 Broadcast Spec | Target: $-14.0\text{ LUFS} \pm 1\text{ dB}$. |
| • True Peak / ISP | -1.0 dBFS | -0.9 dBFS | -0.5 dBFS | -0.5 dBFS | 🟢 Ceiling Maintained | ISP $> -0.1\text{ dBFS} \rightarrow$ Fast limiter engagement. |
| • Total In-to-Out Latency | 18.4 ms | 19.1 ms | 20.2 ms | 19.8 ms | 🟢 Latency Budget Met | Latency $> 25.0\text{ ms} \rightarrow$ Buffer reduction alert. |

---

## 5. Diagnostic Efficacy Engine

The dashboard correlates multi-stage telemetry to classify modules into discrete diagnostic states:

```
[Telemetry Telemetry Pipeline]
              │
              ├──▶ [Active Mode Analysis]   ──▶ 🟢 NET POSITIVE / 🔴 DEGRADING
              │
              ├──▶ [Filter Benchmark Rank]  ──▶ Tier-A / Tier-B / Tier-C (Utility Ratio)
              │
              └──▶ [Auxiliary Module Audit] ──▶ 🟢 EFFECTIVE / 🟡 NEGLIGIBLE / 🔴 CONTROVERSIAL
```

### Deterministic State Transition Matrix

| Target Block | Assigned State | Trigger Thresholds | Automated System Output |
| :--- | :--- | :--- | :--- |
| **Active Startup Mode** | 🟢 **Net Positive** | Wideband power loss $< 1.0\text{ dB}$ AND Phase Coherence $\in [0.65, 0.85]$. | Mode validated; no runtime intervention. |
| | 🔴 **Degrading** | Wideband power loss $> 3.0\text{ dB}$ OR Speech band ($300\text{ Hz}-3.4\text{ kHz}$) correlation $< 0.85$. | Alert: Phase cancellation active. Provide parameter reset hook. |
| **Filter Tier Selection** | 🟢 **Optimal** | Rejection $\ge 75\text{ dB}$, $\text{ESR} \le 0.02$, Execution time $< 3.0\text{ ms}$. | Keep active tier as benchmark leader. |
| | 🟡 **Suboptimal** | Compute budget $> 4.5\text{ ms}$ with $< 3\text{ dB}$ stopband improvement over smaller tier. | Recommend downscaling: *"Switch to Tier-B to reclaim 50% CPU headroom."* |
| **Input AGC** | 🟢 **Effective** | Dynamic range compression $> 8\text{ dB}$ without baseline floor inflation. | Retain active AGC curve. |
| | 🔴 **Controversial** | Baseline noise floor gain $> +6.0\text{ dB}$ while $\text{VAD} = 0$ for $> 1.2\text{ seconds}$. | **Trigger Noise Expansion Clamp:** Freeze gain growth during speech pauses. |
| | 🟡 **Negligible** | Input variance $< 2.0\text{ dB}$; total applied gain shift $< 0.5\text{ dB}$ over 5 min. | Suggest bypass to save execution cycles. |
| **Input/Output Bandpass**| 🟢 **Effective** | Out-of-band input energy $> -60\text{ dBFS}$ AND stopband rejection $\ge 12.0\text{ dB}$. | Retain filter in the active signal chain. |
| | 🟡 **Negligible** | Out-of-band energy matches noise floor ($< -80\text{ dBFS}$) prior to filtering. | Prompt filter bypass: Zero acoustic contribution. |
| | 🔴 **Controversial** | Speech-band passband group delay $> 8.0\text{ ms}$ with out-of-band rejection $< 3.0\text{ dB}$. | Flag profile: Transient smearing introduced without rejection benefit. |

---

## 6. Benefits & Drawbacks

### Benefits
* **Deterministic Quality Verification:** Replaces subjective listening checks with quantitative metrics for dynamic multi-track phase alignment and FIR ringing.
* **Deterministic Thread Safety:** Audio processing callbacks operate without lock contention, network I/O, or dynamic heap allocations.
* **Mathematical Accuracy:** Eliminates linear decibel averaging errors by implementing ITU-R BS.1770-4 energetic power integration.
* **Actionable Tuning:** Identifies ineffective filters, AGC noise pumping, and comb-filtering modes, mapping them directly to operational remedies.

### Drawbacks & Technical Limitations
* **IPC Memory Footprint:** Four circular 32-bit float buffers in shared memory require approximately $32\text{ MB}$ to $128\text{ MB}$ of pinned system RAM.
* **Python Prototyping Compute Ceiling:** Executing UPOLS convolution up to 5M taps alongside 10,000 spatial tracks pushes Python-bound workers to high CPU utilization, requiring vectorization (NumPy/PyTorch MKL) to prevent xruns.
* **Approximated Centroid Coherence:** Grouping 10,000 virtual paths into 16 spatial centroids provides a fast spatial coherence approximation, but does not capture localized destructive phase interference between individual sub-channel pairs.

---

## 7. Real-Life Use Cases & Operational Scenarios

### Scenario A: Broadcast & Live Streaming Voice Processing
* **Conditions:** Variable ambient room noise, dynamic speech levels, and strict loudness compliance requirements ($-24\text{ LUFS}$).
* **Behavior:** 
  1. Input AGC continuously evens out speaker distances.
  2. If the speaker pauses, the telemetry engine checks the Martin Minimum Statistics noise baseline.
  3. If ambient floor gain creeps up by $> +6.0\text{ dB}$, the engine tags the AGC as `🔴 CONTROVERSIAL` and clamps expansion to prevent audible hiss pumping.

### Scenario B: Ultra-High-Order FIR Speaker/Room Correction
* **Conditions:** Complex room impulse response correction using linear-phase FIR filters up to 5,000,000 taps to resolve sub-bass modes.
* **Behavior:**
  1. Operator deploys a 5M-tap filter profile.
  2. The Filter Tier benchmark detects an Energy Smearing Ratio (ESR) of $0.062$ (audible transient softening) and an execution time of $4.9\text{ ms}$.
  3. The engine flags the tier as `🟡 SUBOPTIMAL`, noting that a 1M-tap minimum-phase partition yields equivalent spectral flatness with an ESR of $0.009$ and reduces execution time by $60\%$.

### Scenario C: Multi-Track Spatial Simulation & Tuning
* **Conditions:** Live input expanded across up to 10,000 virtual spatial paths using an experimental startup mode.
* **Behavior:**
  1. The operator selects an aggressive spatial expansion mode.
  2. Destructive phase cancellation causes wideband signal energy to drop by $4.2\text{ dB}$, reducing vocal intelligibility.
  3. Stage 2 telemetry flags the active mode as `🔴 DEGRADING` within $1.0\text{ second}$, prompting the operator to reset spatial parameters.

### Scenario D: Live Sound Stage & Studio Vocal Monitoring
* **Conditions:** Live vocal tracking through wedge monitors requiring low end-to-end latency ($< 20\text{ ms}$) and zero digital clipping.
* **Behavior:**
  1. The 4x oversampled polyphase filter tracks True Peak levels at Stage 4.
  2. Inter-sample peaks crossing $-0.5\text{ dBFS}$ trigger a limiter warning, allowing sound engineers to trim intermediate gain stages before DAC clipping occurs.

### Scenario E: Industrial Acoustic Anomaly Detection
* **Conditions:** High-noise factory floor monitoring requiring continuous narrowband notch filtering of line frequencies.
* **Behavior:**
  1. An input bandpass filter is active to isolate a $120\text{ Hz}$ motor hum.
  2. If mechanical changes eliminate the hum from the input signal, the telemetry engine flags the bandpass filter as `🟡 NEGLIGIBLE`.
  3. The system notifies the operator that the filter can be bypassed to free up compute resources without altering the acoustic baseline.

### Scenario F: Multi-Speaker Teleconferencing Environments
* **Conditions:** Open-plan conference rooms utilizing high-gain boundary microphones.
* **Behavior:**
  1. Multiple speakers talk simultaneously, challenging the active processing mode.
  2. Centroid Phase Coherence telemetry measures coherence across the spatial field, verifying that speech energy remains coherent without unnatural comb-filtering.

---

## 8. Implementation Quick Start

### Prerequisites
* Linux (Kernel 5.15+ recommended with POSIX shared memory enabled)
* Python 3.11+
* PortAudio development libraries (`libasound2-dev`, `portaudio19-dev`)

### Installation & Launch

```bash
# Clone repository
git clone https://github.com/aurascaler/aurascaler-telemetry.git
cd aurascaler-telemetry

# Set up isolated virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies (pinned for deterministic DSP math)
pip install -r requirements.txt

# Run System Architecture Integration Smoke Test
python tests/test_shared_memory_pipeline.py

# Launch AuraScaler Engine with Mode 4 and 1.2M-Tap UPOLS Filter
python -m aurascaler.main \
  --input-device 1 \
  --output-device 2 \
  --mode 4 \
  --filter-tier B \
  --telemetry-port 8000
```

Access the real-time diagnostic dashboard at `http://localhost:8000/telemetry`.

---

## 9. Feature Roadmap

```
AuraScaler Engineering Roadmap
├── Q1 2027: Native Core Acceleration
│   ├── [ ] Rust/C++ native audio backend via CFFI/PyO3
│   ├── [ ] Zero-copy direct memory integration with AVX-512 & NEON SIMD
│   └── [ ] Native lock-free SPSC queue eliminating IPC overhead
│
├── Q2 2027: Advanced Acoustic Diagnostics
│   ├── [ ] Reference-free speech intelligibility scoring (NISQA / POLQA estimation)
│   ├── [ ] Automatic filter tap truncation based on impulse response noise floor
│   └── [ ] Adaptive AGC gain freeze using lookahead VAD masking
│
├── Q3 2027: Automated Pipeline Remediation
│   ├── [ ] Automated filter bypass for modules flagged as NEGLIGIBLE
│   ├── [ ] Automated phase alignment inversion on DEGRADING mode detection
│   └── [ ] Multi-mic cross-talk cancellation telemetry
│
└── Q4 2027: Enterprise Fleet Observability
    ├── [ ] OpenTelemetry (OTel) metrics export for multi-node deployments
    ├── [ ] Long-term acoustic baseline drift analytics via TimescaleDB
    └── [ ] Headless CI/CD test harness for regression testing DSP modes
```
```
