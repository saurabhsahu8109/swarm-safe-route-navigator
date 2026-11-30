# 🧭 Bio-Mimetic Swarm: Live Multi-Route Navigator

An AI-inspired, hazard-aware navigation and evacuation dashboard built with **Streamlit**. It computes multiple safe routes across a real city road network, rejects hazardous ones (e.g. flooded underpasses), supports **Hindi / English / Hinglish voice input**, speaks turn-by-turn alerts, and keeps working in an **offline mesh mode** when the network is down.

> Default city: **Bhopal, Madhya Pradesh, India** (configurable from the sidebar).

---

## ✨ Features

- 🛣️ **Multi-route engine** – 2 safe swarm routes + 1 rejected hazardous route, each with distance, ETA and street list
- ⚠️ **Hazard diagnostics panel** – explains *why* a route was blocked (waterlogging, bottleneck risk, edge-penalty applied)
- 🏍️🚗 **Vehicle modes** – Bike/Two-wheeler vs Car/Ambulance (different speeds and lane preferences)
- 🖱️ **Map click selection** – click the map to set start or destination
- 🎙️ **Voice search** – speak "MP Nagar se AIIMS" or "from X to Y"
- 🔊 **Spoken turn alerts** – gTTS (online, Hindi) with pyttsx3 offline fallback
- 📡 **Offline / tower-outage mode** – cached road graph + Matplotlib map, grid-graph fallback
- ▶️ **Live ride simulation** – animated vehicle moving along the chosen route
- 📓 **Notebook** (`app.ipynb`) – prototype with Open-Meteo precipitation + XGBoost risk model

## 🗂️ Project Structure

```
.
├── app.py              # Streamlit app (UI, routing, simulation)
├── voice_agent.py      # Speech-to-text, route entity extraction, text-to-speech
├── app.ipynb           # Prototype notebook (weather + ML risk + swarm routing)
├── requirements.txt    # Python dependencies
├── packages.txt        # System packages (for Streamlit Cloud / Linux)
├── .streamlit/
│   └── config.toml     # Streamlit theme/server config
├── offline_cache/      # Auto-created: road graph, audio (git-ignored)
├── .gitignore
├── LICENSE
└── README.md
```

## ⚙️ Requirements

- Python **3.10+**
- Internet for first run (downloads the OSM road graph; afterwards cached for offline use)
- Microphone access in the browser (for voice search)
- **Linux only:** `sudo apt install espeak-ng ffmpeg` (for offline speech via pyttsx3)

## 🚀 Installation & Run

```bash
# 1. Clone
git clone https://github.com/saurabhsahu8109/swarm-safe-route-navigator.git

cd swarm-safe-route-navigator

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run
streamlit run app.py
```

Open http://localhost:8501.

## 🎮 How to Use

1. Pick a **vehicle type** and **city** in the sidebar.
2. Set start/destination by **typing**, **clicking the map**, or **speaking** (e.g. *"MP Nagar se AIIMS Bhopal"*).
3. Choose a safe route, then press **▶️ Start Live Ride**.
4. Press **🔊 Speak Next Turn Alert** to hear the next instruction.
5. Toggle **Simulate Tower Outage** to test offline mode.

## 🗣️ Supported Voice Patterns

| Pattern | Example |
|---|---|
| `<start> se <end>` | "MP Nagar se AIIMS" |
| `from <start> to <end>` | "from New Market to DB Mall" |
| destination only | "AIIMS ka rasta batao" |

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to https://share.streamlit.io → **New app** → select repo, branch, and `app.py`.
3. `packages.txt` installs the required system libraries automatically.

> Note: `pyttsx3` offline speech may be unavailable on cloud hosts; gTTS works when online.

## 🧰 Tech Stack

Streamlit · OSMnx · NetworkX · Folium / streamlit-folium · XGBoost · scikit-learn · Matplotlib · SpeechRecognition · gTTS · pyttsx3 · Open-Meteo API

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: folium` | `pip install -r requirements.txt` |
| Road graph fails to download | Check internet; app falls back to a grid graph |
| Voice not recognised | Use a clear WAV-capable browser mic; Google STT needs internet |
| `pyttsx3` error on Linux | `sudo apt install espeak-ng` |
| Voice returns a fixed route offline | Intentional offline fallback in `voice_agent.py` |

## 🤝 Contributing

Fork → create a branch → commit → open a Pull Request.

## 📄 License

MIT – see [LICENSE](LICENSE).
