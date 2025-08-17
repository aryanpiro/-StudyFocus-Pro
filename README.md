<p align="center">
  <img src="assets/banner.png" alt="StudyFocus Pro Banner" width="100%" />
</p>

## 📄 README.md (for GitHub)

```markdown
# 📚 StudyFocus Pro

**AI-powered Study Monitoring System** that helps students stay focused during online study sessions.  
It uses **YOLOv8, TensorFlow, OpenCV, and FastAPI** to detect distractions and log study performance.

---

## 🚀 Features
- ✅ **Real-time monitoring** using webcam.
- 🚨 **Distraction detection**:
  - Head turned away for >3s  
  - More than one person detected  
  - Eyes closed (possible sleep)  
  - Smartphone / Laptop distractions  
- 🔊 **Audio alerts** when distracted.
- 📝 **CSV-based daily logs** for each student session.
- 📊 **Dashboard** with weekly & monthly records.
- ⚡ Lightweight (runs locally with FastAPI + WebSocket).
- 🎥 Built with **YOLOv8 Nano** for fast inference.

---

## 🛠️ Tech Stack
- [FastAPI](https://fastapi.tiangolo.com/) + [Uvicorn](https://www.uvicorn.org/)  
- [YOLOv8 (Ultralytics)](https://github.com/ultralytics/ultralytics)  
- [TensorFlow](https://www.tensorflow.org/)  
- [OpenCV](https://opencv.org/)  
- NumPy, Pillow, CORS  

---

## 📂 Project Structure
```

studyfocus\_pro/
│── main.py              # FastAPI backend + YOLO detection
│── static/
│   ├── index.html       # Monitoring interface
│   └── dashboard.html   # Records & charts
│── logs/                # Session CSV logs
│── requirements.txt     # Dependencies

````

---

## ⚡ Installation & Run

```bash
# 1. Clone repo
git clone https://github.com/yourusername/studyfocus_pro.git
cd studyfocus_pro

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run server
uvicorn main:app --reload

# 4. Open in browser
http://127.0.0.1:8000/static/index.html
````

---

## 📊 Dashboard

* **View your daily study sessions**
* **Weekly & monthly focus reports**
* Export logs as CSV for analysis

---

## 🤝 Contribution

PRs are welcome! Ideas to improve:

* More distraction categories
* AI-based focus scoring
* Cloud-based student monitoring

---

## 👨‍💻 Author

**Kumar Aryan** ([@kumar-aryan](https://www.linkedin.com/in/kumar-aryan-0582152b4/))
🚀 Passionate about AI, Computer Vision, and building impactful projects.

```

---




