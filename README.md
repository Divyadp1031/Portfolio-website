# 🌟 Divya Priya M — Full-Stack Developer & AI Enthusiast Portfolio

An interactive, responsive portfolio website featuring **NeuroChat**, a custom deep-learning conversational AI assistant built with FastAPI and TensorFlow/Keras that answers questions in real time about my background, technical skills, work experience, and projects.

[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![TensorFlow / Keras](https://img.shields.io/badge/Keras-FF6F00?style=flat&logo=tensorflow&logoColor=white)](https://keras.io)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![Bootstrap 5](https://img.shields.io/badge/Bootstrap-5-7952B3?style=flat&logo=bootstrap&logoColor=white)](https://getbootstrap.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## 📑 Table of Contents
- [✨ Key Features](#-key-features)
- [🛠️ Tech Stack](#️-tech-stack)
- [🧠 NeuroChat AI Architecture](#-neurochat-ai-architecture)
- [📂 Project Structure](#-project-structure)
- [🚀 Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [1. Backend Setup (FastAPI & AI Chatbot)](#1-backend-setup-fastapi--ai-chatbot)
  - [2. Frontend Setup](#2-frontend-setup)
- [📡 API Reference](#-api-reference)
- [🎓 Background & Highlights](#-background--highlights)
- [📬 Connect With Me](#-connect-with-me)

---

## ✨ Key Features

* **🤖 Intelligent Conversational AI (NeuroChat)**: Built directly into the website with a floating chat interface. Powered by an NLP pipeline (TF-IDF vectorizer + Deep Neural Network in Keras) trained to answer visitor queries regarding technical skills, internships, project demos, and education.
* **🌓 Dual Theme Support (Dark / Light Mode)**: Instant theme toggling with smooth transitions; user preferences are automatically persisted via `localStorage`.
* **💎 Glassmorphism & Micro-Interactions**: Modern, polished user interface built with custom CSS variables, backdrop blur filters, and scroll-triggered animations via AOS (Animate On Scroll).
* **📱 100% Responsive Design**: Fluid typography and grid layout optimized across mobile devices, tablets, and high-resolution desktop screens.
* **💼 Resume-Aligned Showcase**:
  - **Experience**: Cybomb Technologies & SK Technologies (Full Stack Web Developer Internships).
  - **Projects**: Semi-Categorized Data Extraction, AI Incident Intelligence System, ACE-SkillSync Matching System.
  - **Categorized Skills**: Clean official vector logos for Frontend, Backend, Databases, and Cloud/AI.
  - **Structured Tools**: Dedicated groups for AI Tools, Development Tools, and Design Tools.
  - **Education & Honors**: Smart India Hackathon (SIH 2024) Finalist, Adhiyamaan College of Engineering (B.Tech IT, CGPA: 8.83).

---

## 🛠️ Tech Stack

### Frontend
* **Core**: HTML5, CSS3, JavaScript (ES6+)
* **Framework**: [Bootstrap 5](https://getbootstrap.com)
* **Icons & Animation**: [Bootstrap Icons](https://icons.getbootstrap.com), [AOS (Animate On Scroll)](https://michalsnik.github.io/aos/)
* **Typography**: Agustina & Dancing Script custom font integrations

### Backend & Machine Learning
* **API Framework**: [FastAPI](https://fastapi.tiangolo.com) with [Uvicorn](https://www.uvicorn.org) ASGI server
* **Data Validation**: [Pydantic](https://docs.pydantic.dev/)
* **Machine Learning**: [TensorFlow](https://www.tensorflow.org) / [Keras](https://keras.io) (Dense Feed-Forward Neural Network with Dropout)
* **NLP & Vectorization**: [Scikit-Learn](https://scikit-learn.org) (`TfidfVectorizer`, `LabelEncoder`)
* **Serialization**: [Joblib](https://joblib.readthedocs.io)

---

## 🧠 NeuroChat AI Architecture

```mermaid
flowchart LR
    A["User Input (Browser)"] -->|POST /chat| B["FastAPI Endpoint"]
    B --> C["TfidfVectorizer (N-gram 1-2)"]
    C --> D["Keras Sequential Model (Dense + Dropout)"]
    D --> E{"Confidence >= 50%?"}
    E -->|Yes| F["Map Intent -> Random Response"]
    E -->|No| G["Fallback Rephrase Prompt"]
    F --> H["JSON Response to Frontend"]
    G --> H
```

* **Dataset**: Structured intent pairs in `dataset/intent.json` encompassing greeting, about, experience, projects, skills, tools, and contact tags.
* **Model Pipeline**:
  - Input text tokenization & bigram TF-IDF vectorization.
  - 3-Layer Sequential Neural Network (Dense 64 with ReLU -> Dropout 0.2 -> Dense 32 with ReLU -> Softmax output).
  - Trained on categorical crossentropy loss with Adam optimizer.

---

## 📂 Project Structure

```text
portfoliochat/
│
├── .gitignore
├── requirements.txt            # Python dependencies
├── README.md                   # Repository documentation
│
└── main.py/                    # Primary application package
    ├── index.html              # Portfolio single-page website
    ├── main.py                 # FastAPI application server & CORS router
    ├── chatbot.py              # Real-time inference engine
    ├── train.py                # Model training & serialization script
    ├── requirements.txt        # Backend dependencies
    ├── README.md               # Application documentation
    │
    ├── dataset/
    │   └── intent.json         # Chatbot intent patterns & responses
    │
    ├── saved_model/            # Serialized models & encoders
    │   ├── label_encoder.joblib
    │   ├── neurochat.keras
    │   └── tfidf_vectorizer.joblib
    │
    └── assets/
        ├── css/                # Custom & library stylesheets (style.css, bootstrap, aos)
        ├── js/                 # Application scripts (script.js, neurochat.js, bootstrap, aos)
        ├── fonts/              # Custom web fonts (Agustina, Dancing Script, Bootstrap Icons)
        └── images/             # Profile portraits, project graphics, and official SVGs
            ├── skills/         # Official skill SVGs (React, Python, Django, AWS, etc.)
            ├── tools/          # Official tool SVGs (ChatGPT, Claude, Gemini, VS Code, etc.)
            └── projects/       # Project banner screenshots
```

---

## 🚀 Getting Started

### Prerequisites
* **Python**: 3.10 or higher
* **Web Browser**: Any modern browser (Chrome, Edge, Firefox, Safari)

---

### 1. Backend Setup (FastAPI & AI Chatbot)

1. **Navigate to the application directory**:
   ```bash
   cd main.py
   ```

2. **Create and activate a virtual environment** *(optional but recommended)*:
   ```bash
   # Windows (PowerShell)
   python -m venv .venv
   .venv\Scripts\Activate.ps1

   # Windows (Command Prompt)
   python -m venv .venv
   .venv\Scripts\activate.bat

   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the FastAPI backend server**:
   ```bash
   uvicorn main:app --reload --port 8000
   ```
   * The API will be live at `http://127.0.0.1:8000`
   * Interactive Swagger docs: `http://127.0.0.1:8000/docs`

5. *(Optional)* **Retrain the Chatbot Model**:
   If you update or add new question/response pairs in `dataset/intent.json`:
   ```bash
   python train.py
   ```

---

### 2. Frontend Setup

You can run the frontend with any static web server:

* **Option A: VS Code Live Server**
  Right-click `main.py/index.html` and choose **"Open with Live Server"** (default port: `http://127.0.0.1:5500`).

* **Option B: Python HTTP Server**
  In a separate terminal:
  ```bash
  cd main.py
  python -m http.server 5500
  ```
  Open `http://127.0.0.1:5500` in your web browser.

---

## 📡 API Reference

### Health Check
* **Endpoint**: `GET /health`
* **Response**:
  ```json
  { "status": "running" }
  ```

### Chat Inference
* **Endpoint**: `POST /chat`
* **Headers**: `Content-Type: application/json`
* **Request Body**:
  ```json
  {
    "message": "What projects has Divya built?"
  }
  ```
* **Response**:
  ```json
  {
    "reply": "Divya has built: 1) Semi-Categorized Data Extraction System (BERT/LLM, Flask, 90%+ accuracy), 2) AI Incident Intelligence System (Gemini API, FastAPI, React), and 3) ACE-SkillSync Matching System (Django, React, SIH 2024 Finalist).",
    "intent": "projects",
    "confidence": 0.9421
  }
  ```

---

## 🎓 Background & Highlights

* **Education**: B.Tech in Information Technology — *Adhiyamaan College of Engineering* (CGPA: **8.83**)
* **SIH 2024 Finalist**: Selected as finalist in **Smart India Hackathon 2024** for the *ACE-SkillSync* AI recruitment system.
* **Internships**:
  * **Cybomb Technologies**: Full Stack Web Developer Intern
  * **SK Technologies**: Full Stack Developer Intern
* **Certifications**:
  * *Prompt Engineering* — Coursera
  * *Python (Basic)* — HackerRank
  * *Google Cloud Computing Foundations* — Google Skills Boost

---

## 📬 Connect With Me

* **GitHub**: [@Divyapriya1205](https://github.com/Divyapriya1205)
* **LinkedIn**: [Divya Priya M](https://www.linkedin.com/in/divyapriya-m-231a47259/)
* **Email**: [divyapriya120504@gmail.com](mailto:divyapriya120504@gmail.com)

---

Developed with ❤️ by **Divya Priya M**
