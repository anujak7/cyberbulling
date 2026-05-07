# 🛡️ CyberShield — AI-Powered Hate Speech Detector

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Flask-2.x-black?style=for-the-badge&logo=flask" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-orange?style=for-the-badge&logo=scikit-learn" />
  <img src="https://img.shields.io/badge/Dataset-HateXplain-red?style=for-the-badge" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" />
</p>

> **CyberShield** is a machine-learning-powered web application that classifies any piece of text as **Normal**, **Offensive**, or **Hate Speech** — in real time. Built with Flask, Scikit-learn, and a sleek dark glassmorphism UI.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🤖 **ML Classification** | TF-IDF Vectorizer + Logistic Regression trained on the HateXplain dataset |
| 📊 **Confidence Scores** | Real-time probability bars for each category (Normal / Offensive / Hate Speech) |
| 🌙 **Dark Glassmorphism UI** | Modern, responsive interface with smooth animations and blur effects |
| ⚡ **Instant Results** | Sub-second predictions via REST API (`/predict`) |
| ⌨️ **Keyboard Shortcut** | `Ctrl + Enter` to analyze text instantly |
| 🔄 **Re-trainable** | Full training pipeline included — retrain on your own data anytime |

---

## 🖼️ Screenshots

### Home / Analysis Interface
The app features a clean dark-mode interface with a glassmorphism card, animated probability bars, and color-coded prediction badges.

- 🟢 **Normal** — Green badge  
- 🟡 **Offensive** — Amber badge  
- 🔴 **Hate Speech** — Red badge  

---

## 🗂️ Project Structure

```
cybershield/
│
├── app.py                  # Flask web server & /predict API endpoint
├── train.py                # Model training script (TF-IDF + Logistic Regression)
├── requirements.txt        # Python dependencies
│
├── models/                 # Saved model artefacts (auto-created by train.py)
│   ├── model.pkl           # Trained Logistic Regression model
│   └── vectorizer.pkl      # Fitted TF-IDF Vectorizer
│
├── archive/                # Dataset files
│   ├── final_hateXplain.csv    # Cleaned dataset used for training
│   ├── hateXplain.csv          # Raw HateXplain dataset
│   └── Data_Distribution.png  # Class distribution visualisation
│
└── templates/
    └── index.html          # Frontend UI (HTML + CSS + Vanilla JS)
```

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/Anju2603/cybershield.git
cd cybershield
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model
> Skip this step if pre-trained `models/` artefacts are already present.

```bash
python train.py
```

This will:
- Load `archive/final_hateXplain.csv`
- Vectorize text with TF-IDF (top 5,000 features)
- Train a Logistic Regression classifier
- Save `models/model.pkl` and `models/vectorizer.pkl`
- Print a full classification report

### 4. Run the Web App
```bash
python app.py
```

Open your browser and visit: **[http://127.0.0.1:8080](http://127.0.0.1:8080)**

---

## 🔌 API Reference

### `POST /predict`

Classifies a piece of text.

**Request Body (JSON):**
```json
{
  "text": "Your text to analyze here"
}
```

**Response (JSON):**
```json
{
  "prediction": "normal",
  "probabilities": {
    "normal": 91.23,
    "offensive": 6.11,
    "hatespeech": 2.66
  }
}
```

**Error Response:**
```json
{
  "error": "Models not found. Please train the model first."
}
```

---

## 🧠 How It Works

```
User Text Input
      │
      ▼
TF-IDF Vectorizer  ──►  Converts text to numerical feature vector (5,000 features)
      │
      ▼
Logistic Regression ──►  Predicts class label + class probabilities
      │
      ▼
Flask API  ──►  Returns JSON to the frontend
      │
      ▼
Animated UI  ──►  Displays badge + animated confidence bars
```

### Dataset — HateXplain
- **Source:** [HateXplain](https://github.com/hate-speech-and-offensive-language/HateXplain) — a benchmark dataset for hate speech, offensive language, and normal speech detection.
- **Labels:** `normal`, `offensive`, `hatespeech`
- **Preprocessing:** Null values dropped; text and label columns selected.

---

## 📦 Dependencies

```
pandas
scikit-learn
flask
```

Install all with:
```bash
pip install -r requirements.txt
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python 3.8+, Flask |
| **ML** | Scikit-learn (TF-IDF, Logistic Regression) |
| **Frontend** | HTML5, Vanilla CSS (Glassmorphism), Vanilla JS |
| **Fonts** | Google Fonts — Inter |
| **Icons** | Font Awesome 6 |

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Open an issue for bugs or feature requests
- Submit a pull request with improvements

---

## 📄 License

This project is licensed under the **MIT License**.

---

<p align="center">Made with ❤️ by <a href="https://github.com/Anju2603">Anju2603</a></p>
