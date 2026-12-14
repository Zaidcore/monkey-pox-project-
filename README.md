# 🩺 Monkeypox Detection Using Machine Learning

An AI-powered machine learning project that predicts Monkeypox-positive or negative outcomes using patient-related clinical data.

## 🚀 Features
- Data preprocessing and cleaning
- Handling missing values
- One-Hot Encoding
- Random Forest Classification
- Model evaluation and confusion matrix
- Interactive Streamlit web application

## 🛠️ Technologies Used
- Python
- Pandas & NumPy
- Scikit-learn
- Random Forest Classifier
- Joblib
- Streamlit

## 📊 Model Performance

| Metric | Result |
|---|---:|
| Dataset Size | 25,000 |
| Training Accuracy | 68.19% |
| Testing Accuracy | 67.74% |

## 📁 Project Structure

```text
monkeypox-detection/
│
├── app.py
├── train.py
├── requirements.txt
├── DATA.csv
├── monkeypox_model.pkl
├── feature_schema.json
└── README.md
```

## ⚙️ Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the model:

```bash
python train.py
```

4. Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## 🎯 Objective

To explore machine learning techniques for clinical data analysis and experimental disease classification.

## ⚠️ Disclaimer

This project is developed for educational purposes only. It is not a medically validated diagnostic tool and should not be used to make healthcare decisions.

## 👨‍💻 Author

Developed with ❤️ using Python and Machine Learning.
