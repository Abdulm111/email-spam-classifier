# 🛡️ Email Spam Classifier

A Machine Learning web application that detects spam messages using the Naive Bayes algorithm. Built with Python, Scikit-learn, and Streamlit.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📸 Screenshots

### Main Interface
![App Screenshot](images/app_screenshot.png)

### Spam Detection
![Spam Detection](images/spam_detection.png)

---

## 🎯 Features

- ✅ **Real-time spam detection** - Instant classification of messages
- ✅ **High accuracy** - 97.94% accuracy on test data
- ✅ **Confidence scores** - Shows probability percentages
- ✅ **Beautiful UI** - Clean, modern interface with Streamlit
- ✅ **Test examples** - Built-in examples to try
- ✅ **Model persistence** - Trained model saved for fast loading

---

## 🛠️ Tech Stack

| Technology | Purpose |
|------------|---------|
| **Python** | Core programming language |
| **Scikit-learn** | Machine Learning library |
| **Pandas** | Data manipulation |
| **NumPy** | Numerical operations |
| **Streamlit** | Web application framework |
| **Pickle** | Model serialization |

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | 97.94% |
| **Precision (Spam)** | 96% |
| **Recall (Spam)** | 88% |
| **F1-Score (Spam)** | 92% |

### Classification Report:
```
              precision    recall  f1-score   support

         Ham       0.98      0.99      0.99       965
        Spam       0.96      0.88      0.92       150

    accuracy                           0.98      1115
```

---

## 📁 Project Structure

```
spam-classifier/
│
├── app.py                    # Streamlit web application
├── train_model.py            # Model training script
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
│
├── data/
│   └── spam.csv              # SMS Spam dataset
│
├── models/
│   ├── naive_bayes_model.pkl # Trained model
│   └── vectorizer.pkl        # Fitted vectorizer
│
└── images/
    └── app_screenshot.png    # Screenshots for README
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/spam-classifier.git
cd spam-classifier
```

### 2. Create virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the application
```bash
streamlit run app.py
```

### 5. Open in browser
Navigate to `http://localhost:8501`

---

## 🧠 How It Works

### 1. Data Preprocessing
- Convert text to lowercase
- Remove special characters and numbers
- Remove extra whitespace

### 2. Feature Extraction
- **CountVectorizer** converts text to numerical features
- Creates a vocabulary of 7,522 unique words

### 3. Model Training
- **Multinomial Naive Bayes** classifier
- Trained on 4,457 SMS messages
- Tested on 1,115 messages

### 4. Prediction
- User input is preprocessed
- Vectorized using the same vocabulary
- Model predicts spam (1) or ham (0)
- Probability scores calculated

---

## 📈 Dataset

**SMS Spam Collection Dataset**
- **Source:** UCI Machine Learning Repository
- **Total messages:** 5,572
- **Ham (not spam):** 4,825 (86.6%)
- **Spam:** 747 (13.4%)

---

## ⚠️ Limitations

- Model trained on **SMS spam data**, not email spam
- Works best for **short, SMS-style** spam messages
- May not detect **sophisticated marketing emails**
- Limited to **English language** messages

---

## 🚀 Future Improvements

- [ ] Train on email spam dataset (Enron/SpamAssassin)
- [ ] Implement deep learning models (LSTM, BERT)
- [ ] Add multi-language support
- [ ] Deploy to cloud (Streamlit Cloud/Heroku)
- [ ] Add email-specific features (sender, links, attachments)

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Abdul**

- GitHub: [@YOUR_USERNAME](https://github.com/Abdulm111)
- LinkedIn: [Your LinkedIn](https://www.linkedin.com/in/abdul-musavir-b99b99343/)

---

## ⭐ Show Your Support

Give a ⭐ if this project helped you!

---

## 📚 References

- [SMS Spam Collection Dataset](https://www.kaggle.com/uciml/sms-spam-collection-dataset)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Naive Bayes Classifier](https://en.wikipedia.org/wiki/Naive_Bayes_classifier)