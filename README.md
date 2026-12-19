# 🚀 Data Science & AI Master Portfolio (21 End-to-End Projects)

A comprehensive end-to-end **Data Science, Machine Learning, Deep Learning, NLP, Time Series, and Recommendation Systems** portfolio featuring **21 projects across 8 core domains**. All trained models are hosted on **Hugging Face Model Hub** and integrated into an interactive multi-page **Streamlit** web application for real-time inference and visual analytics.

---

## 🔗 Live Demo & Model Repository

* **🤗 Hugging Face Model Hub:** [mustafa-can-s-tech/4th-qube-specialize-in-data-science](https://huggingface.co/mustafa-can-s-tech/4th-qube-specialize-in-data-science)
* **🌐 Streamlit Web Application:** [Deployed via Streamlit Community Cloud](https://4th-qube-specialize-in-data-science-app-mustafa-can-s-tech.streamlit.app/)
---

## 📂 Project Architecture & 21 Projects

The repository and application are organized into **8 core domains** with **21 end-to-end projects**:

### 1. 📈 Regression
* **Real Estate Price Prediction:** Unit area house price prediction using property age, MRT distance, convenience store count, and spatial coordinates.
* **Price Elasticity of Demand Analysis:** Log-log price elasticity estimation and demand forecasting based on pricing, discounts, competitor prices, and marketing effects.
* **Price Optimization:** Optimal retail unit price prediction using sales volume, freight costs, product ratings, and competitor pricing dynamics.

### 2. 🎯 Classification
* **Loan Approval Prediction:** Binary classification model predicting loan approval status using applicant income, loan amount, CIBIL score, and asset valuations.
* **Car Insurance Modelling:** Multi-class (5-tier) risk classification based on driver age, driving experience, accident history, and vehicle age.
* **Compare Multiple ML Models:** Benchmarking 20+ classification algorithms on demographic and financial census data to predict income levels (`<=50K` vs. `>50K`).

### 3. 🧩 Clustering
* **User Profiling & Segmentation:** Behavioral customer segmentation of credit card users based on balance, purchases, cash advances, and payment habits.
* **Geospatial Clustering:** Location-based clustering of New York City listings using latitude, longitude, distance to city center, pricing, and occupancy rates.
* **Credit Scoring & Segmentation:** Composite credit scoring (300–850 scale) and financial customer segmentation using K-Means clustering.

### 4. 📉 Data Visualization
* **Analyzing Screen Time:** Multi-dimensional exploratory analysis of daily screen time, app categories, notification settings, sleep disruption, and mental health impact.
* **Netflix Content Strategy Analysis:** Visual exploration of Movie vs. TV Show ratios, top content-producing countries, genres, and original vs. licensed release strategies.
* **Build An Analytics Dashboard:** Executive retail sales and profitability dashboard analyzing KPIs, profit margins, regional performance, and discount impacts.

### 5. 💬 Natural Language Processing (NLP)
* **App Reviews Sentiment Analysis:** Sentiment classification (`Positive`, `Neutral`, `Negative`) of mobile app reviews using TF-IDF and Complement Naive Bayes.
* **ChatGPT Reviews Analysis:** Large-scale sentiment and text analysis of user reviews with n-gram TF-IDF vectorization and Linear SVC.
* **End to End Chatbot:** Retrieval-based multi-brand customer support assistant built using Cosine Similarity over cleaned question-answer pairs.

### 6. ⏳ Time Series
* **Netflix Subscriptions Forecasting:** Weekly subscriber growth analysis, seasonal decomposition, and multi-week forecasting using SARIMAX and Holt-Winters.
* **Instagram Reach Analysis & Forecasting:** Media type and traffic source analysis paired with quarterly seasonal forecasting (SARIMAX, Holt-Winters, Prophet).
* **Stock Market Anomaly Detection:** Detection of abnormal price and volume movements using rolling Bollinger Bands, Z-scores, and Isolation Forest.

### 7. 🧠 Deep Learning
* **Text Classification Pipeline with Hugging Face Transformers:** Fine-tuned `distilbert-base-uncased` transformer pipeline classifying news articles into *World*, *Sports*, *Business*, and *Sci/Tech*.
* **Next Word Prediction Model:** Two-layer LSTM neural network with word embeddings trained on technical articles to predict the most probable next words.

### 8. 🎬 Recommendation Systems
* **Hybrid Recommendation System:** Movie recommender combining TF-IDF content similarity (genres, keywords, cast, director, overview) with IMDB Bayesian weighted quality and popularity scores.

---

## 🛠️ Tech Stack

* **Programming & Data Manipulation:** Python, NumPy, Pandas, SciPy
* **Machine Learning & Clustering:** Scikit-Learn, XGBoost, LightGBM, CatBoost
* **Deep Learning & NLP:** TensorFlow / Keras, PyTorch, Hugging Face Transformers, NLTK
* **Time Series:** Statsmodels (SARIMAX, Exponential Smoothing), Prophet
* **Visualization & Deployment:** Matplotlib, Seaborn, Plotly, Streamlit, Hugging Face Hub

---

## ⚙️ Local Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mustafa-can-s-tech/
   cd 4th-qube-specialize-in-data-science-app.git
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
   *(Note: Pre-trained models are automatically fetched and cached from Hugging Face Hub on first launch.)*

---

## 📜 License
This project is licensed under the **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (CC BY-NC-ND 4.0)**.  
See the [LICENSE](LICENSE) file or view the full legal code at: `https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en`

---

## 👨‍💻 Author & Connections
**Mustafa Can Seyhan**
* **LinkedIn:** https://www.linkedin.com/in/mustafa-can-s-tech
* **GitHub:** https://github.com/mustafa-can-s-tech
* **Streamlit:** https://share.streamlit.io/user/mustafa-can-s-tech
* **Hugging Face:** https://huggingface.co/mustafa-can-s-tech
* **Medium:** https://medium.com/@seyhanmustafacan16
* **Kaggle:** https://www.kaggle.com/mustafacanseyhan
