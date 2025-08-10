# 🤖 AI-Powered House Price Predictor

**Live Demo:** **[https://house-price-predictor-mrmukherjee.streamlit.app/](https://house-price-predictor-mrmukherjee.streamlit.app/)**



An end-to-end data science project that predicts real estate prices across major Indian cities using a tuned Random Forest model, deployed as an interactive web app.

-   **Multi-City Support:** Dedicated, optimized models for Delhi, Mumbai, Bangalore, Chennai, Hyderabad, and Kolkata.
-   **Interactive UI:** A user-friendly interface built with Streamlit for real-time price estimation.
-   **Robust ML Pipeline:** Employs advanced data cleaning, outlier removal, and hyperparameter tuning for accuracy.

---

### **Tech Stack**
Python | Pandas | Scikit-learn | Streamlit | GitHub

---

### 🧠 **AI/ML Pipeline**
-   **Data Preprocessing:** Rigorous cleaning and outlier removal based on logical constraints (e.g., minimum sq. ft. per bedroom) to ensure data quality.
-   **Ensemble Modeling:** Utilizes a `RandomForestRegressor`, which combines multiple decision trees to capture complex, non-linear market patterns effectively.
-   **Hyperparameter Tuning:** Employs `RandomizedSearchCV` to find the optimal model settings for each city, significantly boosting predictive accuracy over default parameters.

---

### ⚙️ **Run Locally**
1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/Soumyadeep-Mukherjee/house-price-predictor.git](https://github.com/Soumyadeep-Mukherjee/house-price-predictor.git)
    cd house-price-predictor
    ```
2.  **Set up a virtual environment and install dependencies:**
    ```bash
    python -m venv venv
    venv\Scripts\activate  # On Windows
    pip install -r requirements.txt
    ```
3.  **Launch the app:**
    ```bash
    streamlit run app.py
    ```

---
Developed by **Soumyadeep Mukherjee**.
