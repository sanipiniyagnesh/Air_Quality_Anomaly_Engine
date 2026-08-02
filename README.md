# 🌿 Real-Time Air Quality & Industrial Emissions Anomaly Engine
🚀 **Live Web App Demo:** [Click Here to View Live Streamlit App](https://air-quality-anomaly-engine-yagneswar.streamlit.app)

An environmental anomaly detection engine built on atmospheric telemetry datasets using a cost-sensitive **Random Forest Classifier** and an interactive monitoring UI built with **Streamlit**.

---

## 📌 Project Overview
Industrial emissions and hazardous environmental pollution spikes require automated monitoring. This engine processes multi-pollutant telemetry logs across monitoring stations to flag hazardous air quality anomalies instantly.

---

## 🎯 Key Metrics & Results
- **Anomaly Recall:** **100%** on hazardous pollution events in the test dataset.
- **Top Feature Driver:** Fine Particulate Matter ($PM_{2.5}$) accounted for **45% of total model decision weight**.
- **Class Imbalance Handling:** Used `class_weight='balanced'` to resolve severe 99:2 normal-to-hazardous event ratio.

---

## 🛠️ Technical Stack & Dependencies
- **Language:** Python
- **Data Preprocessing & Math:** `pandas` (`pivot_table`), `numpy`
- **Machine Learning:** `scikit-learn` (`RandomForestClassifier`, `train_test_split`)
- **Visualization:** `matplotlib`, `seaborn`
- **Deployment:** `streamlit`, `pickle`

---

## 🚀 How to Run Locally

```bash
# 1. Clone repository
git clone [https://github.com/sanipiniyagnesh/Air_Quality_Anomaly_Engine.git](https://github.com/sanipiniyagnesh/Air_Quality_Anomaly_Engine.git)
cd Air_Quality_Anomaly_Engine

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run Streamlit App
streamlit run app_aqi.py
