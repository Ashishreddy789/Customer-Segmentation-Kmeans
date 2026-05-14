# 🛍️ Customer Segmentation using K-Means Clustering

A full end-to-end customer segmentation project with a **Streamlit** web interface, built with Python, Scikit-learn, and Plotly.

---

## 📁 Project Structure

```
customer_segmentation/
├── app.py                  ← Streamlit frontend (main entry point)
├── requirements.txt        ← Python dependencies
├── data/
│   └── Mall_Customers.xlsx ← Dataset (bundled)
└── src/
    ├── preprocessing.py    ← Data loading, encoding, scaling
    ├── clustering.py       ← Elbow method, K-Means, cluster profiles
    └── visualization.py    ← All Plotly charts
```

---

## ⚙️ Setup & Run (VS Code)

### 1. Prerequisites
- Python 3.9+ installed  
- VS Code with Python extension  

### 2. Create a virtual environment (recommended)
Open your terminal in the project folder:
```bash
python -m venv venv
```

Activate it:
- **Windows:** `venv\Scripts\activate`
- **Mac/Linux:** `source venv/bin/activate`

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`

---

## 🎯 How to Use the App

| Step | Action |
|------|--------|
| 1 | The bundled **Mall_Customers.xlsx** loads automatically |
| 2 | Select features for clustering (default: Income + Spending Score) |
| 3 | Toggle **Auto-detect K** or choose K manually |
| 4 | Click **▶ Run Segmentation** |
| 5 | Explore 6 tabs: Elbow, Clusters, Distributions, Profiles, Data Table, Insights |
| 6 | Download the segmented CSV from the Data Table tab |

---

## 📊 Dataset Features

| Column | Description |
|--------|-------------|
| CustomerID | Unique identifier |
| Gender | Male / Female |
| Age | Customer age |
| Education | Education level |
| Marital Status | Single / Married |
| Annual Income (k$) | Annual income in thousands |
| Spending Score (1-100) | Mall-assigned spending score |

---

## 🧠 Methodology

1. **Data Preprocessing** – Handle nulls, encode categoricals, scale features  
2. **Elbow Method** – Find optimal K by plotting WCSS vs K  
3. **K-Means Clustering** – Train model with `k-means++` initialisation  
4. **Cluster Profiling** – Compute per-cluster averages and segment labels  
5. **Visualisation** – Interactive Plotly charts rendered in Streamlit  
6. **Business Insights** – Marketing recommendations per segment  

---

## 🗂️ Tech Stack

- **Python 3.9+**
- **Pandas** – data handling
- **NumPy** – numerical operations
- **Scikit-learn** – K-Means, StandardScaler, silhouette score
- **Plotly** – interactive charts
- **Streamlit** – web frontend

---

## 📈 Expected Output

- Customers grouped into 2–10 meaningful clusters
- Interactive scatter plots, violin plots, radar charts, pie charts
- Cluster profile table with segment labels
- Business recommendations per cluster
- Downloadable CSV with cluster assignments
