# 🚀 NASA Software Defect Prediction (BiLSTM + LEO Optimization + SHAP Explainability)

This project predicts software defects using a **BiLSTM + MLP hybrid deep learning model** optimized with the **Lotus Effect Optimization (LEO)** algorithm.  
It also integrates **SHAP-based explainability** within a Flask web interface to visualize feature impact for each prediction.

---

## 🌸 **Features**

- 🧠 **BiLSTM + MLP model** for accurate defect classification  
- 🪷 **Lotus Effect Optimization (LEO)** for optimal weight tuning  
- 📊 **SHAP KernelExplainer** for explainability (bar plot of feature impact)  
- 🧮 Interactive **Flask web app** with real-time prediction  
- 🎨 User-friendly UI with modern design and live row selection  
- 📈 High-resolution explainability plots (600 DPI)

---

## 🏗️ **Project Structure**

```
📦 Software_Defect_Prediction/
│
├── app.py                         # Flask main application
├── saved_models/
│   ├── bilstm_mlp_leo_model.keras # Trained BiLSTM+MLP model
│   ├── scaler.pkl                 # Scaler used during training
│   └── feature_info.pkl           # Contains feature names
│
├── Datasets/
│   └── nasa_dataset/
│       └── Test_data.csv          # Test dataset for predictions
│
├── static/
│   └── explain/                   # Folder for saving SHAP plots
│
├── templates/                     # (optional if using render_template)
│
└── README.md                      # Project documentation
```

---

## ⚙️ **Installation**

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/<your-username>/NASA-Software-Defect-Prediction.git
cd NASA-Software-Defect-Prediction
```

### 2️⃣ Create a Virtual Environment

```bash
python -m venv env
env\Scripts\activate      # For Windows
# source env/bin/activate   # For Linux/Mac
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

If you don’t have a requirements file yet, here’s the minimum set:

```bash
Flask
numpy
pandas
tensorflow
scikit-learn
joblib
matplotlib
shap
```

---

## ▶️ **Run the Application**

```bash
python app.py
```

Then open your browser and go to:  
👉 **http://127.0.0.1:5000**

---

## 🧩 **How It Works**

1. **Select a test row** from the dropdown (from NASA defect dataset).  
2. The selected feature values appear in editable form fields.  
3. Click **“Predict”** to get:
   - Model’s prediction: ✅ *Defect* or ❌ *Non-Defect*  
   - Confidence percentage (optional enhancement)
   - A SHAP **bar plot** explaining top contributing features.

---

## 📊 **Explainability Example**

After prediction, a SHAP summary plot like below appears:

```
static/explain/shap_row_1.png
```

🔹 The plot shows the most influential features driving the prediction result.  
🔹 Positive bars indicate higher defect probability; negative bars suggest lower risk.

---

## 💡 **Technical Details**

| Component | Description |
|------------|-------------|
| **Model Type** | BiLSTM + MLP hybrid |
| **Optimization** | Lotus Effect Optimization (LEO) |
| **Explainability** | SHAP KernelExplainer (bar plot) |
| **Framework** | Flask |
| **Language** | Python 3.10+ |
| **Dataset** | NASA Software Defect Prediction dataset |

---

## 🧠 **Sample Prediction Output**

**Prediction:** `Defect`  
**Confidence:** `87.62%`  
**Top Influential Features:**
- Code_Complexity
- Module_Size
- Cyclomatic_Score
- Lines_of_Code

---

## 📷 **Screenshots (Optional)**

You can add screenshots like:

```markdown
![Home Page](static/screenshots/homepage.png)
![Prediction Result](static/screenshots/prediction.png)
![SHAP Explainability](static/screenshots/shap_plot.png)
```

---

## 👩‍💻 **Author**

**Radhika K J**  
Machine Learning Engineer | Research Programmer  
🌐 [Portfolio](https://radhikakj.netlify.app)  
🔗 [LinkedIn](https://www.linkedin.com/in/radhika-k-j-/)  
💻 [GitHub](https://github.com/radhikakj)  
📊 [Kaggle](https://www.kaggle.com/radhikakj)

---

## 🏁 **Future Enhancements**

- Add **confidence score visualization** (e.g., progress bar)  
- Integrate **real-time training log tracking**  
- Deploy on **Render / Hugging Face Spaces / AWS EC2**  
- Add **dataset upload option** for new testing samples  

---

## 📝 **License**

This project is open source and available under the [MIT License](LICENSE).
