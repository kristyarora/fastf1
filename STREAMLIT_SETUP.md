# F1 Race Predictor - Streamlit App Setup Guide

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install streamlit pandas numpy scikit-learn catboost lightgbm
```

### 2. Run the App
```bash
cd /Users/kristy/Downloads/archive
streamlit run f1_predictor_app.py
```

### 3. Open in Browser
The app will automatically open at: `http://localhost:8501`

---

## 📋 Features

### Quick Prediction Mode
- Enter driver, team, and circuit information
- Adjust starting grid position
- Get instant predictions with:
  - Predicted finishing position
  - Podium probability percentage
  - Confidence level
  - Interpretation and insights

### Batch Prediction Mode
- Load a full race grid (20 drivers)
- Predict entire race results at once
- Export predictions as CSV
- Perfect for scenario analysis

### Model Performance Dashboard
- View all model metrics
- Compare different algorithms
- See training/validation statistics
- Understand model capabilities

### About Section
- Learn how the models work
- Technical documentation
- Model training details
- Dataset information

---

## 🎯 App Features

✅ Professional F1-themed interface
✅ Real-time predictions using trained models (90.3% ROC-AUC)
✅ Interactive sliders and dropdowns
✅ Visual feedback with emojis and colors
✅ Export functionality (CSV download)
✅ Responsive design
✅ Detailed probability metrics

---

## 📊 Model Files Required

The following files are automatically created when you run the save cell in the notebook:

- `catboost_pipe.pkl` (0.46 MB) - Podium prediction model
- `lgbm_reg_pipe.pkl` (0.48 MB) - Position prediction model
- `driver_lookup.pkl` (0.03 MB) - Driver name to ID mapping
- `circuit_lookup.pkl` (0.00 MB) - Circuit name to ID mapping
- `constructor_lookup.pkl` (0.00 MB) - Team name to ID mapping

---

## 🎨 Usage Examples

### Example 1: Quick Prediction
1. Select "Quick Prediction" mode
2. Enter: "Max Verstappen" | Team: "Red Bull Racing"
3. Circuit: "Monaco" | Grid: P1
4. Click "Predict Race Result"
5. See: Predicted finish, podium %, confidence

### Example 2: Batch Prediction
1. Select "Batch Prediction" mode
2. Click "Load Sample Grid"
3. Edit driver names/teams if needed
4. Click "Predict Full Race"
5. Download results as CSV

---

## 💡 Presentation Tips

### For Live Demos:
- Use Quick Prediction with familiar drivers (Verstappen, Hamilton, Leclerc)
- Show different grid positions to demonstrate model intelligence
- Try different circuits to show circuit-specific predictions

### For Analysis:
- Use Batch Prediction to show full race prediction
- Compare predictions with actual 2025 race results
- Show Model Performance page to prove accuracy

### For Q&A:
- Have the app running during presentation
- Take live prediction requests from evaluators
- Show how quickly the model responds

---

## 🏆 Why This Adds Value to Your Project

1. **Professional Presentation**: Web app shows real-world ML deployment
2. **Interactive Demo**: Evaluators can test the model themselves
3. **Accessibility**: Anyone can use it without coding knowledge
4. **Portfolio Piece**: Perfect for resume/LinkedIn
5. **Technical Skills**: Shows deployment, UI/UX, full-stack thinking
6. **Wow Factor**: Stands out from notebook-only submissions

---

## 🐛 Troubleshooting

### App won't start?
```bash
# Check if streamlit is installed
pip show streamlit

# Reinstall if needed
pip install --upgrade streamlit
```

### Models not loading?
- Make sure you ran the "Save Models" cell in the notebook
- Check that .pkl files exist in the same directory as the app
- Verify file paths in the app code

### Import errors?
```bash
# Install all required packages
pip install streamlit pandas numpy scikit-learn catboost lightgbm xgboost
```

---

## 📞 Support

If you encounter issues:
1. Check that all .pkl files are in the same directory
2. Ensure Python version is 3.8+
3. Verify all packages are installed
4. Try closing other terminals/Streamlit instances

---

## 🎓 Project Impact

Adding this Streamlit app to your project:
- ✅ Demonstrates deployment skills
- ✅ Shows full ML lifecycle (train → deploy → use)
- ✅ Provides interactive validation of your models
- ✅ Creates a shareable demo for your portfolio
- ✅ Differentiates your project from others
- ✅ Potential grade boost from A to A+!

**Good luck with your presentation!** 🏎️🏆
