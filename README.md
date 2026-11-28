# Find Your Perfect Restaurant - Content-Based Recommendation System

An intelligent, content-based restaurant recommendation system built with Python, scikit-learn, TF-IDF vectorization, Cosine Similarity, and a Flask web dashboard.

---

## 🌟 Key Features

1. **5-Second Cinematic Loading Screen**:
   - High-resolution warm restaurant interior background.
   - Smooth animated progress bar that transitions automatically into the dashboard.

2. **Three Distinct Modes**:
   - **All Restaurants (9,456 Places)**: Browse the verified dataset with pagination without match percentages.
   - **Search Bar (In Your Words)**: Type natural language queries (e.g., *"I want South Indian food, my budget is ₹300, and I prefer highly rated restaurants."*).
   - **Preferences**: Filter through cascading Country $\rightarrow$ City $\rightarrow$ Specific Restaurants dropdowns, budget tiers (1 to 4), and ratings (3.5+ to 4.5+).

3. **Machine Learning Recommendation Engine**:
   - Missing values handled (imputing unknown cuisines).
   - Categorical attributes encoded (`Has Table booking`, `Has Online delivery`).
   - Deduplicated on `[Restaurant Name, Locality]`.
   - TF-IDF vector space with 1,722 feature dimensions.
   - Cosine Similarity & normalized composite scoring combining content match with customer ratings.

---

## 📁 Project Structure

```
├── task2_restaurant_recommendation.py  # Core ML pipeline (Data cleaning, TF-IDF, Cosine Sim, Testing)
├── task2_app.py                        # Flask backend & recommendation API
├── task2_recommendation_summary.png    # 4-panel analytical summary chart
├── templates/
│   └── task2_index.html                # Responsive web dashboard
├── static/
│   ├── task2_style.css                 # Glassmorphism dark luxury styling
│   └── restaurant_clean_bg.jpg         # High-resolution restaurant background
└── requirements.txt                    # Project dependencies
```

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/janupavithra2006-cpu/-Find-Your-Perfect-Restaurant.git
cd -Find-Your-Perfect-Restaurant
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the standalone ML recommendation pipeline
```bash
python task2_restaurant_recommendation.py
```

### 4. Run the Web Application
```bash
python task2_app.py
```
Open your browser and navigate to:
`http://127.0.0.1:5000`
