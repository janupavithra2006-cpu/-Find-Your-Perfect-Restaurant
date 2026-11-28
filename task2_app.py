"""
================================================================================
Task 2: Restaurant Recommendation System - Web Backend (task2_app.py)
================================================================================

Separated Options Backend:
1. All Restaurants Mode:
   - Full access to all 9,456 clean restaurants with pagination and search.
   - Shows purely restaurant information (Restaurant, Cuisine, City/Country, Cost, Rating).
   - No similarity/match percentages shown here.
2. Search & Filter Mode:
   - Search by budget, rating, cuisine, country, city, and available restaurants in that city.
   - Percentage match scores are calculated and displayed ONLY when the user searches.
"""

import re
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np

# Directly import core functions without modifying task2_restaurant_recommendation.py
from task2_restaurant_recommendation import (
    step_1_collect_dataset,
    step_2_preprocess_data,
    step_4_build_content_filtering_engine,
    step_5_generate_recommendations
)

app = Flask(__name__)

# Country Code mapping dictionary for Dataset .csv
COUNTRY_CODE_MAP = {
    1: "India",
    14: "Australia",
    30: "Brazil",
    37: "Canada",
    94: "Indonesia",
    148: "New Zealand",
    162: "Philippines",
    166: "Qatar",
    184: "Singapore",
    189: "South Africa",
    191: "Sri Lanka",
    208: "Turkey",
    214: "UAE",
    215: "United Kingdom",
    216: "United States"
}

print("[*] Initializing Task 2 Recommendation Web Engine...")
raw_df = step_1_collect_dataset('Dataset .csv')
clean_df = step_2_preprocess_data(raw_df)

# Map Country Codes
clean_df['Country'] = clean_df['Country Code'].map(COUNTRY_CODE_MAP).fillna('Other')

# Build Content-Based TF-IDF Model
vectorizer, tfidf_matrix = step_4_build_content_filtering_engine(clean_df)

# Precompute Metadata for dynamic dropdowns
countries_list = sorted([c for c in clean_df['Country'].unique() if c])
all_cities = sorted([c for c in clean_df['City'].dropna().unique() if c])

# Country -> Cities Map
country_cities_map = {}
for ctry in countries_list:
    country_cities_map[ctry] = sorted(clean_df[clean_df['Country'] == ctry]['City'].dropna().unique().tolist())

# City -> Restaurants Map
city_restaurants_map = {}
for city in all_cities:
    city_restaurants_map[city] = sorted(clean_df[clean_df['City'] == city]['Restaurant Name'].dropna().unique().tolist())

print(f"[*] Engine Ready: {len(clean_df)} restaurants, {len(countries_list)} countries, {len(all_cities)} cities.")


def parse_natural_language_query(text):
    """Parses conversational queries into structured parameters."""
    text_lower = text.lower()
    extracted = {
        'cuisines': '',
        'city': '',
        'country': '',
        'price_range': None,
        'min_rating': 0.0
    }

    # Detect city
    if 'bengaluru' in text_lower or 'bangalore' in text_lower:
        extracted['city'] = 'Bangalore'
    else:
        for c in all_cities:
            if re.search(r'\b' + re.escape(c.lower()) + r'\b', text_lower):
                extracted['city'] = c
                break

    # Detect country
    for ctry in countries_list:
        if re.search(r'\b' + re.escape(ctry.lower()) + r'\b', text_lower):
            extracted['country'] = ctry
            break

    # Detect budget
    budget_match = re.search(r'(?:₹|rs\.?|rupees?|budget|cost)\s*([0-9]{2,5})', text_lower)
    if not budget_match:
        budget_match = re.search(r'([0-9]{2,5})\s*(?:₹|rs\.?|rupees?)', text_lower)

    if budget_match:
        val = int(budget_match.group(1))
        if val <= 350:
            extracted['price_range'] = 1
        elif val <= 700:
            extracted['price_range'] = 2
        elif val <= 1400:
            extracted['price_range'] = 3
        else:
            extracted['price_range'] = 4

    # Detect rating
    rating_match = re.search(r'(?:rating|stars?)\s*(?:of|above|>=)?\s*([0-4](?:\.[0-9])?)', text_lower)
    if not rating_match:
        rating_match = re.search(r'([0-4](?:\.[0-9])?)\s*(?:\+|or\s+above)?\s*(?:rating|stars?)', text_lower)

    if rating_match:
        extracted['min_rating'] = float(rating_match.group(1))
    elif any(p in text_lower for p in ['highly rated', 'high rating', 'top rated', 'best rating']):
        extracted['min_rating'] = 4.0

    # Common cuisines detection
    common_cuisines = [
        'south indian', 'north indian', 'indian', 'chinese', 'italian', 'pizza', 
        'fast food', 'cafe', 'bakery', 'desserts', 'asian', 'continental', 
        'mughlai', 'biryani', 'thai', 'japanese', 'mexican', 'american'
    ]
    detected = []
    for cuisine in common_cuisines:
        if cuisine in text_lower:
            detected.append(cuisine.title())

    if detected:
        extracted['cuisines'] = ', '.join(list(set(detected)))
    else:
        clean_terms = re.sub(r'\b(i|want|need|budget|rating|highly|rated|restaurants?|in|food|please|find|show|me)\b', '', text_lower)
        extracted['cuisines'] = clean_terms.strip().title() or 'Indian'

    return extracted


@app.route('/')
def index():
    return render_template(
        'task2_index.html',
        countries=countries_list,
        country_cities_map=country_cities_map,
        total_restaurants_count=len(clean_df)
    )


@app.route('/api/restaurants/by_city', methods=['GET'])
def get_restaurants_by_city():
    city_name = request.args.get('city', '').strip()
    if not city_name or city_name not in city_restaurants_map:
        return jsonify({'status': 'success', 'restaurants': []})
    return jsonify({
        'status': 'success',
        'city': city_name,
        'restaurants': city_restaurants_map[city_name]
    })


@app.route('/api/restaurants/all', methods=['GET'])
def get_all_restaurants():
    """
    Returns restaurants for the 'All Restaurants' section.
    Does NOT calculate or show artificial match percentages here.
    Supports search query & pagination.
    """
    search = request.args.get('search', '').strip().lower()
    page = int(request.args.get('page', 1))
    per_page = int(request.args.get('per_page', 50))

    df_view = clean_df.copy()

    if search:
        mask = (
            df_view['Restaurant Name'].str.lower().str.contains(search, na=False) |
            df_view['City'].str.lower().str.contains(search, na=False) |
            df_view['Cuisines'].str.lower().str.contains(search, na=False) |
            df_view['Country'].str.lower().str.contains(search, na=False)
        )
        df_view = df_view[mask]

    total_count = len(df_view)
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    subset = df_view.iloc[start_idx:end_idx]

    results = []
    for _, row in subset.iterrows():
        results.append({
            'restaurant_name': row['Restaurant Name'],
            'country': row['Country'],
            'city': row['City'],
            'locality': row['Locality'],
            'cuisines': row['Cuisines'],
            'avg_cost_for_two': f"{row['Average Cost for two']} {row['Currency']}",
            'price_range': int(row['Price range']),
            'aggregate_rating': float(row['Aggregate rating']),
            'votes': int(row['Votes'])
        })

    return jsonify({
        'status': 'success',
        'total_count': total_count,
        'page': page,
        'per_page': per_page,
        'total_pages': int(np.ceil(total_count / per_page)) if per_page > 0 else 1,
        'results': results
    })


@app.route('/api/recommend', methods=['POST'])
def api_recommend():
    """
    Called ONLY when the user searches or enters preferences.
    Calculates TF-IDF cosine similarity and returns ranked restaurants
    with a personalized match percentage.
    """
    try:
        data = request.get_json() or {}

        nl_query = data.get('natural_query', '').strip()
        parsed_nl = parse_natural_language_query(nl_query) if nl_query else {}

        cuisines = data.get('cuisines') or parsed_nl.get('cuisines') or 'Indian'
        country = data.get('country') or parsed_nl.get('country') or ''
        city = data.get('city') or parsed_nl.get('city') or ''
        selected_restaurant = data.get('selected_restaurant', '').strip()

        if city.lower() == 'bengaluru':
            city = 'Bangalore'

        price_range = data.get('price_range')
        if price_range in [None, '', 'Any']:
            price_range = parsed_nl.get('price_range')
        else:
            try:
                price_range = int(price_range)
            except:
                price_range = None

        min_rating = data.get('min_rating')
        if min_rating in [None, '']:
            min_rating = parsed_nl.get('min_rating', 0.0)
        else:
            try:
                min_rating = float(min_rating)
            except:
                min_rating = 0.0

        top_n = int(data.get('top_n', 20))

        candidates = clean_df.copy()

        if country and country != 'All':
            candidates = candidates[candidates['Country'].str.lower() == country.lower()]

        if selected_restaurant:
            rest_match = candidates[candidates['Restaurant Name'].str.lower() == selected_restaurant.lower()]
            if not rest_match.empty:
                cuisines = f"{rest_match['Cuisines'].values[0]}, {cuisines}"
                if not price_range:
                    price_range = int(rest_match['Price range'].values[0])

        preferences = {
            'cuisines': cuisines,
            'price_range': price_range,
            'city': city if city else None,
            'min_rating': min_rating,
            'has_online_delivery': None,
            'has_table_booking': None,
            'exclude_unrated': True
        }

        recs_df = step_5_generate_recommendations(
            preferences=preferences,
            df=candidates,
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
            top_n=top_n
        )

        if recs_df.empty and min_rating > 3.0:
            relaxed_pref = preferences.copy()
            relaxed_pref['min_rating'] = 0.0
            recs_df = step_5_generate_recommendations(
                preferences=relaxed_pref,
                df=candidates,
                vectorizer=vectorizer,
                tfidf_matrix=tfidf_matrix,
                top_n=top_n
            )

        if recs_df.empty:
            return jsonify({
                'status': 'empty',
                'message': 'No matching restaurants found for the specified preferences.',
                'results': []
            })

        results = []
        for _, row in recs_df.iterrows():
            orig_match = clean_df[
                (clean_df['Restaurant Name'] == row['Restaurant Name']) &
                (clean_df['Locality'] == row['Locality'])
            ]
            country_val = orig_match['Country'].values[0] if not orig_match.empty else "N/A"
            currency_val = orig_match['Currency'].values[0] if not orig_match.empty else ""

            match_pct = int(round(float(row['Match_Score']) * 100))
            if match_pct > 99:
                match_pct = 99

            results.append({
                'restaurant_name': row['Restaurant Name'],
                'cuisines': row['Cuisines'],
                'aggregate_rating': float(row['Aggregate rating']),
                'match_score_pct': f"{match_pct}%",
                'match_score_val': match_pct,
                'city': row['City'],
                'country': country_val,
                'locality': row['Locality'],
                'avg_cost_for_two': f"{row['Average Cost for two']} {currency_val}",
                'price_range': int(row['Price range'])
            })

        return jsonify({
            'status': 'success',
            'count': len(results),
            'results': results
        })

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
