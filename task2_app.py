"""
================================================================================
Task 2: Restaurant Recommendation System - Web Backend (task2_app.py)
================================================================================

Comprehensive Multi-Country, Currency-Aware Recommendation & Filtering Engine:
1. Multi-Currency Aware Budget Filtering:
   - When filtering across "All Countries" (Global), a budget range in rupees (₹)
     is converted into the universal `Price range` tiers (1 to 4) standardized by the dataset,
     ensuring restaurants from United States, United Kingdom, UAE, Australia, etc.
     are included rather than eliminated by numerical currency mismatch.
   - When filtering specifically for India, exact rupee values are checked.
2. Unbiased Cuisine Scoring:
   - When user leaves cuisine optional/blank, all cuisines are treated equally without
     favoring any single region.
3. Country diversity:
   - When "All Countries" is selected, top recommendations represent diverse global
     destinations matching the user's budget tier and rating criteria.
"""

import re
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np

from task2_restaurant_recommendation import (
    step_1_collect_dataset,
    step_2_preprocess_data,
    step_4_build_content_filtering_engine,
    step_5_generate_recommendations
)

app = Flask(__name__)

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

clean_df['Country'] = clean_df['Country Code'].map(COUNTRY_CODE_MAP).fillna('Other')

vectorizer, tfidf_matrix = step_4_build_content_filtering_engine(clean_df)

countries_list = sorted([c for c in clean_df['Country'].unique() if c])
all_cities = sorted([c for c in clean_df['City'].dropna().unique() if c])

country_cities_map = {}
for ctry in countries_list:
    country_cities_map[ctry] = sorted(clean_df[clean_df['Country'] == ctry]['City'].dropna().unique().tolist())

city_restaurants_map = {}
for city in all_cities:
    city_restaurants_map[city] = sorted(clean_df[clean_df['City'] == city]['Restaurant Name'].dropna().unique().tolist())

all_cuisines_set = set()
for c_entry in clean_df['Cuisines'].dropna():
    for item in str(c_entry).split(','):
        val = item.strip()
        if val and val.lower() != 'unknown':
            all_cuisines_set.add(val)
popular_cuisines = sorted(list(all_cuisines_set))

print(f"[*] Engine Ready: {len(clean_df)} restaurants, {len(countries_list)} countries, {len(all_cities)} cities.")


def convert_inr_budget_to_price_tiers(min_cost, max_cost):
    """
    Maps an INR budget range into standardized Dataset .csv Price range tiers (1 to 4).
    Dataset India distribution:
      Tier 1: <= 350 Rs
      Tier 2: 350 - 750 Rs
      Tier 3: 750 - 1500 Rs
      Tier 4: > 1500 Rs
    """
    tiers = set()
    
    # If no budget given, all tiers acceptable
    if min_cost is None and max_cost is None:
        return [1, 2, 3, 4]
        
    low = min_cost if min_cost is not None else 0
    high = max_cost if max_cost is not None else 100000

    if low <= 400 and high >= 50:
        tiers.add(1)
    if low <= 800 and high >= 350:
        tiers.add(2)
    if low <= 1600 and high >= 750:
        tiers.add(3)
    if high >= 1400:
        tiers.add(4)
        
    return sorted(list(tiers)) if tiers else [1, 2, 3, 4]


def parse_natural_language_query(text):
    text_lower = text.lower()
    extracted = {
        'cuisines': '',
        'city': '',
        'country': '',
        'price_range': None,
        'min_cost': None,
        'max_cost': None,
        'min_rating': None,
        'max_rating': None
    }

    # 1. Budget parsing
    range_match = re.search(r'(?:between|from)?\s*(?:₹|rs\.?)?\s*([0-9]{2,5})\s*(?:to|-|and)\s*(?:₹|rs\.?)?\s*([0-9]{2,5})', text_lower)
    if range_match:
        val1 = int(range_match.group(1))
        val2 = int(range_match.group(2))
        extracted['min_cost'] = min(val1, val2)
        extracted['max_cost'] = max(val1, val2)
    else:
        under_match = re.search(r'(?:below|under|less\s+than|upto|up\s+to|max|budget\s+is|budget\s+of|budget)\s*(?:₹|rs\.?)?\s*([0-9]{2,5})', text_lower)
        if under_match:
            extracted['max_cost'] = int(under_match.group(1))
        else:
            above_match = re.search(r'(?:above|more\s+than|min|at\s+least)\s*(?:₹|rs\.?)?\s*([0-9]{2,5})', text_lower)
            if above_match:
                extracted['min_cost'] = int(above_match.group(1))
            else:
                standalone_match = re.search(r'(?:₹|rs\.?)\s*([0-9]{2,5})', text_lower)
                if not standalone_match:
                    standalone_match = re.search(r'([0-9]{2,5})\s*(?:₹|rs\.?|rupees?)', text_lower)
                if standalone_match:
                    extracted['max_cost'] = int(standalone_match.group(1))

    tier_match = re.search(r'(?:tier|price\s*range)\s*([1-4])\b', text_lower)
    if tier_match:
        extracted['price_range'] = int(tier_match.group(1))

    # 2. Rating parsing
    below_rating = re.search(r'(?:below|under|less\s+than|max|upto)\s*([0-4](?:\.[0-9])?)\s*(?:stars?|rating)?', text_lower)
    if below_rating:
        val = float(below_rating.group(1))
        if val <= 5.0:
            extracted['max_rating'] = val

    above_rating = re.search(r'(?:above|more\s+than|at\s+least|min)\s*([0-4](?:\.[0-9])?)\s*(?:stars?|rating)?', text_lower)
    if above_rating:
        val = float(above_rating.group(1))
        if val <= 5.0:
            extracted['min_rating'] = val

    if extracted['min_rating'] is None and extracted['max_rating'] is None:
        plus_rating = re.search(r'([0-4](?:\.[0-9])?)\s*(?:\+|or\s+above)\s*(?:stars?|rating)?', text_lower)
        if plus_rating:
            extracted['min_rating'] = float(plus_rating.group(1))
        else:
            general_rating = re.search(r'(?:rating|stars?)\s*(?:of|is|:)?\s*([0-4](?:\.[0-9])?)', text_lower)
            if general_rating:
                extracted['min_rating'] = float(general_rating.group(1))
            elif any(p in text_lower for p in ['highly rated', 'high rating', 'top rated', 'best rating', 'best rated']):
                extracted['min_rating'] = 4.0

    # 3. Detect City
    if 'bengaluru' in text_lower or 'bangalore' in text_lower:
        extracted['city'] = 'Bangalore'
    else:
        for c in all_cities:
            if re.search(r'\b' + re.escape(c.lower()) + r'\b', text_lower):
                extracted['city'] = c
                break

    # 4. Detect Country
    for ctry in countries_list:
        if re.search(r'\b' + re.escape(ctry.lower()) + r'\b', text_lower):
            extracted['country'] = ctry
            break

    # 5. Detect Cuisines
    detected_cuisines = []
    for cuisine in popular_cuisines:
        if re.search(r'\b' + re.escape(cuisine.lower()) + r'\b', text_lower):
            detected_cuisines.append(cuisine)

    if detected_cuisines:
        extracted['cuisines'] = ', '.join(detected_cuisines)
    else:
        cleaned = re.sub(
            r'\b(i|want|need|show|any|find|restaurants?|place|places|food|in|with|budget|cost|between|to|and|below|under|above|rating|stars?|less|more|than|tier|price|range|rs|rupees?|₹)\b',
            ' ',
            text_lower
        )
        cleaned = re.sub(r'\b\d+(\.\d+)?\b', ' ', cleaned)
        remaining = ' '.join(cleaned.split()).strip()
        extracted['cuisines'] = remaining.title() if remaining else ''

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
    try:
        data = request.get_json() or {}

        nl_query = data.get('natural_query', '').strip()
        parsed_nl = parse_natural_language_query(nl_query) if nl_query else {}

        cuisines = data.get('cuisines') or parsed_nl.get('cuisines') or ''
        country = data.get('country') or parsed_nl.get('country') or ''
        city = data.get('city') or parsed_nl.get('city') or ''
        selected_restaurant = data.get('selected_restaurant', '').strip()

        if city.lower() == 'bengaluru':
            city = 'Bangalore'

        # Budget parsing
        min_cost = data.get('min_cost')
        max_cost = data.get('max_cost')
        if min_cost is None:
            min_cost = parsed_nl.get('min_cost')
        if max_cost is None:
            max_cost = parsed_nl.get('max_cost')

        # Price range tier
        price_range = data.get('price_range')
        if price_range in [None, '', 'Any']:
            price_range = parsed_nl.get('price_range')
        else:
            try:
                price_range = int(price_range)
            except:
                price_range = None

        # Rating filtering
        min_rating = data.get('min_rating')
        if min_rating in [None, '']:
            min_rating = parsed_nl.get('min_rating')
        else:
            try:
                min_rating = float(min_rating)
            except:
                min_rating = None

        max_rating = data.get('max_rating')
        if max_rating in [None, '']:
            max_rating = parsed_nl.get('max_rating')
        else:
            try:
                max_rating = float(max_rating)
            except:
                max_rating = None

        top_n = int(data.get('top_n', 20))

        candidates = clean_df.copy()

        # 1. Country & City filtering
        is_global = (not country or country.lower() == 'all')
        if not is_global:
            candidates = candidates[candidates['Country'].str.lower() == country.lower()]

        if city:
            candidates = candidates[candidates['City'].str.lower() == city.lower()]

        # 2. Specific restaurant anchor
        if selected_restaurant:
            rest_matches = candidates[candidates['Restaurant Name'].str.lower() == selected_restaurant.lower()]
            if not rest_matches.empty:
                anchor = rest_matches.iloc[0]
                if not cuisines:
                    cuisines = anchor['Cuisines']

        # 3. Budget / Cost filtering (Multi-Currency Aware)
        # If user is filtering globally across all countries, budget in ₹ maps to price tiers (1 to 4)
        # so US, UK, UAE, etc. are NOT eliminated by currency unit difference!
        if is_global:
            if price_range is not None:
                candidates = candidates[candidates['Price range'] == int(price_range)]
            elif min_cost is not None or max_cost is not None:
                valid_tiers = convert_inr_budget_to_price_tiers(min_cost, max_cost)
                candidates = candidates[candidates['Price range'].isin(valid_tiers)]
        else:
            # If specific country like India is chosen, apply numerical cost filter
            if country.lower() == 'india':
                if min_cost is not None:
                    candidates = candidates[candidates['Average Cost for two'] >= float(min_cost)]
                if max_cost is not None:
                    candidates = candidates[candidates['Average Cost for two'] <= float(max_cost)]
            else:
                # For non-India countries with their own currencies, use Price range mapping
                if price_range is not None:
                    candidates = candidates[candidates['Price range'] == int(price_range)]

        # 4. Strict Rating filtering
        if min_rating is not None and float(min_rating) > 0.0:
            candidates = candidates[candidates['Aggregate rating'] >= float(min_rating)]
        if max_rating is not None:
            candidates = candidates[candidates['Aggregate rating'] <= float(max_rating)]

        if candidates.empty:
            return jsonify({
                'status': 'empty',
                'message': 'No matching restaurants found in Dataset .csv for the specified criteria.',
                'results': []
            })

        # 5. Content-Based TF-IDF Recommendation
        # When cuisine is given, compute cosine similarity to user cuisine.
        # When cuisine is empty / all, sort by rating and diversity across countries.
        if cuisines.strip():
            preferences = {
                'cuisines': cuisines,
                'price_range': None,
                'city': None,
                'min_rating': None,
                'max_rating': None,
                'has_online_delivery': None,
                'has_table_booking': None,
                'exclude_unrated': False
            }

            recs_df = step_5_generate_recommendations(
                preferences=preferences,
                df=candidates,
                vectorizer=vectorizer,
                tfidf_matrix=tfidf_matrix,
                top_n=top_n * 2
            )
        else:
            # Neutral global query: score purely on customer rating quality
            recs_df = candidates.sort_values(by=['Aggregate rating', 'Votes'], ascending=False).head(top_n * 2).copy()
            recs_df['Similarity_Score'] = 0.85
            recs_df['Match_Score'] = (0.35 * 0.85) + (0.65 * (recs_df['Aggregate rating'] / 5.0))

        if recs_df.empty:
            recs_df = candidates.sort_values(by=['Aggregate rating', 'Votes'], ascending=False).head(top_n).copy()
            recs_df['Similarity_Score'] = 0.50
            recs_df['Match_Score'] = recs_df['Aggregate rating'] / 5.0

        # If user searched globally with All Countries, ensure diverse international representation in top picks
        if is_global and len(candidates['Country'].unique()) > 1:
            # Group by Country to give balanced top picks from different countries
            diverse_list = []
            grouped = recs_df.groupby('Country', sort=False)
            max_per_country = max(2, top_n // len(grouped))
            for _, group in grouped:
                diverse_list.append(group.head(max_per_country))
            recs_df = pd.concat(diverse_list).sort_values(by=['Match_Score', 'Aggregate rating'], ascending=False).head(top_n)
        else:
            recs_df = recs_df.head(top_n)

        results = []
        for _, row in recs_df.iterrows():
            orig_match = clean_df[
                (clean_df['Restaurant Name'] == row['Restaurant Name']) &
                (clean_df['Locality'] == row['Locality'])
            ]
            country_val = orig_match['Country'].values[0] if not orig_match.empty else "N/A"
            currency_val = orig_match['Currency'].values[0] if not orig_match.empty else ""

            match_score_val = row.get('Match_Score', 0.7)
            match_pct = int(round(float(match_score_val) * 100))
            if match_pct > 99:
                match_pct = 99
            elif match_pct < 25:
                match_pct = 25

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
                'raw_cost': float(row['Average Cost for two']),
                'price_range': int(row['Price range'])
            })

        return jsonify({
            'status': 'success',
            'count': len(results),
            'applied_filters': {
                'min_cost': min_cost,
                'max_cost': max_cost,
                'min_rating': min_rating,
                'max_rating': max_rating,
                'city': city or 'All Cities',
                'country': country or 'All Countries',
                'cuisines': cuisines or 'All Cuisines'
            },
            'results': results
        })

    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)
