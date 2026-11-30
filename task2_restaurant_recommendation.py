"""
================================================================================
Cognifyz Machine Learning Internship - Task 2
Restaurant Recommendation System
================================================================================

Workflow:
1. Collect the restaurant dataset
   - Use the dataset provided by the company (`Dataset .csv`).
2. Preprocess the data
   - Handle missing values, encode categorical variables, handle unrated places,
     and remove duplicate restaurants.
3. Determine user preferences
   - Decide criteria: preferred cuisine(s), price range (1 to 4), city, min rating,
     online delivery, and table booking.
4. Implement Content-Based Filtering
   - Feature engineering, TF-IDF vectorization, cosine similarity, and normalized hybrid scoring.
5. Generate recommendations
   - Return clean ranked restaurants matching user criteria with match scores.
6. Test the system
   - Test across 4 distinct preference profiles + edge case, and validate quality.
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder

# Suppress minor visualization styling warnings for clean output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


# ==============================================================================
# 1. COLLECT THE RESTAURANT DATASET
# ==============================================================================
def step_1_collect_dataset(filepath='Dataset .csv'):
    """
    Step 1: Collect and inspect the dataset provided by the company.
    """
    print("\n" + "=" * 80)
    print("STEP 1: COLLECT THE RESTAURANT DATASET")
    print("=" * 80)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset '{filepath}' not found in current directory.")

    df = pd.read_csv(filepath, encoding='utf-8')
    # Strip any hidden BOM mark or spaces from column names
    df.columns = [c.strip().replace('\ufeff', '') for c in df.columns]

    print(f"[x] Successfully loaded dataset: '{filepath}'")
    print(f"[x] Total Records Collected : {df.shape[0]}")
    print(f"[x] Total Features/Columns   : {df.shape[1]}")
    print(f"[x] Key Columns Present     : 'Restaurant Name', 'City', 'Locality', 'Cuisines',")
    print(f"                             'Average Cost for two', 'Price range', 'Aggregate rating',")
    print(f"                             'Has Table booking', 'Has Online delivery', 'Votes'")
    return df


# ==============================================================================
# 2. PREPROCESS THE DATA
# ==============================================================================
def step_2_preprocess_data(df):
    """
    Step 2: Preprocess the data:
    - Handle missing values
    - Clean and standardize text strings
    - Encode categorical variables
    - Track unrated restaurants (rating == 0.0)
    - Deduplicate identical restaurants (same Name + Locality)
    """
    print("\n" + "=" * 80)
    print("STEP 2: PREPROCESS THE DATA")
    print("=" * 80)

    df_clean = df.copy()

    # 1. Handle missing values
    missing_cuisines = df_clean['Cuisines'].isna().sum()
    print(f"[x] Handling missing values: Found {missing_cuisines} missing entries in 'Cuisines'.")
    df_clean['Cuisines'] = df_clean['Cuisines'].fillna('Unknown')

    # Standardize string formats
    string_cols = ['Restaurant Name', 'City', 'Locality', 'Cuisines', 'Has Table booking', 'Has Online delivery']
    for col in string_cols:
        df_clean[col] = df_clean[col].astype(str).str.strip()

    # 2. Categorical Encoding (Label Encoding for binary & category attributes)
    label_enc = LabelEncoder()
    df_clean['Table_Booking_Code'] = label_enc.fit_transform(df_clean['Has Table booking'].str.lower())
    df_clean['Online_Delivery_Code'] = label_enc.fit_transform(df_clean['Has Online delivery'].str.lower())
    print(f"[x] Categorical variables encoded: 'Has Table booking', 'Has Online delivery' mapped to binary codes.")

    # 3. Track unrated restaurants
    unrated_mask = df_clean['Aggregate rating'] == 0.0
    unrated_count = unrated_mask.sum()
    print(f"[x] Unrated restaurants flagged: {unrated_count} places have rating = 0.0 ({(unrated_count/len(df_clean))*100:.2f}%)")
    df_clean['Is_Rated'] = ~unrated_mask

    # 4. Remove duplicate restaurant entries
    duplicates = df_clean.duplicated(subset=['Restaurant Name', 'Locality']).sum()
    print(f"[x] Deduplication: Detected {duplicates} duplicates on ['Restaurant Name', 'Locality'].")
    df_clean = df_clean.drop_duplicates(subset=['Restaurant Name', 'Locality']).reset_index(drop=True)
    print(f"[x] Cleaned unique restaurant records: {df_clean.shape[0]}")

    return df_clean


# ==============================================================================
# 3. DETERMINE USER PREFERENCES
# ==============================================================================
def step_3_determine_user_preferences(
    cuisines,
    price_range=None,
    city=None,
    min_rating=0.0,
    has_online_delivery=None,
    has_table_booking=None,
    exclude_unrated=True
):
    """
    Step 3: Define and validate user preference criteria.
    """
    preference_profile = {
        'cuisines': cuisines.strip(),
        'price_range': price_range,
        'city': city.strip() if city else None,
        'min_rating': float(min_rating),
        'has_online_delivery': has_online_delivery,
        'has_table_booking': has_table_booking,
        'exclude_unrated': exclude_unrated
    }
    return preference_profile


# ==============================================================================
# 4. IMPLEMENT CONTENT-BASED FILTERING
# ==============================================================================
def step_4_build_content_filtering_engine(df):
    """
    Step 4: Build content-based representation using TF-IDF over restaurant features:
    Cuisines (weighted) + City + Locality + Price Tier + Delivery + Booking.
    """
    print("\n" + "=" * 80)
    print("STEP 4: IMPLEMENT CONTENT-BASED FILTERING (TF-IDF & COSINE SIMILARITY)")
    print("=" * 80)

    def create_feature_document(row):
        # Double the cuisines to give primary importance to food taste
        c_text = str(row['Cuisines']).lower().replace(',', ' ')
        city_text = str(row['City']).lower().replace(' ', '_')
        loc_text = str(row['Locality']).lower().replace(' ', '_')
        price_tag = f"price_tier_{row['Price range']}"
        delivery_tag = "has_delivery" if str(row['Has Online delivery']).lower() == 'yes' else "no_delivery"
        booking_tag = "has_booking" if str(row['Has Table booking']).lower() == 'yes' else "no_booking"

        return f"{c_text} {c_text} {city_text} {loc_text} {price_tag} {delivery_tag} {booking_tag}"

    df['feature_document'] = df.apply(create_feature_document, axis=1)

    # Initialize TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english', token_pattern=r'(?u)\b[\w-]+\b')
    tfidf_matrix = vectorizer.fit_transform(df['feature_document'])

    print(f"[x] TF-IDF Matrix successfully constructed: {tfidf_matrix.shape}")
    print(f"[x] Feature dimensions: {tfidf_matrix.shape[0]} restaurants x {tfidf_matrix.shape[1]} vocabulary features")
    return vectorizer, tfidf_matrix


# ==============================================================================
# 5. GENERATE RECOMMENDATIONS
# ==============================================================================
def step_5_generate_recommendations(
    preferences,
    df,
    vectorizer,
    tfidf_matrix,
    top_n=5,
    similarity_weight=0.70,
    rating_weight=0.30
):
    """
    Step 5: Generate recommendations matching user preferences.
    Uses Cosine Similarity + Normalized Rating + Strict Budget/Rating Constraints.
    """
    candidates = df.copy()

    # 1. Apply hard user filters
    if preferences.get('exclude_unrated', True):
        candidates = candidates[candidates['Is_Rated'] == True]

    # Rating filter: minimum and maximum bounds
    if preferences.get('min_rating') is not None and preferences.get('min_rating', 0.0) > 0.0:
        candidates = candidates[candidates['Aggregate rating'] >= preferences['min_rating']]

    if preferences.get('max_rating') is not None:
        candidates = candidates[candidates['Aggregate rating'] <= preferences['max_rating']]

    # Budget / Cost filtering (Strict direct rupee amounts or price range)
    if preferences.get('min_cost') is not None:
        candidates = candidates[candidates['Average Cost for two'] >= preferences['min_cost']]

    if preferences.get('max_cost') is not None:
        candidates = candidates[candidates['Average Cost for two'] <= preferences['max_cost']]

    # Strict Price Tier filtering if specified
    if preferences.get('price_range') is not None and preferences.get('price_range') not in ['Any', '']:
        target_pr = int(preferences['price_range'])
        # If user explicitly selected a price tier, strictly enforce it
        candidates = candidates[candidates['Price range'] == target_pr]

    if preferences.get('city'):
        candidates = candidates[candidates['City'].str.lower() == preferences['city'].lower()]

    if preferences.get('has_online_delivery') is not None:
        target_del = 'Yes' if preferences['has_online_delivery'] else 'No'
        candidates = candidates[candidates['Has Online delivery'].str.lower() == target_del.lower()]

    if preferences.get('has_table_booking') is not None:
        target_tb = 'Yes' if preferences['has_table_booking'] else 'No'
        candidates = candidates[candidates['Has Table booking'].str.lower() == target_tb.lower()]

    # Handle edge case: No candidates match the criteria
    if candidates.empty:
        return pd.DataFrame()

    # 2. Convert user preference into query feature string
    q_cuisines = preferences['cuisines'].lower().replace(',', ' ')
    q_city = preferences['city'].lower().replace(' ', '_') if preferences.get('city') else ""
    q_price = f"price_tier_{preferences['price_range']}" if preferences.get('price_range') else ""
    q_delivery = "has_delivery" if preferences.get('has_online_delivery') else ""
    q_booking = "has_booking" if preferences.get('has_table_booking') else ""

    user_query = f"{q_cuisines} {q_cuisines} {q_city} {q_price} {q_delivery} {q_booking}".strip()

    # Transform query to TF-IDF space
    user_vector = vectorizer.transform([user_query])

    # Subset candidate TF-IDF matrix
    cand_indices = candidates.index.tolist()
    cand_tfidf = tfidf_matrix[cand_indices]

    # Compute Cosine Similarity
    sim_scores = cosine_similarity(user_vector, cand_tfidf).flatten()
    norm_sim = np.clip(sim_scores, 0.0, 1.0)

    # Normalize customer ratings (0.0 to 5.0 -> 0.0 to 1.0)
    norm_ratings = candidates['Aggregate rating'].values / 5.0

    # Price alignment multiplier
    if preferences.get('price_range') is not None:
        p_diff = np.abs(candidates['Price range'].values - preferences['price_range'])
        price_factor = np.where(p_diff == 0, 1.0, np.where(p_diff == 1, 0.8, 0.5))
    else:
        price_factor = 1.0

    # Composite Hybrid Match Score: 70% content similarity + 30% customer rating
    final_score = (similarity_weight * norm_sim * price_factor) + (rating_weight * norm_ratings)

    # Attach metrics
    results = candidates.copy()
    results['Similarity_Score'] = np.round(norm_sim, 4)
    results['Match_Score'] = np.round(final_score, 4)

    # Sort descending
    ranked = results.sort_values(by=['Match_Score', 'Aggregate rating', 'Votes'], ascending=False).head(top_n)

    output_columns = [
        'Restaurant Name',
        'City',
        'Locality',
        'Cuisines',
        'Average Cost for two',
        'Price range',
        'Aggregate rating',
        'Votes',
        'Similarity_Score',
        'Match_Score'
    ]

    return ranked[output_columns].reset_index(drop=True)


# ==============================================================================
# 6. TEST THE SYSTEM & CHECK QUALITY
# ==============================================================================
def step_6_test_system(df, vectorizer, tfidf_matrix):
    """
    Step 6: Test the system with 4 distinct user preference scenarios + edge case,
    and display recommendations and quality validation.
    """
    print("\n" + "=" * 80)
    print("STEP 6: TEST THE SYSTEM & CHECK RECOMMENDATION QUALITY")
    print("=" * 80)

    test_scenarios = [
        (
            "Scenario 1: Budget Cafe & Bakery in New Delhi",
            step_3_determine_user_preferences(
                cuisines="Cafe, Bakery, Fast Food",
                price_range=1,
                city="New Delhi",
                min_rating=3.5,
                exclude_unrated=True
            )
        ),
        (
            "Scenario 2: Mid-Range Italian & Pizza with Delivery",
            step_3_determine_user_preferences(
                cuisines="Italian, Pizza, Continental",
                price_range=2,
                min_rating=4.0,
                has_online_delivery=True,
                exclude_unrated=True
            )
        ),
        (
            "Scenario 3: Luxury European Fine-Dining with Table Booking",
            step_3_determine_user_preferences(
                cuisines="French, European, Contemporary",
                price_range=4,
                min_rating=4.0,
                has_table_booking=True,
                exclude_unrated=True
            )
        ),
        (
            "Scenario 4: Multi-Cuisine Pan-Asian in Gurgaon",
            step_3_determine_user_preferences(
                cuisines="Chinese, Thai, Asian, Japanese",
                price_range=3,
                city="Gurgaon",
                min_rating=3.8,
                exclude_unrated=True
            )
        ),
        (
            "Scenario 5: Edge Case - Extreme Unmatched Filters",
            step_3_determine_user_preferences(
                cuisines="Tibetan, Nepalese",
                price_range=4,
                city="Noida",
                min_rating=4.9,
                exclude_unrated=True
            )
        )
    ]

    all_results = {}

    for name, pref in test_scenarios:
        print("\n" + "-" * 80)
        print(f"TEST: {name}")
        print(f"Criteria: {pref}")
        print("-" * 80)

        recs = step_5_generate_recommendations(
            preferences=pref,
            df=df,
            vectorizer=vectorizer,
            tfidf_matrix=tfidf_matrix,
            top_n=5
        )

        if recs.empty:
            print("[!] No matching restaurants found for these criteria. (Handled gracefully)")
            continue

        all_results[name] = recs

        # Print top picks
        for idx, r in recs.iterrows():
            print(f"  #{idx+1} | {r['Restaurant Name']} ({r['City']} - {r['Locality']})")
            print(f"       Cuisines    : {r['Cuisines']}")
            print(f"       Price Tier  : {r['Price range']} (Cost for two: {r['Average Cost for two']})")
            print(f"       Rating      : {r['Aggregate rating']} / 5.0 ({r['Votes']} votes)")
            print(f"       Similarity  : {r['Similarity_Score']:.4f} | Final Match Score: {r['Match_Score']:.4f}")

        # Quality Check
        target_c_list = [c.strip().lower() for c in pref['cuisines'].split(',')]
        c_matches = sum(any(tok in c_str.lower() for tok in target_c_list) for c_str in recs['Cuisines'])
        print(f"\n  [Quality Check] Cuisine match: {c_matches}/{len(recs)} ({c_matches/len(recs)*100:.0f}%) | "
              f"Rating check: {'PASS' if (recs['Aggregate rating'] >= pref['min_rating']).all() else 'FAIL'}")

    return all_results


# ==============================================================================
# FINAL OUTPUT: VISUAL SUMMARY
# ==============================================================================
def generate_final_output_chart(all_results, df, output_path='task2_recommendation_summary.png'):
    """
    Generates final visual summary showing cuisine distribution, price vs rating,
    and recommendation match scores for user test cases.
    """
    print("\n" + "=" * 80)
    print("FINAL OUTPUT: VISUAL SUMMARY CHART")
    print("=" * 80)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # 1. Top 10 Cuisines in Dataset
    cuisine_counts = df['Cuisines'].str.split(', ').explode().value_counts().head(10)
    sns.barplot(x=cuisine_counts.values, y=cuisine_counts.index, hue=cuisine_counts.index, legend=False, palette='mako', ax=axes[0, 0])
    axes[0, 0].set_title("Top 10 Most Common Cuisines in Dataset", fontsize=11, fontweight='bold')
    axes[0, 0].set_xlabel("Number of Restaurants")
    axes[0, 0].set_ylabel("Cuisine")

    # 2. Mean Rating by Price Range
    rated_df = df[df['Is_Rated'] == True]
    price_avg = rated_df.groupby('Price range')['Aggregate rating'].mean().reset_index()
    sns.barplot(data=price_avg, x='Price range', y='Aggregate rating', hue='Price range', legend=False, palette='crest', ax=axes[0, 1])
    axes[0, 1].set_title("Average Customer Rating by Price Tier (Rated)", fontsize=11, fontweight='bold')
    axes[0, 1].set_xlabel("Price Range (1: Budget to 4: Luxury)")
    axes[0, 1].set_ylabel("Mean Rating (1 - 5)")
    axes[0, 1].set_ylim(0, 5)
    for p in axes[0, 1].patches:
        h = p.get_height()
        axes[0, 1].annotate(f"{h:.2f}", (p.get_x() + p.get_width() / 2., h),
                            ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontweight='bold')

    # 3 & 4. Comparative Recommendation Match Scores across Queries
    rows = []
    for q_title, q_df in all_results.items():
        if not q_df.empty:
            top_3 = q_df.head(3).copy()
            top_3['Scenario'] = q_title.split(':')[0]
            rows.append(top_3)

    if rows:
        combined = pd.concat(rows, ignore_index=True)

        # Match Scores
        sns.barplot(data=combined, x='Match_Score', y='Restaurant Name', hue='Scenario', dodge=False, palette='Set2', ax=axes[1, 0])
        axes[1, 0].set_title("Top Recommendation Match Scores per Scenario", fontsize=11, fontweight='bold')
        axes[1, 0].set_xlabel("Match Score (Similarity 70% + Rating 30%)")
        axes[1, 0].set_ylabel("Recommended Restaurant")
        axes[1, 0].legend(title='Scenario', loc='lower right', fontsize=8)

        # Ratings
        sns.barplot(data=combined, x='Aggregate rating', y='Restaurant Name', hue='Scenario', dodge=False, palette='Set2', ax=axes[1, 1])
        axes[1, 1].set_title("Customer Ratings of Top Recommendations", fontsize=11, fontweight='bold')
        axes[1, 1].set_xlabel("Aggregate Rating (out of 5.0)")
        axes[1, 1].set_ylabel("")
        axes[1, 1].set_xlim(0, 5)
        axes[1, 1].legend(title='Scenario', loc='lower right', fontsize=8)

    plt.suptitle("Restaurant Recommendation Workflow Summary", fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[x] Visual Summary Chart saved as: '{output_path}'")


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
def main():
    # 1. Collect
    df_raw = step_1_collect_dataset('Dataset .csv')

    # 2. Preprocess
    df_clean = step_2_preprocess_data(df_raw)

    # 3 & 4. Implement Content-Based Filtering
    vectorizer, tfidf_matrix = step_4_build_content_filtering_engine(df_clean)

    # 5 & 6. Test the system & generate recommendations
    test_results = step_6_test_system(df_clean, vectorizer, tfidf_matrix)

    # Final Output
    generate_final_output_chart(test_results, df_clean, 'task2_recommendation_summary.png')
    print("\n[x] Workflow execution finished successfully!")


if __name__ == '__main__':
    main()
