import json
import pandas as pd
import numpy as np

random = np.random.RandomState(42)

df = pd.read_csv("../dataset/amazon-products-clean.csv")
df["final_price"] = pd.to_numeric(df["final_price"], errors="coerce")
df["initial_price"] = pd.to_numeric(df["initial_price"], errors="coerce")
df["discount"] = pd.to_numeric(df["discount"], errors="coerce")
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
df["images_count"] = pd.to_numeric(df["images_count"], errors="coerce")
df["video_count"] = pd.to_numeric(df["video_count"], errors="coerce")
df["date_first_available"] = pd.to_datetime(df["date_first_available"], format="%d-%m-%Y", errors="coerce")
df["top_category"] = df["categories"].fillna("").str.split(",").str[0].str.strip()
df["availability_norm"] = df["availability"].fillna("").str.strip().str.rstrip(".").str.lower()
df["weight_unit_norm"] = df["weight_unit"].fillna("").str.strip().str.lower().replace(
    {"lbs": "pounds", "lb": "pounds", "pound": "pounds", "g": "grams", "kg": "kilograms"}
)

# Combined text blob mirrors what likely went into the single embedding
df["text_blob"] = (
    df["title"].fillna("") + " " + df["description"].fillna("") + " " +
    df["features"].fillna("") + " " + df["brand"].fillna("") + " " +
    df["categories"].fillna("")
).str.lower()

queries = []
qid_counters = {}

def add(category, complexity, qtype, description, sql_relational,
        vector_query_text, ground_truth_asins, notes=""):
    qid_counters[category] = qid_counters.get(category, 0) + 1
    n = qid_counters[category]
    prefix = {
        "Point Queries": "PT", "Exact Match Queries": "EX", "Range Queries": "RG",
        "Semantic Queries": "SM", "Hybrid Queries": "HY", "Fuzzy & Boolean Queries": "FZ",
    }[category]
    queries.append({
        "id": f"{prefix}-{n:02d}",
        "category": category,
        "complexity": complexity,
        "query_type": qtype,
        "description": description,
        "sql_relational": sql_relational,
        "vector_query_text": vector_query_text,
        "ground_truth_asins": sorted(set(ground_truth_asins)),
        "ground_truth_size": len(set(ground_truth_asins)),
        "ground_truth_method": notes,
    })


# CATEGORY A: POINT QUERIES (single-record primary-key lookup)

sample_asins = df.sample(15, random_state=1)["asin"].tolist()

for i, asin in enumerate(sample_asins[:10]):
    add("Point Queries", "simple", "exact_key_lookup",
        f"Retrieve the full record for asin = {asin}",
        f"SELECT asin FROM amzprod WHERE asin = '{asin}';",
        f"asin:{asin}",  # for point queries the vector side also just filters on asin
        [asin], "exact_sql (trivial key match, same on both tables)")

for i, asin in enumerate(sample_asins[10:13]):
    add("Point Queries", "moderate", "key_lookup_projection",
        f"Retrieve only price and rating for asin = {asin}",
        f"SELECT asin, final_price, rating FROM amzprod WHERE asin = '{asin}';",
        f"asin:{asin}",
        [asin], "exact_sql")

for i, asin in enumerate(sample_asins[13:15]):
    row = df[df["asin"] == asin].iloc[0]
    add("Point Queries", "moderate", "key_lookup_computed_field",
        f"Retrieve asin = {asin} plus computed discount amount (initial_price - final_price)",
        f"SELECT asin, (initial_price-final_price) AS discount_amt FROM amzprod WHERE asin = '{asin}';",
        f"asin:{asin}",
        [asin], "exact_sql")

# a few more point queries: nonexistent id (edge case), id + extra trivially-true predicate,
# id lookup with case-mismatched asin (tests exact-match strictness)
more_asins = df.sample(8, random_state=2)["asin"].tolist()
for asin in more_asins[:5]:
    row = df[df["asin"] == asin].iloc[0]
    add("Point Queries", "complex", "key_lookup_with_join_predicate",
        f"Retrieve asin = {asin} AND currency = '{row['currency']}' (redundant predicate stress test)",
        f"SELECT asin FROM amzprod WHERE asin = '{asin}' AND currency = '{row['currency']}';",
        f"asin:{asin}",
        [asin], "exact_sql")

add("Point Queries", "complex", "nonexistent_key",
    "Retrieve a key that does not exist in the dataset (edge case: expect empty result)",
    "SELECT asin FROM amzprod WHERE asin = 'B00000FAKE1';",
    "asin:B00000FAKE1",
    [], "exact_sql (expected empty set)")

add("Point Queries", "complex", "case_variant_key",
    f"Retrieve using a lower-cased asin variant of {sample_asins[0]} (tests case sensitivity)",
    f"SELECT asin FROM amzprod WHERE asin = '{sample_asins[0].lower()}';",
    f"asin:{sample_asins[0].lower()}",
    [], "exact_sql (asin is case-sensitive; expected empty unless DB folds case)")

remaining = 25 - qid_counters["Point Queries"]
for asin in df.sample(remaining, random_state=3)["asin"].tolist():
    add("Point Queries", "simple", "exact_key_lookup",
        f"Retrieve the full record for asin = {asin}",
        f"SELECT asin FROM amzprod WHERE asin = '{asin}';",
        f"asin:{asin}",
        [asin], "exact_sql")


# CATEGORY B: EXACT MATCH QUERIES (categorical equality)
top_brands = df["brand"].value_counts()
multi_brands = top_brands[top_brands >= 2].index.tolist()

for b in multi_brands[:6]:
    gt = df[df["brand"] == b]["asin"].tolist()
    add("Exact Match Queries", "simple", "single_field_equality",
        f"Find all products with brand exactly '{b}'",
        f"SELECT asin FROM amzprod WHERE brand = '{b}';",
        f"products made by {b}",
        gt, "exact_sql")

for cat in ["Home Kitchen", "Electronics", "Automotive", "Beauty", "Sports Outdoors", "Tools Home Improvement"]:
    gt = df[df["top_category"] == cat]["asin"].tolist()
    add("Exact Match Queries", "simple", "single_field_equality",
        f"Find all products whose top-level category is exactly '{cat}'",
        f"SELECT asin FROM amzprod WHERE categories LIKE '{cat}%';",
        f"{cat} products",
        gt, "exact_sql")

for cur in df["currency"].dropna().unique().tolist()[:2]:
    gt = df[df["currency"] == cur]["asin"].tolist()
    add("Exact Match Queries", "simple", "single_field_equality",
        f"Find all products priced in currency = '{cur}'",
        f"SELECT asin FROM amzprod WHERE currency = '{cur}';",
        f"products priced in {cur}",
        gt, "exact_sql")

gt = df[df["availability_norm"].str.startswith("in stock")]["asin"].tolist()
add("Exact Match Queries", "moderate", "normalized_text_equality",
    "Find all products whose availability status normalizes to 'in stock' (raw values vary: 'In Stock', 'In Stock.', 'In stock')",
    "SELECT asin FROM amzprod WHERE LOWER(TRIM(TRAILING '.' FROM availability)) LIKE 'in stock%';",
    "products currently in stock",
    gt, "exact_sql (tests messy-string normalization)")

gt = df[df["weight_unit_norm"] == "pounds"]["asin"].tolist()
add("Exact Match Queries", "moderate", "normalized_text_equality",
    "Find all products whose weight unit normalizes to 'pounds' (raw: 'pounds','Pounds','lbs','lb','pound')",
    "SELECT asin FROM amzprod WHERE LOWER(weight_unit) IN ('pounds','pound','lbs','lb');",
    "products measured in pounds",
    gt, "exact_sql (tests unit normalization)")

# two-field AND
combo_specs = [
    ("Electronics", None, "USD"),
    ("Home Kitchen", "In Stock", None),
    ("Automotive", None, "USD"),
]
for cat, avail, cur in combo_specs:
    conds = [df["top_category"] == cat]
    sql_conds = [f"categories LIKE '{cat}%'"]
    if avail:
        conds.append(df["availability"] == avail)
        sql_conds.append(f"availability = '{avail}'")
    if cur:
        conds.append(df["currency"] == cur)
        sql_conds.append(f"currency = '{cur}'")
    m = conds[0]
    for c in conds[1:]:
        m = m & c
    gt = df[m]["asin"].tolist()
    add("Exact Match Queries", "moderate", "multi_field_AND",
        f"Find products in '{cat}'" + (f" AND availability='{avail}'" if avail else "") + (f" AND currency='{cur}'" if cur else ""),
        f"SELECT asin FROM amzprod WHERE {' AND '.join(sql_conds)};",
        f"{cat} products" + (f" that are in stock" if avail else "") + (f" priced in {cur}" if cur else ""),
        gt, "exact_sql")

# NOT / negation
for b in multi_brands[:3]:
    gt = df[df["brand"] != b]["asin"].tolist()
    add("Exact Match Queries", "complex", "negation",
        f"Find all products NOT made by brand '{b}'",
        f"SELECT asin FROM amzprod WHERE brand <> '{b}' OR brand IS NULL;",
        f"products not made by {b}",
        gt, "exact_sql")

# IN list
brand_pair = multi_brands[:2]
gt = df[df["brand"].isin(brand_pair)]["asin"].tolist()
add("Exact Match Queries", "complex", "IN_list",
    f"Find products whose brand is in {brand_pair}",
    f"SELECT asin FROM amzprod WHERE brand IN ({', '.join(chr(39)+b+chr(39) for b in brand_pair)});",
    f"products made by {' or '.join(brand_pair)}",
    gt, "exact_sql")

cat_pair = ["Electronics", "Automotive"]
gt = df[df["top_category"].isin(cat_pair)]["asin"].tolist()
add("Exact Match Queries", "complex", "OR_categories",
    f"Find products in category '{cat_pair[0]}' OR '{cat_pair[1]}'",
    f"SELECT asin FROM amzprod WHERE categories LIKE '{cat_pair[0]}%' OR categories LIKE '{cat_pair[1]}%';",
    f"{cat_pair[0]} or {cat_pair[1]} products",
    gt, "exact_sql")

remaining = 25 - qid_counters["Exact Match Queries"]
extra_brands = multi_brands[6:6+remaining] if len(multi_brands) > 6 + remaining else multi_brands[:remaining]
for b in extra_brands:
    gt = df[df["brand"] == b]["asin"].tolist()
    add("Exact Match Queries", "simple", "single_field_equality",
        f"Find all products with brand exactly '{b}'",
        f"SELECT asin FROM amzprod WHERE brand = '{b}';",
        f"products made by {b}",
        gt, "exact_sql")


# CATEGORY C: RANGE QUERIES (numeric / date ranges)

price_bins = [(0, 15), (15, 30), (30, 60), (60, 100), (100, 250), (250, 3500)]
for lo, hi in price_bins:
    gt = df[(df["final_price"] >= lo) & (df["final_price"] < hi)]["asin"].tolist()
    add("Range Queries", "simple", "numeric_range",
        f"Find products with final_price between {lo} and {hi} (USD)",
        f"SELECT asin FROM amzprod WHERE final_price >= {lo} AND final_price < {hi};",
        f"products priced between ${lo} and ${hi}",
        gt, "exact_sql")

rating_bins = [(4.5, 5.01), (4.0, 4.5), (2.5, 4.0)]
for lo, hi in rating_bins:
    gt = df[(df["rating"] >= lo) & (df["rating"] < hi)]["asin"].tolist()
    add("Range Queries", "simple", "numeric_range",
        f"Find products with rating in [{lo}, {hi})",
        f"SELECT asin FROM amzprod WHERE rating >= {lo} AND rating < {hi};",
        f"products rated between {lo} and {hi} stars",
        gt, "exact_sql")

for lo, hi in [(0, 20), (20, 50), (50, 100)]:
    gt = df[(df["discount"] >= lo) & (df["discount"] < hi)]["asin"].tolist()
    add("Range Queries", "moderate", "numeric_range",
        f"Find products with discount percentage in [{lo}, {hi})",
        f"SELECT asin FROM amzprod WHERE discount >= {lo} AND discount < {hi};",
        f"products discounted between {lo}% and {hi}%",
        gt, "exact_sql")

for lo, hi, unit in [(0, 1, "lbs-equivalent-low"), (1, 5, "lbs-equivalent-mid")]:
    gt = df[(df["weight"] >= lo) & (df["weight"] < hi)]["asin"].tolist()
    add("Range Queries", "moderate", "numeric_range_mixed_units",
        f"Find products with raw weight value in [{lo}, {hi}) regardless of unit (tests unit-mixing pitfall)",
        f"SELECT asin FROM amzprod WHERE weight >= {lo} AND weight < {hi};",
        f"products weighing between {lo} and {hi} in whatever unit is recorded",
        gt, "exact_sql (deliberately unit-naive, a realistic messy-data range query)")

for yr in [(2009, 2015), (2015, 2020), (2020, 2023)]:
    gt = df[(df["date_first_available"] >= f"{yr[0]}-01-01") & (df["date_first_available"] < f"{yr[1]}-01-01")]["asin"].tolist()
    add("Range Queries", "moderate", "date_range",
        f"Find products first available between {yr[0]} and {yr[1]}",
        f"SELECT asin FROM amzprod WHERE date_first_available >= '{yr[0]}-01-01' AND date_first_available < '{yr[1]}-01-01';",
        f"products first listed between {yr[0]} and {yr[1]}",
        gt, "exact_sql")

for lo, hi in [(0, 2), (2, 5), (5, 10)]:
    gt = df[(df["images_count"] >= lo) & (df["images_count"] < hi)]["asin"].tolist()
    add("Range Queries", "moderate", "numeric_range",
        f"Find products with images_count in [{lo}, {hi})",
        f"SELECT asin FROM amzprod WHERE images_count >= {lo} AND images_count < {hi};",
        f"products with between {lo} and {hi} images",
        gt, "exact_sql")

# complex: combined range + order + limit
gt = df[(df["final_price"] < 30) & (df["rating"] >= 4.5)].sort_values("final_price")["asin"].head(10).tolist()
add("Range Queries", "complex", "range_plus_orderby_limit",
    "Find the 10 cheapest products under $30 with rating >= 4.5, sorted by price ascending",
    "SELECT asin FROM amzprod WHERE final_price < 30 AND rating >= 4.5 ORDER BY final_price ASC LIMIT 10;",
    "cheapest highly-rated products under $30",
    gt, "exact_sql (ordered top-N, order matters for accuracy scoring)")

gt = df[(df["final_price"].between(50, 200)) & (df["discount"] >= 20)]["asin"].tolist()
add("Range Queries", "complex", "compound_range_AND",
    "Find products priced $50-$200 AND discounted at least 20%",
    "SELECT asin FROM amzprod WHERE final_price BETWEEN 50 AND 200 AND discount >= 20;",
    "mid-priced products with at least 20% discount",
    gt, "exact_sql")

gt = df[(df["rating"] >= 4.0) & (df["images_count"] >= 3) & (df["final_price"] < 100)]["asin"].tolist()
add("Range Queries", "complex", "three_way_compound_range",
    "Find products with rating>=4.0 AND images_count>=3 AND final_price<100",
    "SELECT asin FROM amzprod WHERE rating >= 4.0 AND images_count >= 3 AND final_price < 100;",
    "well-rated, well-photographed products under $100",
    gt, "exact_sql")

remaining = 25 - qid_counters["Range Queries"]
extra_bins = [(0, 10), (10, 100)]
for lo, hi in extra_bins[:remaining]:
    gt = df[(df["final_price"] >= lo) & (df["final_price"] < hi)]["asin"].tolist()
    add("Range Queries", "simple", "numeric_range",
        f"Find products with final_price between {lo} and {hi} (USD)",
        f"SELECT asin FROM amzprod WHERE final_price >= {lo} AND final_price < {hi};",
        f"products priced between ${lo} and ${hi}",
        gt, "exact_sql")


# CATEGORY D: SEMANTIC QUERIES (meaning-based)
# each entry: (complexity, query_text, keyword_list, ground_truth, mode)

semantic_specs = [
    ("simple", "Waterproof solar-powered outdoor lights", ["Waterproof", "outdoor", "solar light"], ['B07V5LK5J3', 'B0C3GRM19Y'], "all"),
    ("simple", "Wireless Bluetooth headphones", ["Wireless", "Bluetooth headphones"], ['B0BK8QY1JB', 'B0C6JMP9LH', 'B0C1GZ3Z4R', 'B0CHYFK238', 'B08BKY3KVL'], "all"),
    ("simple", "Kids swimming fins for beginners", ["Kids", "swimming fins", "beginners"], ['B0BXTD29M5'], "any"),
    ("simple", "Toilet paper for household use", ["Toilet paper", "household"], ['B00O3BLNGM', 'B00Q2YGNOU'], "any"),
    ("simple", "Espresso machine cleaning tablets", ["Espresso machine cleaning tablets"], ['B00NI4VHL6'], "any"),
    ("simple", "Garden trellis for climbing plants", ["Garden trellis for climbing plants"], ['B0BTH8F4CV'], "any"),
    ("simple", "Dimmable LED light bulbs", ["LED light bulbs"], ['B0BBFYRJCD', 'B08QSHFGXX', 'B0BJFP55ZG', 'B0C17SKJ77', 'B0CDGGC57K'], "any"),
    ("simple", "Flea and tick collar for dogs", ["Flea and tick collar", "dogs"], ['B00WMMMHNM'], "any"),
    ("moderate", "Compact waterproof Bluetooth speaker with rich bass for beach and pool trips", ["waterproof Bluetooth speaker", "rich bass", "beach and pool trips"], ['B09Q2R6FSP', 'B07TRQ9JSH', 'B08BKY3KVL', 'B0B1QQYMT2', 'B0C1GZ3Z4R'], "any"),
    ("moderate", "Space-saving adjustable dumbbell set for a small home gym", ["dumbbell", "gym", "adjustable"], ['B0CBLGHG1F', 'B09K3W89ZP'], "any"),
    ("moderate", "Lightweight anti-aging face serum for sensitive skin", ["sensitive skin", "anti-aging"], ['B0BN3WQB92', 'B00K3TVJMQ', 'B0BT7B7P5T', 'B06XX6DS3P', 'B0B3X64DV2', 'B0BN3WQB92', 'B00K3TVJMQ'], "any"),
    ("moderate", "Warm white dimmable under-cabinet LED lighting for a modern kitchen remodel", ["Warm white", "LED", "modern kitchen remodel"], ['B06XXSR7CQ', 'B0BBFYRJCD'], "any"),
    ("moderate", "Compact under-desk treadmill suitable for a small home office", ["Compact under-desk treadmill", "small home office"], ['B0CW5RQM3R'], "all"),
    ("moderate", "Comfortable reflective dog harness for safe evening walks and daily outdoor exercise", ["dog harness", "walks and daily outdoor exercise"], ['B06XFLHM81', 'B09GF8GBF6', 'B0B3WVR4VQ'], "any"),
    ("moderate", "Lightweight, easy-to-carry camping gear for outdoor sports enthusiasts", ["camping gear", "outdoor sports"], ['B08X9FK4RB', 'B077P6TTXD', 'B09338BBCG', 'B0776W7JM5', 'B0CQPP5ZP2', 'B09QQTX1H8'], "any"),
    ("moderate", "Natural hair-care products that reduce hair fall and boost growth", ["hair growth", "hair fall", "hair-care"], ['B0CNZ6ZV14', 'B078Q55M95', 'B004J58WI4', 'B08MM9WKGV', 'B0B4KC8HJG'], "all"),
    ("moderate", "Reliable phone or tablet charging cables compatible with multiple device brands", ["charging cables", "multiple device brands"], ['B0CMCLXJPQ', 'B0C2PH15JW'], "any"),
    ("complex", "Products reviewers praise for surviving heavy daily use despite a low purchase price", ["heavy daily use", "low purchase price"], ['B00080QHMM', 'B0CN8RQYDG', 'B083S6S7VG', 'B0CBLGHG1F', 'B099H8N6MN', 'B01EBLY81U', 'B07QNR7LTH', 'B0C28SPGJM', 'B07MQ3C8G3', 'B0C3GRM19Y', 'B01LWP349M', 'B009S97AUW', 'B08HHJSNM9', 'B00WEVLGEW' , 'B094TJ5FBF' , 'B0B2X3DH8Q', 'B00NPA2WEY' , 'B087WV6FXB' , 'B0C73CBMKT' , 'B09KXCVYQ6' , 'B003C5RKE4', 'B072JN1K8G','B09KBT7FY6', 'B07XQHNY45', 'B094V8KXQV', 'B082H8NVZF', 'B001UO05YG','B000EMD5D8','B000JKKNSK', 'B07QNR7LTH', 'B00I28F9UI', 'B07MQ3C8G3', 'B01LWP349M', 'B08BJHMY33', 'B091BXT9C6', 'B0C9M435B5'], "any"),
    ("complex", "Thoughtful gift ideas for someone who loves gardening and relaxing outdoors", ["gardening", "relaxing outdoors"], ['B0CHP3XNVD', 'B015G94Q54', 'B018KV9N4O', 'B083CBSNQ5', 'B076MFM8LX', 'B08X9FK4RB', 'B07V5LK5J3', 'B0BTH8F4CV', 'B07MQ3C8G3', 'B0C3GRM19Y',  'B01D1S4KD0', 'B00USP3Q4Y', 'B0CHP3XNVD', 'B01K119TPY'], "any"),
    ("complex", "Electronics accessories where reviewers report disappointment despite strong marketing claims", ["Electronics", "disappointment", "strong marketing claims"], ['B094RHL4CT', 'B09WQQFNYM', 'B01CO26G5Y', 'B088CTW44F', 'B0784SSRZS', 'B004YCUDMU', 'B0BBTB55BF', 'B09NBLVKXJ', 'B0C6JMP9LH', 'B0BZRQPJ4B', 'B099ZK3ZQ6', 'B075454YKR', 'B089K5PVBF', 'B09K3NFSCF', 'B08SBVRYVH', 'B09191FSKN'], "any"),
    ("complex", "Comfort and skincare products appropriate for someone recovering from surgery", ["skincare", "recovering from surgery"], ['B08XMPKJ1L', 'B08D3LQ3TZ', 'B00NPA2WEY', 'B0B3X64DV2', 'B0BT7B7P5T'], "any"),
    ("complex", "Products that balance safety and comfort for owners of active, high-energy dogs", ["safety and comfort", "high-energy", "dogs"], ['B06XFLHM81', 'B0B3WVR4VQ', 'B09GF8GBF6', 'B095W5XWXV'], "any"),
    ("complex", "Multi-functional furniture that serves more than one purpose in small apartments", ["Multi-functional", "furniture", "small apartments"], ['B0CDBZ4XH4', 'B0B1MN31C7', 'B08CS35J2T', 'B0C6QFMJRP'], "any"),
    ("complex", "Items with mixed reviews on durability but consistently praised for value for money", ["mixed reviews", "durability", "budget", "affordable"], ['B00080QHMM', 'CIYAGPOOU', 'B0746HHRQF', 'B09TKCY9HY', 'B07NLKLFNB', 'B095C8Q1X6', 'B0BL6RM9WX', 'B009B9H8ME', 'B09QV3PWGZ', 'B0784SSRZS', 'B00D149A44', 'B091BXT9C6', 'B08R6LF7PM', 'B08BJHMY33', 'B08JHHG53C', 'B0746HHRQF'], "any"),
    ("complex", "Eco-friendly, sustainable products made with recycled materials", ["Eco-friendly", "sustainable", "recycled materials"], ['B08PK7W23K', 'B00Q2YGNOU', 'B0CCF3XQ57', 'B0CFQJJXZK', 'B09FZT5BYV', 'B095PGKMDH', 'B0C6DWCBQG', 'B08SRGG4XG', 'B09XWTHD98', 'B079YW5RT8', 'B09Q4QN3SZ', 'B07ZGGNGPY', 'B092K8L6CL', 'B0036DDT5G', 'B004E3K40K', 'B088SL9M27', 'B0CQPP5ZP2', 'B0C6DWCBQG', 'B001UO05YG', 'B094C1J77Y', 'B08NW4N1R1', 'B079YW5RT8'], "any")
]
for complexity, qtext, kws, gt, mode in semantic_specs:
    add("Semantic Queries", complexity, "meaning_based_retrieval",
        f"Natural-language product search: \"{qtext}\"",
        f"-- keyword-proxy relational equivalent (full-text/ILIKE search):\n"
        f"SELECT asin FROM amzprod WHERE " + " {} ".format("OR" if mode == "any" else "AND").join(
            [f"(title ILIKE '%{k}%' OR description ILIKE '%{k}%' OR features ILIKE '%{k}%')" for k in kws]
        ) + ";",
        qtext,
        gt, "human_judged_semantic_relevance")



# CATEGORY E: FUZZY & BOOLEAN QUERIES (typo tolerance, negation, complex boolean)

typo_specs = [
    ("Twinsluxes", "Twinslux"), ("Accutire", "Acutire"), ("Corsair", "Corsiar"),
    ("Sperry", "Spery"), ("KASOTT", "KASOT"),
]
for correct, typo in typo_specs:
    if correct not in df["brand"].values:
        continue
    gt = df[df["brand"] == correct]["asin"].tolist()
    add("Fuzzy & Boolean Queries", "simple", "typo_tolerance",
        f"Search for brand misspelled as '{typo}' (correct spelling: '{correct}')",
        f"SELECT asin FROM amzprod WHERE brand ILIKE '%{typo}%';  -- expected to return 0 rows, exact match fails",
        f"products by {typo}",
        gt, f"exact_sql ground truth uses correct spelling '{correct}'; tests typo robustness")

# fill remaining typo slots with generic near-miss category typos
generic_typo_specs = [
    ("Electronics", "Electronis"), ("Automotive", "Automtive"), ("Beauty", "Beuaty"),
]
for correct, typo in generic_typo_specs:
    gt = df[df["top_category"] == correct]["asin"].tolist()
    add("Fuzzy & Boolean Queries", "simple", "typo_tolerance",
        f"Search for category misspelled as '{typo}' (correct: '{correct}')",
        f"SELECT asin FROM amzprod WHERE categories ILIKE '%{typo}%';  -- expected to return 0 rows",
        f"{typo} products",
        gt, f"exact_sql ground truth uses correct spelling '{correct}'")

# negation combos
gt = df[(df["top_category"] != "Electronics") & (df["final_price"] < 50)]["asin"].tolist()
add("Fuzzy & Boolean Queries", "moderate", "negation_plus_range",
    "Find products under $50 that are NOT in Electronics",
    "SELECT asin FROM amzprod WHERE final_price < 50 AND categories NOT LIKE 'Electronics%';",
    "products under $50, excluding electronics",
    gt, "exact_sql")

gt = df[~df["brand"].isin(["Twinsluxes", "Accutire"])]["asin"].tolist()
add("Fuzzy & Boolean Queries", "moderate", "negated_IN_list",
    "Find products whose brand is NOT in ('Twinsluxes','Accutire')",
    "SELECT asin FROM amzprod WHERE brand NOT IN ('Twinsluxes','Accutire') OR brand IS NULL;",
    "products excluding those two brands",
    gt, "exact_sql")

gt = df[(df["rating"] < 4.0) | (df["final_price"] > 500)]["asin"].tolist()
add("Fuzzy & Boolean Queries", "moderate", "OR_disjoint_conditions",
    "Find products with rating < 4.0 OR final_price > $500 (low-rated OR very expensive)",
    "SELECT asin FROM amzprod WHERE rating < 4.0 OR final_price > 500;",
    "low-rated or very expensive products",
    gt, "exact_sql")

gt = df[(df["top_category"] == "Beauty") & ~(df["final_price"] < 20)]["asin"].tolist()
add("Fuzzy & Boolean Queries", "complex", "nested_boolean",
    "Find Beauty products that are NOT cheap (NOT price < $20)",
    "SELECT asin FROM amzprod WHERE categories LIKE 'Beauty%' AND NOT (final_price < 20);",
    "beauty products that are not inexpensive",
    gt, "exact_sql")

gt = df[((df["top_category"] == "Electronics") | (df["top_category"] == "Automotive")) & (df["rating"] >= 4.3)]["asin"].tolist()
add("Fuzzy & Boolean Queries", "complex", "nested_boolean",
    "Find (Electronics OR Automotive) products with rating >= 4.3",
    "SELECT asin FROM amzprod WHERE (categories LIKE 'Electronics%' OR categories LIKE 'Automotive%') AND rating >= 4.3;",
    "well-rated electronics or automotive products",
    gt, "exact_sql")

gt = df[(df["discount"].isna()) | (df["discount"] == 0)]["asin"].tolist()
add("Fuzzy & Boolean Queries", "complex", "null_handling",
    "Find products with no discount recorded (NULL) or 0% discount",
    "SELECT asin FROM amzprod WHERE discount IS NULL OR discount = 0;",
    "products with no discount",
    gt, "exact_sql (tests NULL handling, a classic relational-vs-vector gap)")

remaining = 25 - qid_counters["Fuzzy & Boolean Queries"]
for i in range(remaining):
    lo = 100 + i * 50
    gt = df[(df["final_price"] > lo) & (df["top_category"] != "Clothing")]["asin"].tolist()
    add("Fuzzy & Boolean Queries", "complex", "negation_plus_range",
        f"Find products over ${lo} that are NOT Clothing",
        f"SELECT asin FROM amzprod WHERE final_price > {lo} AND categories NOT LIKE 'Clothing%';",
        f"products over ${lo}, excluding clothing",
        gt, "exact_sql")


# WRITE OUT

for cat in ["Point Queries", "Exact Match Queries", "Range Queries", "Semantic Queries", "Fuzzy & Boolean Queries"]:
    n = qid_counters.get(cat, 0)
    assert n == 25, f"{cat} has {n} queries, expected 25"

with open("queries_bank.json", "w") as f:
    json.dump(queries, f, indent=2, default=str)

print(f"Wrote {len(queries)} queries to queries_bank.json")
for cat in qid_counters:
    print(f"  {cat}: {qid_counters[cat]}")