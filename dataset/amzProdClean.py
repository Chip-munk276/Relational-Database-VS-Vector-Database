import pandas as pd
import numpy as np

def clean_text_handling_nan(df):
    obj_cols = df.select_dtypes(include=['object', 'string']).columns
    
    for col in obj_cols:
        is_nan = df[col].isna()
        
        clean_series = df[col].fillna('').astype(str)
        clean_series = clean_series.str.replace(r'[^a-zA-Z0-9\s,.:-]', '', regex=True)
        clean_series = clean_series.str.replace(r'\s+', ' ', regex=True).str.strip()
        
        df[col] = clean_series.mask(is_nan, None)
        
    return df


df = pd.read_csv("amazon-products.csv", dtype=str, low_memory=False)
df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
df = df.map(lambda x: x.strip() if isinstance(x, str) else x)

df = df.drop_duplicates()
df.columns = df.columns.str.strip()

df = df.drop(columns=['timestamp', 'seller_name', 'seller_id', 'product_dimensions', 'model_number', 'upc', 'video', 'format', 'buybox_prices', 'parent_asin',
                      'input_asin', 'ingredients', 'origin_url', 'is_available', 'root_bs_category', 'bs_category', 'bs_rank', 'subcategory_rank',
                      'plus_content', 'amazon_choice', 'product_details', 'prices_breakdown', 'country_of_origin', 'reviews_count', 'delivery',
                      'answered_questions', 'domain', 'url', 'image_url', 'badge', 'images', 'number_of_sellers', 'root_bs_rank', 'variations', 
                      'manufacturer', 'department', 'bought_past_month'])

df = df[df['asin'].notnull()]
df = df[df['features'].notnull()]
df = df[df['buybox_seller'].notnull()]

df = df[~df['asin'].str.contains('asin', na=False) & df['asin'].apply(lambda x: isinstance(x, str))]

df['initial_price'] = (
    df['initial_price']
    .astype(str)
    .str.replace('"', '', regex=False)
    .str.replace('$', '', regex=False)
    .str.replace(',', '', regex=False)
)
df['initial_price'] = pd.to_numeric(
    df['initial_price'],
    errors='coerce'
)
df['final_price'] = (
    df['final_price']
    .astype(str)
    .str.replace('"', '', regex=False)
    .str.replace('$', '', regex=False)
    .str.replace(',', '', regex=False)
)
df['final_price'] = pd.to_numeric(
    df['final_price'],
    errors='coerce'
)

df[['weight', 'weight_unit']] = df['item_weight'].str.extract(
    r'([\d.]+)\s*(.*)'
)
df['weight'] = pd.to_numeric(df['weight'], errors='coerce')
df.drop(columns=['item_weight'], inplace=True)

df['date_first_available'] = pd.to_datetime(df['date_first_available'], format='mixed', errors='coerce')
df['date_first_available'] = df['date_first_available'].dt.strftime('%Y-%m-%d')

df['discount'] = df['discount'].str.extract(r'(\d+)%')
df[['discount', 'rating']] = df[['discount', 'rating']].apply(pd.to_numeric, errors='coerce').astype('Float64')
cols = [
    'images_count',
    'video_count',
]
df[cols] = df[cols].apply(pd.to_numeric, errors='coerce').astype('Int64')

num_cols = [
    'initial_price', 'final_price', 'weight', 'images_count', 'video_count', 'rating'
]
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

clean_text_handling_nan(df)

df['weight_unit'] = df['weight_unit'].fillna(df['weight_unit'].mode().iloc[0])

df = df[['asin', 'title', 'brand', 'description', 'features', 'initial_price', 'discount', 'final_price', 'currency', 'availability', 'weight', 
         'weight_unit', 'date_first_available', 'categories', 'buybox_seller', 'images_count', 'video_count', 'rating', 
         'top_review']]

df.to_csv('amazon-products-clean.csv', index=False)

