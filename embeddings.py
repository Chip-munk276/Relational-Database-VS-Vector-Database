import pandas as pd
from db_connect import get_db_connection
from sentence_transformers import SentenceTransformer
from pgvector.psycopg2 import register_vector

model = SentenceTransformer("jinaai/jina-embeddings-v2-base-en", trust_remote_code=True)
model.max_seq_length = 2048

conn = get_db_connection()

register_vector(conn)

cursor = conn.cursor()

df = pd.read_csv("dataset/amazon-products-clean.csv")

texts = []

for _, row in df.iterrows():
    texts.append(
        f"""
        title: {row['title']} brand: {row['brand']} description: {row['description']} features: {row['features']} initial_price: {row['initial_price']}
        discount: {row['discount']} final_price: {row['final_price']} currency: {row['currency']} availability: {row['availability']}
        weight: {row['weight']} {row['weight_unit']} date_first_available: {row['date_first_available']} categories: {row['categories']} buybox_seller: {row['buybox_seller']}
        images: {row['images_count']} video: {row['video_count']} rating: {row['rating']} top_review: {row['top_review']}
        """
    )

embedding = model.encode(
        texts,
        batch_size=4,
        show_progress_bar=True
    )


for (_, row), emb, text in zip(df.iterrows(), embedding, texts):

    cursor.execute(
        """
        INSERT INTO Amzprodvec
        (asin, text_data, embedding)
        VALUES(%s, %s, %s)
        """, (row['asin'], text, emb.tolist())
    )

conn.commit()

cursor.close()
conn.close()

print("Finished!")