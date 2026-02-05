import os
import osmnx as ox
import pandas as pd
import psycopg2
from openai import OpenAI
from dotenv import load_dotenv
# from sentence_transformers import SentenceTransformer

load_dotenv() 

# model = SentenceTransformer("all-MiniLM-L6-v2")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
username = os.getenv("user")
password = os.getenv("pass")

DB_CONFIG = {
    "host": "localhost",
    "port": 5433,
    "database": "vector_db",
    "user": username,
    "password": password
}

PLACE = "Pune, Maharashtra, India"
LIMIT_ROWS = 1000

client = OpenAI(api_key=OPENAI_API_KEY)

def connect_db():
    return psycopg2.connect(**DB_CONFIG)

def create_table():
    conn = connect_db()
    cur = conn.cursor()

    cur.execute("""
        CREATE EXTENSION IF NOT EXISTS vector;

        CREATE TABLE IF NOT EXISTS amenitiespune (
            id SERIAL PRIMARY KEY,
            name TEXT,
            amenity TEXT,
            description TEXT,
            embedding VECTOR(1536)
        );
    """) #1536 for openai 384 for sentence transformers

    conn.commit()
    cur.close()
    conn.close()

def insert_data(name, amenity, description, embedding):
    conn = connect_db()
    cur = conn.cursor()

    cur.execute("""
        INSERT INTO amenitiespune (name, amenity, description, embedding)
        VALUES (%s, %s, %s, %s)
    """, (name, amenity, description, embedding))

    conn.commit()
    cur.close()
    conn.close()

def load_amenities():
    tags = {"amenity": True}
    gdf = ox.features.features_from_place(PLACE, tags)
    gdf = gdf.reset_index()
    gdf = gdf[["name", "amenity", "geometry"]]
    gdf["name"] = gdf["name"].fillna("Unknown")
    print(gdf.head(20))
    return gdf.head(LIMIT_ROWS)

def build_text(row):
    return f"""
    Place name: {row['name']}.
    Amenity type: {row['amenity']}.
    Located in {PLACE}.
    """

def get_embedding(text):
    # embedding = model.encode(text).tolist()

    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding
    # return embedding

if __name__ == "__main__":

    create_table()
    gdf = load_amenities()

    print("Storing amenities...")

    for _, row in gdf.iterrows():
        description = build_text(row)
        embedding = get_embedding(description)
        insert_data(row["name"], row["amenity"], description, embedding)

    print("Data stored successfully.")
