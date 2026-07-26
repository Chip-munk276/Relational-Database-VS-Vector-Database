# Beyond Keywords vs. Vectors: An Empirical Benchmark & Workload-Driven Trade-off Analysis of Relational vs. Vector Databases


## Abstract
Modern search architectures face a fundamental decision: relying on traditional Relational Database Management Systems (RDBMS) utilizing strict SQL filtering and B-Tree indexing, or adopting Vector Databases utilizing high-dimensional embeddings and approximate nearest neighbor (ANN) distance metrics. This project conducts an empirical comparison between a Relational Database schema (`Amzprod`) and a Vector Database schema (`Amzprodvec`) backed by PostgreSQL with the `pgvector` extension. Using a cleaned dataset of Amazon e-commerce products, we evaluated both paradigms across a benchmark bank of 125 queries categorized into 5 distinct workload types: **Point Queries**, **Exact Match Queries**, **Range Queries**, **Semantic Queries**, and **Fuzzy & Boolean Queries**. 

Our evaluation measures **Retrieval Accuracy (Precision, Recall, F1-Score, Jaccard Index)**, **Query Execution Latency (Database Latency and Vector Embedding Generation Latency)**, and **Storage Footprint Efficiency**. The experimental findings demonstrate that relational databases excel in exact key lookups (F1: 1.0, Latency: ~0.27ms) and numerical range filtering (F1: 1.0, Latency: ~0.54ms), whereas vector databases significantly outperform relational text matching in open-ended semantic search (Vector DB F1: 0.3211 vs Relational F1: 0.2124; Vector DB Latency: 8.56ms vs Relational Full-Scan Latency: 89.22ms). Rather than concluding that one database paradigm is superior overall, this report delivers a workload-driven decision matrix outlining which database architecture is optimal for specific application requirements.

---

## 1. Introduction

### 1.1 Context & Background
For decades, Relational Database Management Systems (RDBMS) powered by structured SQL queries and B-Tree/Hash indexing have served as the backbone of data persistence and retrieval. RDBMS models excel at enforcing ACID properties, strict schema validation, deterministic filtering, and precise relational joins. However, the rise of unstructured data (text, images, multi-modal content) and Generative AI applications has highlighted the limitations of traditional keyword-based matching (such as SQL `LIKE` / `ILIKE` operators or inverted text indexes). Keyword search struggles with synonymy, polysemy, typos, and semantic intent.

Vector Databases and vector search extensions (such as PostgreSQL's `pgvector`) represent a paradigm shift. Unstructured text is transformed via deep neural encoders (e.g., Transformer models) into dense multi-dimensional vector embeddings, mapping semantic relationships into continuous geometric vector spaces. Nearest neighbor search (using cosine distance, Euclidean distance, or inner product) allows systems to find conceptually similar items regardless of exact keyword matches.

### 1.2 Aim & Project Objectives
* **Aim:** To compare the performance, retrieval accuracy, and storage efficiency of a Vector Database (`pgvector`) and a Traditional Relational Database (`PostgreSQL`) using an identical dataset and query benchmark bank.
* **Objective:** To systematically analyze and compare Vector Databases and Relational Databases across multiple workload parameters (Point, Exact Match, Range, Semantic, Fuzzy/Boolean) to establish empirical performance profiles.
* **Core Requirement:** To avoid simplistic conclusions (such as "Vector DB is better") and instead provide an authoritative, workload-driven answer to: **"Which database architecture is better for which specific type of problem?"**

### 1.3 Scope & Project Overview
The benchmark environment comprises a PostgreSQL 17 database containing two primary target tables:
1. `Amzprod`: A fully structured relational schema containing product metadata (ASIN, title, brand, price, category, rating, reviews, availability, etc.).
2. `Amzprodvec`: A vector-enabled schema containing text representations and 768-dimensional dense vector embeddings generated using the `jinaai/jina-embeddings-v2-base-en` sentence-transformer model.

---

## 2. Requirements Specification

### 2.1 Hardware Specification
* **Processor:** Intel(R) Core(TM) i5 / i7 / Apple Silicon equivalent
* **RAM:** 16 GB DDR4/DDR5
* **Storage:** 512 GB NVMe SSD
* **GPU (Optional):** CUDA-capable GPU / Apple Neural Engine (accelerates embedding generation)

### 2.2 Software Specification
* **Operating System:** Windows 11 / Linux Ubuntu 24.04 LTS
* **Database Management System:** PostgreSQL 17.4 with `pgvector` extension
* **Programming Environment:** Python 3.10+
* **Core Python Libraries:** `psycopg2-binary`, `pgvector`, `sentence-transformers`, `pandas`, `numpy`, `matplotlib`, `python-dotenv`
* **Embedding Model:** `jinaai/jina-embeddings-v2-base-en` (768 Dimensions, max sequence length 2048/256)
* **Development Tools:** Visual Studio Code, Git

---

## 3. System Design & Database Architecture

### 3.1 Dataset Description
The benchmark dataset is derived from an Amazon e-commerce product catalog (`amazon-products-clean.csv`). Each item represents a unique consumer product with 19 distinct attribute fields:
* `asin` (Amazon Standard Identification Number - Primary Key)
* `title`, `brand`, `description`, `features`, `categories`, `top_review`, `buybox_seller` (Text attributes)
* `initial_price`, `discount`, `final_price`, `weight`, `rating` (Numeric attributes)
* `availability`, `currency`, `weight_unit` (Categorical attributes)
* `images_count`, `video_count` (Integer counters)
* `date_first_available` (Temporal attribute)

### 3.2 Database Schemas

#### Relational Schema (`Amzprod`)
```sql
CREATE TABLE Amzprod (
    asin TEXT PRIMARY KEY,
    title TEXT,
    brand TEXT, 
    description TEXT, 
    features TEXT, 
    initial_price REAL, 
    discount REAL, 
    final_price REAL, 
    currency TEXT, 
    availability TEXT, 
    weight REAL, 
    weight_unit TEXT, 
    date_first_available DATE, 
    categories TEXT, 
    buybox_seller TEXT,  
    images_count INT, 
    video_count INT, 
    rating REAL, 
    top_review TEXT
);
```

#### Vector Schema (`Amzprodvec`)
```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE Amzprodvec (
    asin TEXT PRIMARY KEY,
    text_data TEXT,
    embedding VECTOR(768)
);
```

### 3.3 ER Diagram & Schema Mapping
The data flow and relational-to-vector transformation mapping is illustrated below:

```mermaid
graph TD
    A[Raw Amazon CSV Dataset] --> B[Data Cleaning & Standardization]
    B --> C[Clean Dataset: amazon-products-clean.csv]
    
    C --> D[Relational Pipeline: PostgreSQL]
    D --> E[(Table: Amzprod - Attributes)]
    
    C --> F[Vector Pipeline: Jina Embeddings]
    F --> G[Text Encoder: jinaai/jina-embeddings-v2-base-en]
    G --> H[768-Dim Dense Vectors]
    H --> I[(Table: Amzprodvec - pgvector Cosine Distance)]
    
    E --> J[Benchmark Harness: run_comparison.py]
    I --> J
    
    J --> K[125 Benchmark Queries across 5 Categories]
    K --> L[Metrics Collector: Latency, Precision, Recall, F1, Storage]
```

---

## 4. Implementation & Experimental Methodology

### 4.1 Embedding Generation (`embeddings.py`)
Unstructured and structured product attributes are synthesized into a unified text document per product:
```python
text_data = f"""
title: {row['title']} brand: {row['brand']} description: {row['description']} 
features: {row['features']} initial_price: {row['initial_price']} discount: {row['discount']} 
final_price: {row['final_price']} availability: {row['availability']} 
categories: {row['categories']} rating: {row['rating']} top_review: {row['top_review']}
"""
```
The text representation is embedded into a 768-dimensional float vector using `jinaai/jina-embeddings-v2-base-en` and populated directly into PostgreSQL via `pgvector.psycopg2`.

### 4.2 Query Benchmark Workload (`queries_bank.json`)
The experimental evaluation suite comprises **125 queries** evenly split into 5 categories (25 queries per category):
1. **Point Queries:** Exact primary key lookup (`WHERE asin = '...'`).
2. **Exact Match Queries:** Attribute filtering on deterministic strings/categories (`WHERE brand = '...' AND categories LIKE '...'`).
3. **Range Queries:** Numerical range constraints (`WHERE final_price BETWEEN x AND y AND rating >= z`).
4. **Semantic Queries:** Natural language conceptual intent queries without relying on exact product title keywords (e.g., *"wireless noise canceling audio gear for long flights"*).
5. **Fuzzy & Boolean Queries:** Text pattern matching combined with conditional logic (`WHERE title ILIKE '%...' AND (discount > x OR rating > y)`).

### 4.3 Evaluation Metrics & Scoring Harness (`run_comparison.py`)
For each query, execution is repeated over **11 iterations** (1 warm-up run + 10 measured runs). We collect both mean and median latency.
For Vector queries, vector distance search (`<=>` cosine distance operator with `LIMIT K`) is measured separately from text embedding generation time (`vec_emb_latency_ms`).

Retrieval accuracy is computed against predefined ground-truth items ($GT$) vs returned items ($RET$):
$$\text{Precision} = \frac{|RET \cap GT|}{|RET|}$$
$$\text{Recall} = \frac{|RET \cap GT|}{|GT|}$$
$$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
$$\text{Jaccard Index} = \frac{|RET \cap GT|}{|RET \cup GT|}$$

---

## 5. Experimental Test Cases

| Test Case # | Query Category | Target Verification Objective | Ground Truth Basis | Expected Paradigm Advantage |
| :--- | :--- | :--- | :--- | :--- |
| **TC-1** | **Point Queries** | Fetch product details using exact `asin` primary key. | Exact single record | Equal performance (Index Lookup) |
| **TC-2** | **Exact Match** | Filter products by exact brand name, seller, and category. | Exact match SQL set | **Relational DB** (Strict set accuracy) |
| **TC-3** | **Range Queries** | Retrieve products within price bounds (`final_price`) & rating filters. | Numeric interval bounds | **Relational DB** (B-Tree index efficiency) |
| **TC-4** | **Semantic Queries**| Search by natural language intent & conceptual similarity. | Topically relevant items | **Vector DB** (High semantic recall) |
| **TC-5** | **Fuzzy & Boolean**| Complex SQL string matching (`ILIKE`, wildcards, AND/OR logic). | Deterministic substring matches | **Relational DB** (Literal pattern matching) |

---

## 6. Results and Discussion

### 6.1 Database Storage Footprint Efficiency (`db_size.txt`)

> [!NOTE]
> Storage requirements for high-dimensional vector embeddings are significantly higher than raw relational text storage.

| Database Table / Component | Total Storage Size (KB) | Overhead Relative to Relational Table |
| :--- | :--- | :--- |
| **Relational Table (`Amzprod`)** | **2,720 KB** | Baseline (1.0x) |
| **Vector Table (`Amzprodvec` - Total)** | **4,496 KB** | +65.3% Storage Increase |
| **Vector Embeddings and asin Only (`Amzprodvec` excluding text_data)** | **2,892 KB** | +6.3% larger than entire relational table |

* **Insight:** Storing 768-dimensional floating-point vectors requires substantial memory and disk space. Each 768-dim float32 vector consumes ~3 KB per row. In production systems with millions of rows, vector indexing structures (HNSW / IVF Flat) require significant RAM overhead.

---

### 6.2 Quantitative Benchmark Results

The table below summarizes average performance across all 125 benchmark queries (25 per category):

| Query Category | Queries (n) | Avg Relational F1 | Avg Vector F1 | Avg Relational Latency (ms) | Avg Vector DB Latency (ms) | Avg Vector Embedding Latency (ms) | Total Vector Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Point Queries** | 25 | **1.0000** | **1.0000** | 0.266 ms | **0.235 ms** | 0.000 ms | **0.235 ms** |
| **Exact Match Queries** | 25 | **0.9908** | 0.5294 | **0.494 ms** | 6.032 ms | 43.428 ms | 49.460 ms |
| **Range Queries** | 25 | **1.0000** | 0.2521 | **0.543 ms** | 6.870 ms | 38.839 ms | 45.709 ms |
| **Semantic Queries** | 25 | 0.2124 | **0.3211** | 89.222 ms | **8.557 ms** | 39.379 ms | **47.936 ms** |
| **Fuzzy & Boolean Queries** | 25 | **0.7549** | 0.1683 | **0.823 ms** | 6.568 ms | 34.351 ms | 40.919 ms |

---

### 6.3 Visual Performance Graphs

#### 1. Retrieval Accuracy (Average F1-Score Comparison)
![Relational vs Vector F1-Score](Rel_vs_Vec_avg_f1_score.png)
*Figure 1: Comparison of retrieval accuracy (F1-score) across 5 query categories.*

#### 2. Query Latency Performance (Log Scale Comparison)
![Relational vs Vector Latency](Rel_vs_Vec_avg_latency.png)
*Figure 2: Comparison of database execution latency (ms) across query categories.*

---

### 6.4 Key Analytical Observations

1. **Point Queries:** Both systems achieve perfect retrieval accuracy (F1: 1.0) and sub-millisecond responses (~0.23 - 0.26 ms). When querying by primary key, vector overhead is bypassed.
2. **Exact Match & Range Queries:** Relational SQL achieves near-perfect F1 scores (0.99 - 1.00) with sub-millisecond execution (0.49 - 0.54 ms). Vector search performs poorly on strict numeric ranges (F1: 0.2521) because vector distance cannot naturally enforce strict scalar bounds (e.g. `price < 50`) without pre/post-filtering.
3. **Semantic Search:** Vector DB demonstrates superior semantic retrieval accuracy (F1: 0.3211 vs Relational 0.2124). Relational `LIKE`/`ILIKE` text scanning requires costly un-indexed full-table sequential scans (taking **89.22 ms** on average), whereas vector similarity search in pgvector executes in **8.56 ms** (a **10.4x database execution speedup**).
4. **Embedding Generation Overhead:** Generating query embeddings client-side takes ~34 - 43 ms per query. For latency-critical online search, embedding inference latency dominates total vector query execution.
5. **Fuzzy & Boolean Filtering:** Relational databases cleanly process structured logical operators (`AND`/`OR`/`NOT`), achieving an F1 score of **0.7549** vs Vector DB's **0.1683**.

---

## 7. Comprehensive Conclusion & Decision Matrix

> [!IMPORTANT]  
> **Core Takeaway:** There is no single "best" database. Vector Databases and Relational Databases solve fundamentally different computational problems. 

### 7.1 Which Database is Better for Which Type of Problem?

#### Choose a Traditional Relational Database (RDBMS) when your application requires:
* **Deterministic & Exact Filtering:** E-commerce catalog filtering by exact price ranges, stock status, exact brand names, or temporal dates.
* **Transactional Integrity (ACID):** Financial transactions, order processing, inventory updates, user authentication.
* **Low Latency & Low Compute Overhead:** Rapid sub-millisecond responses without requiring GPU/CPU-heavy neural embedding inference.
* **Storage Efficiency:** Keeping storage footprints minimal without high-dimensional vector overhead.

#### Choose a Vector Database (`pgvector` / Dedicated Vector DB) when your application requires:
* **Unstructured & Conceptual Search:** Natural language search, recommendation systems, image/audio retrieval, semantic similarity.
* **Handling Synonymy & Typos:** Users searching for concepts rather than exact stored keywords (e.g., *"comfortable running shoes for flat feet"* matching *NMD Sneakers*).
* **RAG & Generative AI Pipelines:** Retrieving relevant contextual snippets for Large Language Model (LLM) context windows.
* **Fast Similarity Search over Large Text Fields:** Avoids costly SQL full-table string scans (`ILIKE '%...%'`).

#### Recommended Industry Architecture: Hybrid Search (RDBMS + Vector Search)
Modern production enterprise platforms (such as Shopify, Amazon, or Spotify) adopt a **Hybrid Search Architecture**:
1. **Vector Search** retrieves top semantic candidates based on conceptual similarity.
2. **Relational B-Tree Filtering** enforces hard business metadata constraints (price, location, availability).
3. **Hybrid Reranking (e.g., Reciprocal Rank Fusion - RRF)** combines vector similarity scores with relational metadata ranks.

---

### 7.2 Summary Workload Decision Matrix

| Application Use Case / Query Pattern | Optimal Database Choice | Primary Architectural Reason |
| :--- | :--- | :--- |
| **Financial Records & Order Processing** | **Relational DB** | Strict ACID compliance, zero approximation error. |
| **User Authentication & Primary Key Lookups** | **Relational DB** | Sub-millisecond B-Tree key lookup. |
| **Multi-faceted Catalog Filtering (Price, Brand)**| **Relational DB** | High accuracy on strict numeric scalar ranges. |
| **AI Chatbots & RAG Context Retrieval** | **Vector DB** | Dense vector similarity captures semantic intent. |
| **E-Commerce Natural Language Product Discovery**| **Hybrid (Relational + Vector)** | Combines semantic query understanding with exact price/stock filtering. |
| **Image & Multi-Modal Similarity Search** | **Vector DB** | Deep feature vector space matching. |

---

## 8. Future Work
1. **HNSW vs IVF Flat Index Benchmarking:** Evaluate `pgvector` index structures (HNSW and IVFFlat) on high-scale datasets (>1 Million vectors) to analyze recall-vs-build-time trade-offs.
2. **Hybrid Search Implementation:** Implement SQL query patterns combining full-text search (PostgreSQL `tsvector`) with `pgvector` distance using Reciprocal Rank Fusion (RRF).
3. **Quantization & Compression:** Test scalar quantization (SQ8) and binary quantization (BQ) to minimize the 65% vector storage footprint overhead.

---

## 9. References
1. **Elmasri, R., & Navathe, S. B.** (2017). *Database Systems: Models, Languages, Design and Application Programming* (7th ed.). Pearson.
2. **PostgreSQL Documentation.** *PostgreSQL: The World’s Most Advanced Open Source Relational Database.* Available at: https://www.postgresql.org/docs/
3. **pgvector Documentation.** *Open-source vector similarity search for PostgreSQL.* Available at: https://github.com/pgvector/pgvector
4. **Jina AI Documentation.** *Jina Embeddings v2: 8k Context English Embeddings.* Available at: https://huggingface.co/jinaai/jina-embeddings-v2-base-en
5. **Reimers, N., & Gurevych, I.** (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* Empirical Methods in Natural Language Processing (EMNLP).
