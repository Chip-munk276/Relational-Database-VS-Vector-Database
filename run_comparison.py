import json
import time
import csv
from db_connect import get_db_connection
from sentence_transformers import SentenceTransformer
import psycopg2
import statistics

VECTOR_TABLE = "Amzprodvec"
VECTOR_ASIN_COL = "asin"
VECTOR_EMBEDDING_COL = "embedding"
VECTOR_DISTANCE_OP = "<=>"   # cosine distance operator
TOP_K = 10                  # how many nearest neighbors to retrieve for semantic-style queries

model = SentenceTransformer("jinaai/jina-embeddings-v2-base-en", trust_remote_code=True)
model.max_seq_length = 256

def embed_text(text: str):
    return model.encode(text).tolist()
    
# METRICS
def score(returned_asins, ground_truth_asins):
    ret = set(returned_asins)
    gt = set(ground_truth_asins)
    if not gt and not ret:
        return dict(precision=1.0, recall=1.0, f1=1.0, jaccard=1.0, tp=0, fp=0, fn=0)
    tp = len(ret & gt)
    fp = len(ret - gt)
    fn = len(gt - ret)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    union = len(ret | gt)
    jaccard = tp / union if union else 0.0
    return dict(precision=round(precision, 4), recall=round(recall, 4), f1=round(f1, 4),
                jaccard=round(jaccard, 4), tp=tp, fp=fp, fn=fn)

# EXECUTION
def run_relational(cur, q):
    t0 = time.perf_counter()
    cur.execute(
        "\n".join(q["sql_relational"].splitlines()[1:])
        if q["sql_relational"].lstrip().startswith("--")
        else q["sql_relational"]
    )
    # if the SQL has a leading comment line before the real statement, execute cleanly
    elapsed = (time.perf_counter() - t0) * 1000
    try:
        rows = cur.fetchall()
    except psycopg2.ProgrammingError:
        rows = []
    
    col_names = [d[0] for d in cur.description] if cur.description else []
    asin_idx = col_names.index("asin") if "asin" in col_names else 0
    returned = [r[asin_idx] for r in rows]
    return returned, elapsed

def run_vector(cur, q):
    t0 = time.perf_counter()
    if q["category"] == "Point Queries":
        # fair comparison: point lookups use direct key equality, not vector search
        asin_literal = q["vector_query_text"].split("asin:", 1)[-1].strip()
        cur.execute(f"SELECT {VECTOR_ASIN_COL} FROM {VECTOR_TABLE} WHERE {VECTOR_ASIN_COL} = %s;", (asin_literal,))
    else:
        vec = q["query_embedding"]
        cur.execute(
            f"SELECT {VECTOR_ASIN_COL} FROM {VECTOR_TABLE} "
            f"ORDER BY {VECTOR_EMBEDDING_COL} {VECTOR_DISTANCE_OP} %s::vector LIMIT %s;",
            (vec, max(TOP_K, len(q["ground_truth_asins"]))),
        )
    elapsed = (time.perf_counter() - t0) * 1000
    rows = cur.fetchall()
    returned = [r[0] for r in rows]
    
    return returned, elapsed

def main():
    with open("queries_bank/queries_bank.json") as f:
        queries = json.load(f)

    conn = get_db_connection()
    cur = conn.cursor()

    detailed_rows = []
    for q in queries:
        try:
            rel_times = []
            for i in range(11):
                returned, latency = run_relational(cur, q)
                if i == 1:               # First measured run (after warm-up)
                    rel_returned = returned
                if i > 0:                 # Ignore first run (warm-up)
                    rel_times.append(latency)
            rel_ms = statistics.mean(rel_times)
            rel_median_ms = statistics.median(rel_times)
            rel_metrics = score(rel_returned, q["ground_truth_asins"])
        except Exception as e:
            print(f"Relational query {q['id']} failed: {e}")
            rel_returned, rel_ms, rel_median_ms, rel_metrics = [], None, None, dict(precision=None, recall=None, f1=None, jaccard=None, tp=None, fp=None, fn=None, error=str(e))

        try:
            vec_times = []
            
            if q["category"] != "Point Queries":
                t0 = time.perf_counter()
                q["query_embedding"] = embed_text(q["vector_query_text"])
                vec_emb_ms = (time.perf_counter() - t0) * 1000
            else:
                q["query_embedding"] = None
                vec_emb_ms = 0.0
            for i in range(11):
                returned, latency = run_vector(cur, q)
                if i == 1:
                    vec_returned = returned
                if i > 0:
                    vec_times.append(latency)
            vec_ms = statistics.mean(vec_times)
            vec_median_ms = statistics.median(vec_times)
            vec_metrics = score(vec_returned, q["ground_truth_asins"])
        except Exception as e:
            print(f"Vector query {q['id']} failed: {e}")
            vec_returned, vec_emb_ms,  vec_ms, vec_median_ms, vec_metrics = [], None, None, None, dict(precision=None, recall=None, f1=None, jaccard=None, tp=None, fp=None, fn=None, error=str(e))

        detailed_rows.append({
            "id": q["id"], "category": q["category"], "complexity": q["complexity"],
            "ground_truth_size": q["ground_truth_size"],
            "rel_returned": len(rel_returned),
            "rel_latency_ms": round(rel_ms, 3) if rel_ms is not None else None,
            "rel_median_latency_ms": round(rel_median_ms, 3) if rel_median_ms is not None else None,
            "rel_precision": rel_metrics.get("precision"), "rel_recall": rel_metrics.get("recall"),
            "rel_f1": rel_metrics.get("f1"), "rel_jaccard": rel_metrics.get("jaccard"),
            "vec_returned": len(vec_returned),
            "vec_emb_latency_ms": round(vec_emb_ms, 3) if vec_emb_ms is not None else None,
            "vec_latency_ms": round(vec_ms, 3) if vec_ms is not None else None,
            "vec_median_latency_ms": round(vec_median_ms, 3) if vec_median_ms is not None else None,
            "vec_precision": vec_metrics.get("precision"), "vec_recall": vec_metrics.get("recall"),
            "vec_f1": vec_metrics.get("f1"), "vec_jaccard": vec_metrics.get("jaccard"),
        })
        print(f"{q['id']:8s} rel_f1={rel_metrics.get('f1')}  vec_f1={vec_metrics.get('f1')}  "
              f"rel_ms={rel_ms}  vec_ms={vec_ms}")

    cur.close()
    conn.close()

    with open("result/results_detailed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detailed_rows[0].keys()))
        w.writeheader()
        w.writerows(detailed_rows)

    # summary by category
    import collections
    agg = collections.defaultdict(lambda: {"n": 0, "rel_f1": 0.0, "vec_f1": 0.0, "rel_ms": 0.0, "rel_ms_median":0.0, "vec_emb_ms": 0.0, "vec_ms": 0.0, "vec_ms_median":0.0})
    for r in detailed_rows:
        a = agg[r["category"]]
        a["n"] += 1
        a["rel_f1"] += (r["rel_f1"] or 0)
        a["vec_f1"] += (r["vec_f1"] or 0)
        a["rel_ms"] += (r["rel_latency_ms"] or 0)
        a["rel_ms_median"] += (r["rel_median_latency_ms"] or 0)
        a["vec_emb_ms"] += (r["vec_emb_latency_ms"] or 0)
        a["vec_ms"] += (r["vec_latency_ms"] or 0)
        a["vec_ms_median"] += (r["vec_median_latency_ms"] or 0)

    with open("result/results_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "n_queries", "avg_rel_f1", "avg_vec_f1", "avg_rel_latency_ms", "avg_rel_median_latency_ms", "avg_vec_emb_latency_ms", "avg_vec_latency_ms", "avg_vec_median_latency_ms"])
        for cat, a in agg.items():
            w.writerow([cat, a["n"], round(a["rel_f1"]/a["n"], 4), round(a["vec_f1"]/a["n"], 4),
                        round(a["rel_ms"]/a["n"], 3), round(a["rel_ms_median"]/a["n"], 3), round(a["vec_emb_ms"]/a["n"], 3), round(a["vec_ms"]/a["n"], 3), round(a["vec_ms_median"]/a["n"], 3)])

    print("\nWrote results_detailed.csv and results_summary.csv")

if __name__ == "__main__":
    main()