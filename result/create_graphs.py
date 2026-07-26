import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

rd = pd.read_csv("results_detailed.csv")
rs = pd.read_csv("results_summary.csv")

# Relational vs Vector average f1 score grouped by category (results_summary.csv)

categories = rs["category"]
rel_f1 = np.array(rs["avg_rel_f1"])
vec_f1 = np.array(rs["avg_vec_f1"])

x = np.arange(len(categories))
width = 0.35

fig1, ax = plt.subplots(figsize=(8, 6))
rel_bar1 = ax.bar(x - width/2, rel_f1, width, color="#4272f5", edgecolor="white", label="relational db", alpha=0.5)
vec_bar1 = ax.bar(x + width/2, vec_f1, width, color="#e934fa", edgecolor="white", label="vector db", alpha=0.5)

ax.set_xticks(x, categories, rotation=8, ha='right')
ax.set_title("Rel vs Vec (avg f1 score)")
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.set_ylabel("avg f1 score")
ax.legend()
ax.grid(axis="y", linestyle="dashed", alpha=0.5)

for bars in (rel_bar1, vec_bar1):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.4f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
            
fig1.tight_layout()
fig1.savefig("graphs/Rel_vs_Vec_avg_f1_score.png", dpi=150)
print("Saved fig1")

# Relational vs Vector average latency grouped by category (results_summary.csv)

categories = rs["category"]
rel_latency = np.array(rs["avg_rel_latency_ms"])
vec_latency = np.array(rs["avg_vec_latency_ms"])

x = np.arange(len(categories))
width = 0.35

fig2, ax = plt.subplots(figsize=(8, 6))
rel_bar2 = ax.bar(x - width/2, rel_latency, width, color="#4272f5", edgecolor="white", label="relational db", alpha=0.5)
vec_bar2 = ax.bar(x + width/2, vec_latency, width, color="#e934fa", edgecolor="white", label="vector db (search)", alpha=0.5)

ax.set_xticks(x, categories, rotation=8, ha='right')
ax.set_yscale('log')
ax.set_title("Rel vs Vec (avg latency in ms)")
ax.set_ylabel("avg latency (ms)")
ax.legend()
ax.grid(axis="y", linestyle="dashed", alpha=0.5)

for bars in (rel_bar2, vec_bar2):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.4f}", xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
            
fig2.tight_layout()
fig2.savefig("graphs/Rel_vs_Vec_avg_latency.png", dpi=150)
print("Saved fig2")
