# -*- coding: utf-8 -*-
"""
Запуск веб-інтерфейсу:
    streamlit run critical_nodes_app.py

Консольний режим (без Streamlit):
    python critical_nodes_app.py --console
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time

# Windows: консоль часто у cp1251. Переводимо вивід у UTF-8 без сюрпризів.
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


# =====================================================================
# БЛОК 1. Побудова тестових мереж
# =====================================================================

def build_corporate_network() -> nx.Graph:
    """Будує приклад корпоративної мережі з 20 вузлів і 25 ребер."""
    G = nx.Graph()
    nodes = [
        ("GW", "gateway"), ("R1", "router"), ("R2", "router"), ("R3", "router"),
        ("SW_FIN", "switch"), ("SW_IT", "switch"), ("SW_SEC", "switch"),
        ("SW_SRV", "switch"), ("SW_DMZ", "switch"),
        ("SRV_DB", "server"), ("SRV_WEB", "server"), ("SRV_MAIL", "server"),
        ("SRV_DC", "server"), ("SRV_LOG", "server"),
        ("WS_FIN1", "workstation"), ("WS_FIN2", "workstation"),
        ("WS_IT1", "workstation"), ("WS_IT2", "workstation"),
        ("WS_SEC1", "workstation"), ("WS_SEC2", "workstation"),
    ]
    for n, t in nodes:
        G.add_node(n, kind=t)

    edges = [
        ("GW", "R1"), ("R1", "R2"), ("R1", "R3"), ("R2", "R3"),
        ("R1", "SW_DMZ"), ("R2", "SW_FIN"), ("R2", "SW_IT"),
        ("R3", "SW_SEC"), ("R3", "SW_SRV"),
        ("SW_DMZ", "SRV_WEB"), ("SW_DMZ", "SRV_MAIL"),
        ("SW_SRV", "SRV_DB"), ("SW_SRV", "SRV_DC"), ("SW_SRV", "SRV_LOG"),
        ("SW_FIN", "WS_FIN1"), ("SW_FIN", "WS_FIN2"),
        ("SW_IT", "WS_IT1"), ("SW_IT", "WS_IT2"),
        ("SW_SEC", "WS_SEC1"), ("SW_SEC", "WS_SEC2"),
        ("WS_IT1", "SRV_DB"), ("WS_SEC1", "SRV_LOG"),
        ("SRV_DC", "SRV_DB"), ("SW_FIN", "SW_IT"), ("R2", "SW_SRV"),
    ]
    G.add_edges_from(edges)
    return G


def build_random_network(n: int, p: float, seed: int = 42) -> nx.Graph:
    """Генерує випадковий граф Ердеша–Реньї з гарантовано зв'язним ядром."""
    rng = np.random.default_rng(seed)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                G.add_edge(i, j)
    # гарантуємо зв'язність: з'єднуємо компоненти послідовно
    comps = list(nx.connected_components(G))
    for k in range(len(comps) - 1):
        u = next(iter(comps[k]))
        v = next(iter(comps[k + 1]))
        G.add_edge(u, v)
    for v in G.nodes():
        G.nodes[v]["kind"] = "host"
    return G


# =====================================================================
# БЛОК 2. Власні реалізації алгоритмів обходу
# =====================================================================

def bfs_shortest_paths(G: nx.Graph, source) -> Tuple[Dict, Dict, List]:
    """
    Пошук у ширину з відновленням усіх найкоротших шляхів.
    Повертає: dist, sigma (к-сть найкор. шляхів), stack (порядок розгортання).
    Основа для алгоритму Брандеса. Складність O(n + m).
    """
    dist = {v: -1 for v in G.nodes()}
    sigma = {v: 0 for v in G.nodes()}
    preds: Dict = {v: [] for v in G.nodes()}
    dist[source] = 0
    sigma[source] = 1
    queue = deque([source])
    stack: List = []
    while queue:
        v = queue.popleft()
        stack.append(v)
        for w in G.neighbors(v):
            if dist[w] < 0:
                dist[w] = dist[v] + 1
                queue.append(w)
            if dist[w] == dist[v] + 1:
                sigma[w] += sigma[v]
                preds[w].append(v)
    return dist, sigma, stack, preds


def dfs_traverse(G: nx.Graph, source) -> List:
    """Пошук у глибину, ітеративна реалізація через стек. O(n + m)."""
    visited: Set = set()
    order: List = []
    stack = [source]
    while stack:
        v = stack.pop()
        if v in visited:
            continue
        visited.add(v)
        order.append(v)
        for w in G.neighbors(v):
            if w not in visited:
                stack.append(w)
    return order


# =====================================================================
# БЛОК 3. Метрики центральності (власні реалізації)
# =====================================================================

def degree_centrality(G: nx.Graph) -> Dict:
    """Ступенева центральність: C_D(v) = deg(v) / (n - 1)."""
    n = G.number_of_nodes()
    if n <= 1:
        return {v: 0.0 for v in G.nodes()}
    return {v: G.degree(v) / (n - 1) for v in G.nodes()}


def closeness_centrality(G: nx.Graph) -> Dict:
    """Центральність близькості. Для кожного вузла виконується BFS. O(n*(n+m))."""
    result: Dict = {}
    n = G.number_of_nodes()
    for s in G.nodes():
        dist, _, _, _ = bfs_shortest_paths(G, s)
        reachable = [d for d in dist.values() if d > 0]
        if not reachable:
            result[s] = 0.0
            continue
        total = sum(reachable)
        # нормоване значення (Вассерман – Фауст) з поправкою на незв'язність
        r = len(reachable)
        result[s] = (r / (n - 1)) * (r / total)
    return result


def betweenness_centrality(G: nx.Graph) -> Dict:
    """
    Посередницька центральність через алгоритм Брандеса.
    Складність O(n*m) — істотно краще за прямий O(n^3).
    """
    CB = {v: 0.0 for v in G.nodes()}
    for s in G.nodes():
        dist, sigma, stack, preds = bfs_shortest_paths(G, s)
        delta = {v: 0.0 for v in G.nodes()}
        while stack:
            w = stack.pop()
            for v in preds[w]:
                delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                CB[w] += delta[w]
    # ненапрямлений граф: ділимо на 2; нормалізація на (n-1)(n-2)
    n = G.number_of_nodes()
    norm = 1.0 / ((n - 1) * (n - 2)) if n > 2 else 1.0
    for v in CB:
        CB[v] = CB[v] * norm  # вже без множника 2, бо стек рахує кожну пару один раз
    return CB


def eigenvector_centrality_power(G: nx.Graph, iters: int = 200, tol: float = 1e-6) -> Dict:
    """Власна центральність методом степеневої ітерації. O(k*m)."""
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    x = np.ones(n) / np.sqrt(n)
    A = nx.to_numpy_array(G, nodelist=nodes)
    for _ in range(iters):
        x_new = A @ x
        norm = np.linalg.norm(x_new)
        if norm < 1e-12:
            break
        x_new = x_new / norm
        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            break
        x = x_new
    return {nodes[i]: float(x[i]) for i in range(n)}


def pagerank_custom(G: nx.Graph, d: float = 0.85, iters: int = 100, tol: float = 1e-6) -> Dict:
    """
    PageRank через степеневу ітерацію з коефіцієнтом демпфування d.
    PR(v) = (1 - d)/n + d * sum(PR(u)/deg(u) for u in neigh(v)).
    """
    nodes = list(G.nodes())
    n = len(nodes)
    pr = {v: 1.0 / n for v in nodes}
    for _ in range(iters):
        new_pr = {v: (1.0 - d) / n for v in nodes}
        for u in nodes:
            deg_u = G.degree(u)
            if deg_u == 0:
                continue
            share = d * pr[u] / deg_u
            for w in G.neighbors(u):
                new_pr[w] += share
        diff = sum(abs(new_pr[v] - pr[v]) for v in nodes)
        pr = new_pr
        if diff < tol:
            break
    return pr


# =====================================================================
# БЛОК 4. Виявлення вузлів зчленування та мостів (Тар'ян)
# =====================================================================

def articulation_points_and_bridges(G: nx.Graph) -> Tuple[Set, List[Tuple]]:
    """
    Алгоритм Тар'яна: за один DFS знаходить вузли зчленування та мости.
    Складність O(n + m). Реалізовано ітеративно, щоб уникнути переповнення стеку.
    """
    timer = [0]
    disc: Dict = {}
    low: Dict = {}
    parent: Dict = {v: None for v in G.nodes()}
    ap: Set = set()
    bridges: List[Tuple] = []

    for start in G.nodes():
        if start in disc:
            continue
        stack = [(start, iter(G.neighbors(start)))]
        disc[start] = low[start] = timer[0]
        timer[0] += 1
        children_root = 0
        while stack:
            v, it = stack[-1]
            found_next = False
            for w in it:
                if w not in disc:
                    parent[w] = v
                    disc[w] = low[w] = timer[0]
                    timer[0] += 1
                    stack.append((w, iter(G.neighbors(w))))
                    if v == start:
                        children_root += 1
                    found_next = True
                    break
                elif w != parent[v]:
                    if disc[w] < low[v]:
                        low[v] = disc[w]
            if not found_next:
                stack.pop()
                if stack:
                    u = stack[-1][0]
                    if low[v] < low[u]:
                        low[u] = low[v]
                    if low[v] > disc[u]:
                        bridges.append(tuple(sorted((u, v))))
                    if u != start and low[v] >= disc[u]:
                        ap.add(u)
        if children_root > 1:
            ap.add(start)
    return ap, bridges


# =====================================================================
# БЛОК 5. k-core декомпозиція (власна реалізація)
# =====================================================================

def k_core_decomposition(G: nx.Graph) -> Dict:
    """
    Розрахунок k-core номера для кожного вузла через ітеративне видалення
    вузлів зі ступенем < k. Складність O(n + m).
    """
    degree = {v: G.degree(v) for v in G.nodes()}
    core: Dict = {}
    remaining = set(G.nodes())
    k = 0
    while remaining:
        while True:
            to_remove = [v for v in remaining if degree[v] <= k]
            if not to_remove:
                break
            for v in to_remove:
                core[v] = k
                remaining.discard(v)
                for w in G.neighbors(v):
                    if w in remaining:
                        degree[w] -= 1
        k += 1
    return core


# =====================================================================
# БЛОК 6. Композитний індекс критичності
# =====================================================================

@dataclass
class CriticalityWeights:
    degree: float = 0.15
    betweenness: float = 0.35
    closeness: float = 0.15
    pagerank: float = 0.15
    articulation: float = 0.20


def composite_criticality(metrics: Dict[str, Dict], articulation: Set,
                          weights: CriticalityWeights) -> Dict:
    """
    Композитний індекс критичності:
      CI(v) = w_d*C_D + w_b*C_B + w_c*C_C + w_pr*PR + w_ap*I(v in AP),
    де кожна метрика нормована на [0, 1] по максимуму.
    """
    def norm(d: Dict) -> Dict:
        m = max(d.values()) if d else 0.0
        if m == 0:
            return {v: 0.0 for v in d}
        return {v: val / m for v, val in d.items()}

    dn = norm(metrics["degree"])
    bn = norm(metrics["betweenness"])
    cn = norm(metrics["closeness"])
    pn = norm(metrics["pagerank"])
    ci: Dict = {}
    for v in dn:
        ap_flag = 1.0 if v in articulation else 0.0
        ci[v] = (weights.degree * dn[v]
                 + weights.betweenness * bn[v]
                 + weights.closeness * cn[v]
                 + weights.pagerank * pn[v]
                 + weights.articulation * ap_flag)
    return ci


# =====================================================================
# БЛОК 7. Симуляція відмов
# =====================================================================

def simulate_removal(G: nx.Graph, node) -> Dict:
    """Моделює видалення вузла та повертає метрики зв'язності."""
    if node not in G:
        return {}
    H = G.copy()
    H.remove_node(node)
    comps = list(nx.connected_components(H)) if H.number_of_nodes() > 0 else []
    largest = max((len(c) for c in comps), default=0)
    return {
        "вилучений": node,
        "вузлів_залишилось": H.number_of_nodes(),
        "ребер_залишилось": H.number_of_edges(),
        "компонент": len(comps),
        "найбільша_компонента": largest,
        "зв'язний": 1 if len(comps) == 1 else 0,
    }


def cascade_failure(G: nx.Graph, order: List) -> pd.DataFrame:
    """Каскадне вилучення вузлів у заданому порядку, рядок на крок."""
    H = G.copy()
    rows = []
    for i, v in enumerate(order, 1):
        if v not in H:
            continue
        H.remove_node(v)
        comps = list(nx.connected_components(H)) if H.number_of_nodes() > 0 else []
        largest = max((len(c) for c in comps), default=0)
        rows.append({
            "крок": i,
            "вилучений": v,
            "вузлів": H.number_of_nodes(),
            "ребер": H.number_of_edges(),
            "компонент": len(comps),
            "найбільша_компонента": largest,
            "частка_у_найбільшій": (largest / G.number_of_nodes()) if G.number_of_nodes() else 0,
        })
    return pd.DataFrame(rows)


# =====================================================================
# БЛОК 8. Візуалізація
# =====================================================================

def draw_network(G: nx.Graph, criticality: Dict, articulation: Set,
                 bridges: List[Tuple], title: str = "Граф мережі") -> plt.Figure:
    """Рендер графа з підсвіткою критичних вузлів та мостів."""
    fig, ax = plt.subplots(figsize=(10, 7))
    pos = nx.spring_layout(G, seed=42, k=0.9)
    nodes_list = list(G.nodes())
    values = np.array([criticality.get(v, 0.0) for v in nodes_list])
    sizes = (300 + 1200 * values).tolist()
    nx.draw_networkx_edges(G, pos, alpha=0.4, ax=ax)
    if bridges:
        nx.draw_networkx_edges(G, pos, edgelist=bridges, edge_color="red",
                               width=2.2, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=nodes_list,
                           node_size=sizes, node_color=values,
                           cmap=plt.cm.plasma, ax=ax)
    if articulation:
        ap_nodes = [v for v in nodes_list if v in articulation]
        ap_sizes = [sizes[i] * 1.15 for i, v in enumerate(nodes_list)
                    if v in articulation]
        nx.draw_networkx_nodes(G, pos, nodelist=ap_nodes,
                               node_size=ap_sizes,
                               edgecolors="red", linewidths=2.0,
                               node_color="none", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    return fig


# =====================================================================
# БЛОК 9. Аналітичний звіт
# =====================================================================

def run_full_analysis(G: nx.Graph,
                      weights: CriticalityWeights = CriticalityWeights()
                      ) -> Dict:
    """Повний аналітичний пакет, повертає словник з усіма результатами."""
    t0 = time.perf_counter()
    metrics = {
        "degree": degree_centrality(G),
        "betweenness": betweenness_centrality(G),
        "closeness": closeness_centrality(G),
        "eigenvector": eigenvector_centrality_power(G),
        "pagerank": pagerank_custom(G),
    }
    ap, bridges = articulation_points_and_bridges(G)
    core = k_core_decomposition(G)
    ci = composite_criticality(metrics, ap, weights)
    elapsed = time.perf_counter() - t0
    return {
        "metrics": metrics,
        "articulation": ap,
        "bridges": bridges,
        "core": core,
        "criticality": ci,
        "elapsed": elapsed,
    }


def metrics_to_dataframe(G: nx.Graph, report: Dict) -> pd.DataFrame:
    rows = []
    for v in G.nodes():
        rows.append({
            "вузол": v,
            "тип": G.nodes[v].get("kind", "-"),
            "deg": G.degree(v),
            "C_D": report["metrics"]["degree"][v],
            "C_B": report["metrics"]["betweenness"][v],
            "C_C": report["metrics"]["closeness"][v],
            "C_E": report["metrics"]["eigenvector"][v],
            "PR": report["metrics"]["pagerank"][v],
            "k_core": report["core"][v],
            "AP": "+" if v in report["articulation"] else "",
            "CI": report["criticality"][v],
        })
    df = pd.DataFrame(rows).sort_values("CI", ascending=False).reset_index(drop=True)
    return df


# =====================================================================
# БЛОК 10. Консольний режим
# =====================================================================

def run_console() -> None:
    print("=" * 70)
    print("  Веб-система виявлення критичних вузлів мережі (консольний режим)")
    print("=" * 70)
    G = build_corporate_network()
    print(f"Вузлів: {G.number_of_nodes()}, ребер: {G.number_of_edges()}")
    print(f"Зв'язний: {'ТАК' if nx.is_connected(G) else 'НІ'}")
    report = run_full_analysis(G)
    df = metrics_to_dataframe(G, report)
    print("\nТоп-10 критичних вузлів:")
    print(df.head(10).to_string(index=False))
    print(f"\nВузли зчленування ({len(report['articulation'])}): "
          f"{', '.join(sorted(report['articulation']))}")
    print(f"Мости ({len(report['bridges'])}):")
    for b in report["bridges"]:
        print(f"  {b[0]} — {b[1]}")
    out_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(out_dir, "criticality_report.csv")
    png_path = os.path.join(out_dir, "network_graph.png")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    fig = draw_network(G, report["criticality"], report["articulation"],
                       report["bridges"],
                       "Корпоративна мережа: критичність вузлів")
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    print(f"\nЗбережено: {png_path}, {csv_path}")
    print(f"Час аналізу: {report['elapsed']:.3f} с")


# =====================================================================
# БЛОК 11. Streamlit-інтерфейс
# =====================================================================

def run_streamlit() -> None:
    import streamlit as st

    st.set_page_config(page_title="Критичні вузли мережі",
                       page_icon="🛰️", layout="wide")
    st.title("🛰️ Веб-система виявлення критичних вузлів мережі")
    st.caption("Курсова робота з «Алгоритмізації та програмування».")

    with st.sidebar:
        st.header("Параметри мережі")
        source = st.radio("Джерело графа",
                          ["Корпоративна мережа (20 вузлів)",
                           "Випадковий граф Ердеша–Реньї",
                           "Завантажити CSV (edge list)"])
        if source == "Корпоративна мережа (20 вузлів)":
            G = build_corporate_network()
        elif source == "Випадковий граф Ердеша–Реньї":
            n = st.slider("Кількість вузлів n", 10, 80, 25)
            p = st.slider("Ймовірність ребра p", 0.05, 0.6, 0.15)
            seed = st.number_input("Seed", value=42, step=1)
            G = build_random_network(n, p, int(seed))
        else:
            up = st.file_uploader("edge list (CSV з колонками u,v)", type=["csv"])
            if up is None:
                st.info("Завантажте файл, щоб продовжити.")
                return
            df_edges = pd.read_csv(up)
            G = nx.from_pandas_edgelist(df_edges, df_edges.columns[0],
                                        df_edges.columns[1])
            for v in G.nodes():
                G.nodes[v]["kind"] = "host"

        st.header("Ваги композитного індексу")
        w_d = st.slider("w(deg)", 0.0, 1.0, 0.15, 0.05)
        w_b = st.slider("w(betw)", 0.0, 1.0, 0.35, 0.05)
        w_c = st.slider("w(close)", 0.0, 1.0, 0.15, 0.05)
        w_p = st.slider("w(pagerank)", 0.0, 1.0, 0.15, 0.05)
        w_a = st.slider("w(articulation)", 0.0, 1.0, 0.20, 0.05)
        weights = CriticalityWeights(w_d, w_b, w_c, w_p, w_a)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Вузлів", G.number_of_nodes())
    col2.metric("Ребер", G.number_of_edges())
    col3.metric("Зв'язний", "ТАК" if nx.is_connected(G) else "НІ")
    col4.metric("Діаметр",
                nx.diameter(G) if nx.is_connected(G) else "∞")

    with st.spinner("Обчислення метрик…"):
        report = run_full_analysis(G, weights)
    df = metrics_to_dataframe(G, report)

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Граф", "Метрики", "Вузли зчленування та мости", "Симуляція відмови"])

    with tab1:
        fig = draw_network(G, report["criticality"], report["articulation"],
                           report["bridges"], "Мережа з підсвіткою критичних вузлів")
        st.pyplot(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        st.download_button("⬇️ PNG", buf.getvalue(),
                           "network_graph.png", "image/png")

    with tab2:
        st.subheader("Таблиця метрик")
        st.dataframe(df.style.background_gradient(subset=["CI"],
                                                  cmap="Reds"),
                     use_container_width=True)
        st.download_button("⬇️ CSV",
                           df.to_csv(index=False).encode("utf-8-sig"),
                           "criticality_report.csv", "text/csv")
        st.subheader("Топ-5 за композитним індексом")
        st.bar_chart(df.head(5).set_index("вузол")["CI"])

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Вузли зчленування ({len(report['articulation'])}):**")
            if report["articulation"]:
                st.write(", ".join(sorted(report["articulation"])))
            else:
                st.write("—")
        with c2:
            st.markdown(f"**Мости ({len(report['bridges'])}):**")
            if report["bridges"]:
                for b in report["bridges"]:
                    st.write(f"• {b[0]} — {b[1]}")
            else:
                st.write("—")

    with tab4:
        st.subheader("Вплив вилучення вузла")
        node = st.selectbox("Вузол для вилучення",
                            options=list(df["вузол"]))
        if st.button("Запустити симуляцію"):
            res = simulate_removal(G, node)
            st.json(res)
        st.subheader("Каскадне вилучення за спаданням CI")
        top_k = st.slider("Скільки вузлів послідовно вилучати", 1,
                          min(10, G.number_of_nodes() - 1), 5)
        order = df["вузол"].head(top_k).tolist()
        cdf = cascade_failure(G, order)
        st.dataframe(cdf, use_container_width=True)
        st.line_chart(cdf.set_index("крок")["найбільша_компонента"])


# =====================================================================
# БЛОК 12. Точка входу
# =====================================================================

def main() -> int:
    parser = argparse.ArgumentParser(description="Критичні вузли мережі")
    parser.add_argument("--console", action="store_true",
                        help="Запустити консольний режим без Streamlit")
    args, _ = parser.parse_known_args()
    try:
        if args.console or "streamlit" not in sys.modules:
            run_console()
        else:
            run_streamlit()
    except Exception as exc:  # загальний запобіжник
        print(f"[ПОМИЛКА] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


# Streamlit виконує модуль зверху донизу — ініціюємо UI
if __name__ == "__main__":
    sys.exit(main())
else:
    # коли файл запущено через `streamlit run`, __name__ != "__main__"
    try:
        import streamlit  # noqa: F401
        run_streamlit()
    except ModuleNotFoundError:
        pass
