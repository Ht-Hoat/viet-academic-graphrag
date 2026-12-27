"""Pipeline 3 — GraphRAG: Local search (đi theo quan hệ trên đồ thị + vector) và Global search (tóm tắt cụm).

Luồng cho một câu hỏi:
  1. Phân tích câu hỏi (1 lượt LLM): LOCAL hay GLOBAL, và các thực thể được nhắc tới. Không có LLM thì dùng luật từ khoá.
  2. LOCAL — nối tên trong câu hỏi với thực thể trong đồ thị (khớp tên → tìm theo từ → cosine embedding),
     lấy đường ngắn nhất giữa các thực thể của câu hỏi (câu đa bước) + mở rộng 1–2 bước, xếp hạng đường đi,
     lấy chunk làm bằng chứng cho các cạnh, gộp với top-k vector như Naive RAG, rồi LLM trả lời.
  3. GLOBAL — chọn các cụm liên quan nhất, mỗi cụm cho một ý trả lời một phần (map), gộp lại (reduce).
     Không cụm nào đủ điểm thì quay về LOCAL.
"""
import hashlib
import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from itertools import chain, combinations, zip_longest
from pathlib import Path

import numpy as np

from src import config
from src.data.chunker import Chunk, to_chunk
from src.graph.extract import entity_key
from src.llm import call_llm, parse_json
from src.pipelines.base import Pipeline, answer_prompt
from src.text import content_tokens, nfc, phrase_text, unique

# Định nghĩa GLOBAL cũ ("xu hướng / tổng quan / chủ đề chính của cả kho") quá hẹp: câu hỏi tổng hợp kiểu "những bộ dữ
# liệu nào được các nghiên cứu trong kho sử dụng?" bị xếp LOCAL. Ranh giới mới: có xoay quanh thực thể tên riêng không.
ANALYZE_PROMPT = """Phân tích câu hỏi về kho tài liệu học thuật dưới đây.
- "type": "LOCAL" chỉ khi câu hỏi xoay quanh một hoặc vài thực thể có tên riêng (người, mô hình, công cụ, bộ dữ liệu,
  bài báo, tổ chức) — kể cả khi hỏi thực thể đó xuất hiện trong những tài liệu nào — hoặc hỏi chi tiết của một tài
  liệu cụ thể.
  "GLOBAL" cho mọi câu hỏi còn lại về kho tài liệu nói chung: chủ đề, xu hướng, thay đổi theo thời gian, các hướng
  tiếp cận một bài toán; liệt kê hoặc tổng hợp các phương pháp / công cụ / bộ dữ liệu / độ đo / khó khăn / hạn chế /
  tài liệu có trong kho.
  Ví dụ GLOBAL: "Các nghiên cứu về dịch máy trong kho dùng những cách tiếp cận nào?"; "Những thách thức chung khi
  xử lý văn bản mạng xã hội được các tài liệu nêu ra là gì?"
  Ví dụ LOCAL: "Mô hình XLM-R được những nghiên cứu nào sử dụng?"; "Bài báo gán nhãn từ loại của nhóm ĐHQG Hà Nội
  đạt độ chính xác bao nhiêu?"
- "entities": các thực thể được nhắc tới trong câu hỏi (tên riêng, mô hình, công cụ, bộ dữ liệu, tổ chức, khái niệm),
  giữ nguyên cách viết.

Câu hỏi: {question}

Chỉ trả về JSON: {{"type": "LOCAL", "entities": ["..."]}}"""

MAP_PROMPT = """Dưới đây là báo cáo tóm tắt một cụm tri thức trong kho tài liệu.

Tiêu đề: {title}
Tóm tắt: {summary}

Câu hỏi: {question}

Chỉ dựa vào báo cáo trên, viết ý trả lời một phần cho câu hỏi (2-4 câu, tiếng Việt) và chấm mức hữu ích 0-100
(0 nếu báo cáo không liên quan).
Chỉ trả về JSON: {{"answer": "...", "score": 0}}"""

REDUCE_PROMPT = """Bạn nhận được các ý trả lời một phần, mỗi ý rút ra từ một cụm tri thức trong kho tài liệu.

{partials}

Hãy tổng hợp thành câu trả lời hoàn chỉnh bằng tiếng Việt cho câu hỏi: {question}
Gộp các ý trùng nhau, sắp xếp theo mức quan trọng, ghi mã cụm [C#] sau mỗi ý.
Nếu các ý không đủ thông tin, hãy nói "Tôi không tìm thấy thông tin liên quan trong tài liệu."

Trả lời:"""

GLOBAL_HINTS = ("xu hướng", "tổng quan", "chủ đề chính", "các chủ đề", "nhìn chung", "toàn bộ tài liệu",
                "tổng kết", "hướng nghiên cứu chính", "những hướng nghiên cứu", "nói chung", "cả kho tài liệu")
# Câu hỏi nhắm tới loại thực thể nào → ưu tiên đường đi chạm tới loại đó ("... tổ chức nào?" → ORG)
TYPE_HINTS = {
    "ORG": ("tổ chức", "trường", "viện", "công ty", "cơ quan", "đơn vị", "nhóm nghiên cứu"),
    "PERSON": ("tác giả", "người", "nhà nghiên cứu", "ai đề xuất", "ai công bố"),
    "PAPER": ("bài báo", "công trình", "giáo trình"),
    "DATASET": ("bộ dữ liệu", "dữ liệu", "dataset", "kho ngữ liệu", "benchmark"),
    "METRIC": ("độ đo", "chỉ số", "đánh giá bằng"),
    "METHOD": ("phương pháp", "mô hình", "thuật toán", "kỹ thuật", "kiến trúc"),
    "TOOL": ("công cụ", "thư viện", "bộ công cụ"),
    "TASK": ("bài toán", "ứng dụng", "nhiệm vụ"),
}
# Động từ trong câu hỏi → loại quan hệ mà đường đi nên đi qua ("phát triển" → đề_xuất, "dựa trên" → sử_dụng)
RELATION_HINTS = {
    "đề_xuất": ("đề xuất", "phát triển", "công bố", "giới thiệu", "tạo ra"),
    "sử_dụng": ("dựa trên", "sử dụng", "dùng", "kế thừa"),
    "cải_tiến": ("cải tiến", "mở rộng"),
    "tác_giả_của": ("tác giả", "viết"),
    "thuộc_về": ("thuộc", "làm việc", "trực thuộc"),
    "huấn_luyện_trên": ("huấn luyện",),
    "đánh_giá_trên": ("đánh giá", "đo"),
    "giải_quyết": ("giải quyết", "áp dụng", "dùng cho", "bài toán"),
    "so_sánh_với": ("so sánh", "khác", "giống"),
    "thành_phần_của": ("thành phần", "gồm", "thuộc bộ"),
}


def heuristic_type(question: str) -> str:
    """Phân loại LOCAL/GLOBAL bằng từ khoá — dùng khi không có LLM hoặc LLM lỗi."""
    phrase = phrase_text(question)
    return "GLOBAL" if any(f" {hint} " in phrase for hint in GLOBAL_HINTS) else "LOCAL"


def question_type_hints(question: str) -> set[str]:
    """Loại thực thể mà câu hỏi đang hỏi tới. Ưu tiên cụm "<loại> nào/gì" ("tổ chức nào" → ORG): trong lĩnh vực NLP
    từ "mô hình" có mặt ở gần như mọi câu hỏi, nếu tính hết mọi từ khoá thì gợi ý METHOD áp đảo và mất tác dụng."""
    phrase = phrase_text(question)
    asked = {etype for etype, hints in TYPE_HINTS.items()
             if any(f" {hint} {wh} " in phrase for hint in hints for wh in ("nào", "gì"))}
    return asked or {etype for etype, hints in TYPE_HINTS.items() if any(f" {hint} " in phrase for hint in hints)}


def question_relation_hints(question: str) -> set[str]:
    phrase = phrase_text(question)
    return {rel for rel, hints in RELATION_HINTS.items() if any(f" {hint} " in phrase for hint in hints)}


def path_to_text(path: dict) -> str:
    """Viết đường đi thành câu, giữ đúng chiều quan hệ và đủ node trung gian."""
    names = {n["key"]: n["name"] for n in path["nodes"]}
    return "; ".join(
        f"{names.get(r['source'], r['source'])} --({r['type'].replace('_', ' ')})--> {names.get(r['target'], r['target'])}"
        for r in path["rels"]
    )


def rank_paths(paths: list[dict], seed_keys: set[str], type_hints: set[str],
               relation_hints: set[str] | None = None) -> list[dict]:
    """Bỏ trùng và xếp hạng đường đi. Điểm cộng cho: đường nối ≥2 thực thể của câu hỏi (ca đa bước), đường chạm
    loại thực thể mà câu hỏi hỏi tới, đường đi qua các loại quan hệ mà câu hỏi nhắc tới, đường ngắn, cạnh xuất
    hiện nhiều lần trong kho."""
    relation_hints = relation_hints or set()
    best: dict[frozenset, tuple[float, dict]] = {}
    for path in paths:
        rels = path.get("rels") or []
        if not rels:
            continue
        signature = frozenset((r["source"], r["type"], r["target"]) for r in rels)
        keys = {n["key"] for n in path["nodes"]}
        weight = sum(r.get("weight") or 1 for r in rels) / len(rels)
        score = 1.0 / len(rels) + 0.05 * min(weight, 10)
        if len(keys & seed_keys) >= 2:
            score += 2.0
        if any(n["type"] in type_hints for n in path["nodes"] if n["key"] not in seed_keys):
            score += 1.0
        if relation_hints:
            score += 1.5 * len(relation_hints & {r["type"] for r in rels}) / len(relation_hints)
        if signature not in best or score > best[signature][0]:
            best[signature] = (score, path)
    return [path for _, path in sorted(best.values(), key=lambda item: -item[0])]


def merge_chunks(vector_chunks: list[Chunk], graph_chunks: list[Chunk], max_chars: int) -> list[Chunk]:
    """Xen kẽ chunk từ vector search và chunk từ đồ thị, bỏ trùng, dừng khi hết ngân sách ký tự."""
    merged, seen_ids, seen_texts, total = [], set(), set(), 0
    for chunk in chain.from_iterable(zip_longest(vector_chunks, graph_chunks)):
        if chunk is None or chunk.id in seen_ids or chunk.text in seen_texts:
            continue
        if merged and total + len(chunk.text) > max_chars:
            continue
        seen_ids.add(chunk.id)
        seen_texts.add(chunk.text)
        merged.append(chunk)
        total += len(chunk.text)
    return merged


def paths_to_subgraph(paths: list[dict], seed_keys: set[str]) -> dict:
    """Dữ liệu vẽ đồ thị con cho giao diện."""
    nodes, edges = {}, {}
    for path in paths:
        for node in path["nodes"]:
            nodes.setdefault(node["key"], {"id": node["key"], "label": node["name"], "type": node["type"],
                                           "seed": node["key"] in seed_keys})
        for rel in path["rels"]:
            edges.setdefault((rel["source"], rel["type"], rel["target"]),
                             {"source": rel["source"], "target": rel["target"], "label": rel["type"]})
    return {"nodes": list(nodes.values()), "edges": list(edges.values())}


def communities_to_subgraph(communities: list[dict]) -> dict:
    nodes, edges = {}, {}
    for community in communities:
        for member in community.get("members", []):
            nodes.setdefault(member["key"], {"id": member["key"], "label": member["name"],
                                             "type": member.get("type"), "community": community["id"]})
    for community in communities:
        for rel in community.get("relations", []):
            if rel["source"] in nodes and rel["target"] in nodes:
                edges.setdefault((rel["source"], rel["type"], rel["target"]),
                                 {"source": rel["source"], "target": rel["target"], "label": rel["type"]})
    return {"nodes": list(nodes.values()), "edges": list(edges.values())}


def _unit_rows(matrix) -> np.ndarray:
    matrix = np.asarray(matrix, dtype="float32")
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    return matrix / np.clip(norms, 1e-9, None)


class EntityLinker:
    """Nối tên trong câu hỏi với thực thể trong đồ thị: khớp tên / tên gọi khác → tìm theo từ (fulltext) →
    cosine embedding; kèm quét các tên thực thể xuất hiện nguyên văn trong câu hỏi (phòng khi LLM bỏ sót)."""

    def __init__(self, store, embedder=None, exclude=None):
        self.store = store
        self.exclude = set(exclude or ())  # key thực thể chung chung, không dùng làm điểm xuất phát
        self.embedder = embedder
        self._entities = None
        self._alias_to_key = {}
        self._pattern = None
        self._name_keys = None
        self._name_vectors = None

    def _load(self):
        if self._entities is not None:
            return
        rows = self.store.entity_index()
        self._entities = {row["key"]: row for row in rows}
        for row in rows:
            for alias in [row["name"], *(row.get("aliases") or [])]:
                key = entity_key(alias)
                if key:
                    self._alias_to_key.setdefault(key, row["key"])
        names = sorted((n for n in self._alias_to_key if len(n) >= 2), key=len, reverse=True)
        if names:
            self._pattern = re.compile(rf"(?<!\w)(?:{'|'.join(re.escape(n) for n in names)})(?!\w)", re.IGNORECASE)

    def link(self, question: str, mentions: list[str], limit: int | None = None) -> list[dict]:
        self._load()
        keys = []
        for mention in mentions:
            key = self._match_mention(mention)
            if key and key not in keys and key not in self.exclude:
                keys.append(key)
        if self._pattern:
            for match in self._pattern.finditer(nfc(question)):
                key = self._alias_to_key.get(entity_key(match.group()))
                if key and key not in keys and key not in self.exclude:
                    keys.append(key)
        return [self._entities[key] for key in keys[:limit or config.MAX_SEED_ENTITIES] if key in self._entities]

    def _match_mention(self, mention: str) -> str | None:
        key = entity_key(mention)
        if not key:
            return None
        if key in self._alias_to_key:
            return self._alias_to_key[key]
        mention_tokens = content_tokens(key)
        for row in self.store.search_entities(mention, 5):
            if mention_tokens and len(mention_tokens & content_tokens(row["name"])) / len(mention_tokens) >= 0.5:
                return row["key"]
        return self._match_by_embedding(mention)

    def _entity_vectors(self):
        """Embedding tên thực thể, cache ra đĩa theo mã băm danh sách tên — chỉ tính lại khi đồ thị đổi."""
        keys = list(self._entities)
        names = [self._entities[key]["name"] for key in keys]
        digest = hashlib.sha1(("|".join(names) + str(getattr(self.embedder, "model_name", ""))).encode("utf-8")).hexdigest()[:16]
        path = Path(config.ENTITY_VECTORS_FILE)
        if path.exists():
            try:
                cached = np.load(path, allow_pickle=False)
                if str(cached["digest"]) == digest:
                    return keys, cached["vectors"]
            except (OSError, ValueError, KeyError):
                pass  # cache hỏng thì tính lại
        vectors = _unit_rows(self.embedder.embed_documents(names))
        if config.READ_ONLY_CACHE:
            return keys, vectors
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, digest=np.array(digest), vectors=vectors)
        return keys, vectors

    def _match_by_embedding(self, mention: str) -> str | None:
        if self.embedder is None or not self._entities:
            return None
        if self._name_vectors is None:
            self._name_keys, self._name_vectors = self._entity_vectors()
        scores = self._name_vectors @ _unit_rows(self.embedder.embed_query(mention))
        best = int(scores.argmax())
        return self._name_keys[best] if scores[best] >= config.ENTITY_LINK_MIN_SIM else None


class GraphRAG(Pipeline):
    key = "graph"
    method = config.METHODS["graph"]

    def __init__(self, store, llm=None, vectorstore=None, embedder=None, communities=None, exclude=None,
                 method: str | None = None):
        super().__init__(llm)
        self.method = method or self.method
        self._analysis = None if exclude is None else {}  # chỉ bản thí nghiệm nhớ kết quả phân tích
        self.store = store
        self.vectorstore = vectorstore
        self.embedder = embedder if embedder is not None else getattr(vectorstore, "embedder", None)
        self.communities = communities or []
        self.linker = EntityLinker(store, self.embedder, exclude)
        self._community_vectors = None

    # ===== Phân tích câu hỏi =====
    def analyze(self, question: str) -> dict:
        """Nhớ kết quả theo câu hỏi: các bản thí nghiệm dùng chung một GraphRAG nên phải xuất phát từ cùng thực thể."""
        if self._analysis is None:
            return self._analyze(question)
        if question not in self._analysis:
            self._analysis[question] = self._analyze(question)
        return dict(self._analysis[question])

    def _analyze(self, question: str) -> dict:
        """Gộp phân loại LOCAL/GLOBAL và trích thực thể vào 1 lượt gọi LLM; lỗi thì quay về luật từ khoá."""
        fallback = {"type": heuristic_type(question), "entities": [], "analysis_fallback": True}
        if self.llm is None:
            return fallback
        try:
            parsed = parse_json(call_llm(self.llm, ANALYZE_PROMPT.format(question=question), retries=1))
        except Exception:
            return fallback
        if not parsed:
            return fallback
        kind = str(parsed.get("type", "")).upper()
        raw_entities = parsed.get("entities") if isinstance(parsed.get("entities"), list) else []
        return {"analysis_fallback": kind not in ("LOCAL", "GLOBAL"),
                "type": kind if kind in ("LOCAL", "GLOBAL") else fallback["type"],
                "entities": [e for e in raw_entities if isinstance(e, str) and e.strip()]}

    # ===== Local search =====
    def find_paths(self, question: str, mentions: list[str] | None = None) -> tuple[list[dict], list[dict]]:
        """Thực thể xuất phát và các đường quan hệ đã xếp hạng."""
        seeds = self.linker.link(question, mentions or [])
        seed_keys = [seed["key"] for seed in seeds]
        paths = []
        if len(seed_keys) >= 2:
            paths += self.store.shortest_paths(list(combinations(seed_keys, 2)), max_hops=config.GRAPH_HOPS * 2)
        type_hints = question_type_hints(question)
        if seed_keys:
            paths += self.store.expand_paths(seed_keys, config.GRAPH_HOPS, config.MAX_NODE_DEGREE,
                                             config.PATHS_PER_SEED)
            if type_hints:
                # Thêm một lượt chỉ lấy đường kết thúc ở loại thực thể được hỏi: thực thể có nhiều cạnh nặng ký
                # (VD PhoBERT) sẽ chiếm hết suất ứng viên, đường đúng nhưng nhẹ ký bị loại trước khi được xếp hạng
                paths += self.store.expand_paths(seed_keys, config.GRAPH_HOPS, config.MAX_NODE_DEGREE,
                                                 config.PATHS_PER_SEED, end_types=sorted(type_hints))
        paths = rank_paths(paths, set(seed_keys), type_hints,
                           question_relation_hints(question))[:config.MAX_GRAPH_PATHS]
        return seeds, paths

    def retrieve(self, question: str, mentions: list[str] | None = None) -> dict:
        """Truy hồi local (không sinh câu trả lời): thực thể xuất phát → đường quan hệ → chunk bằng chứng,
        gộp với top-k vector."""
        start = time.perf_counter()
        seeds, paths = self.find_paths(question, mentions)
        seed_keys = [seed["key"] for seed in seeds]
        graph_chunks = self._graph_chunks(paths, seed_keys)
        graph_time = time.perf_counter() - start

        start = time.perf_counter()
        vector_chunks = (self.vectorstore.similarity_search(question, k=config.TOP_K_FINAL)
                         if self.vectorstore is not None else [])
        vector_time = time.perf_counter() - start

        facts = [path_to_text(path) for path in paths]
        budget = config.MAX_CONTEXT_CHARS - sum(len(fact) for fact in facts)
        return {"chunks": merge_chunks(vector_chunks, graph_chunks, budget), "facts": facts,
                "search_type": "Local", "seed_entities": [seed["name"] for seed in seeds], "graph_paths": facts,
                "subgraph": paths_to_subgraph(paths, set(seed_keys)),
                "timings": {"graph": graph_time, "vector": vector_time}}

    def _graph_chunks(self, paths: list[dict], seed_keys: list[str], limit: int | None = None) -> list[Chunk]:
        """Chunk làm bằng chứng cho các cạnh trên đường đi, rồi tới chunk nhắc tới nhiều thực thể trên đường nhất."""
        limit = limit or config.MAX_GRAPH_CHUNKS
        evidence = unique(cid for path in paths for rel in path["rels"] for cid in (rel.get("chunk_ids") or []))
        path_keys = unique(chain(seed_keys, (node["key"] for path in paths for node in path["nodes"])))
        mentioned = ([row["id"] for row in self.store.chunks_for_entities(path_keys, limit)]
                     if path_keys and len(evidence) < limit else [])
        ids = unique(chain(evidence[:limit], mentioned))[:limit]
        if not ids:
            return []
        rows = {row["id"]: row for row in self.store.chunks_by_ids(ids)}
        return [to_chunk(rows[cid]) for cid in ids if cid in rows]

    # ===== Global search =====
    def rank_communities(self, question: str, top_k: int) -> list[dict]:
        """Chọn cụm liên quan nhất: cosine trên embedding bản tóm tắt; không có embedder thì đếm từ chung."""
        if not self.communities:
            return []
        texts = [f"{c['title']}. {c['summary']}" for c in self.communities]
        if self.embedder is not None:
            if self._community_vectors is None:
                self._community_vectors = _unit_rows(self.embedder.embed_documents(texts))
            scores = list(self._community_vectors @ _unit_rows(self.embedder.embed_query(question)))
        else:
            question_tokens = content_tokens(question)
            scores = [len(question_tokens & content_tokens(text + " " + " ".join(m["name"] for m in c.get("members", []))))
                      for c, text in zip(self.communities, texts)]
        order = sorted(range(len(self.communities)), key=lambda i: (-scores[i], -self.communities[i]["size"]))
        return [self.communities[i] for i in order[:top_k]]

    def _map_communities(self, question: str, communities: list[dict]) -> list[tuple[dict, dict]]:
        """Map: mỗi cụm cho một ý trả lời một phần kèm điểm hữu ích, bỏ ý dưới ngưỡng. Chạy song song nhưng vẫn
        giãn nhịp theo giới hạn request/phút. Mọi lượt đều lỗi thì báo lỗi — lặng lẽ quay về local search sẽ
        khiến bảng so sánh ghi nhầm câu GLOBAL thành Local mà không ai biết."""
        failures = []

        def ask(community):
            prompt = MAP_PROMPT.format(title=community["title"], summary=community["summary"], question=question)
            try:
                parsed = parse_json(call_llm(self.llm, prompt, retries=2, throttle=True)) or {}
            except Exception as exc:
                failures.append(exc)
                return None
            try:
                score = float(parsed.get("score", 0))
            except (TypeError, ValueError):
                score = 0.0
            answer = str(parsed.get("answer") or "").strip()
            return {"answer": answer, "score": score} if answer and score >= config.GLOBAL_MIN_SCORE else None

        with ThreadPoolExecutor(max_workers=max(1, len(communities))) as pool:
            # Each thread needs its own context sharing the row's usage collector.
            futures = [pool.submit(copy_context().run, ask, c) for c in communities]
            results = [future.result() for future in futures]
        if len(failures) == len(communities):
            raise RuntimeError("Global search: mọi lượt gọi LLM ở bước map đều lỗi") from failures[-1]
        return sorted([(c, r) for c, r in zip(communities, results) if r], key=lambda item: -item[1]["score"])

    def _global_search(self, question: str, generate: bool, timings: dict, start: float) -> dict | None:
        """Trả None nếu chưa có tóm tắt cụm hoặc không cụm nào liên quan → quay về local search."""
        t = time.perf_counter()
        selected = self.rank_communities(question, config.GLOBAL_TOP_COMMUNITIES)
        timings["communities"] = time.perf_counter() - t
        if not selected:
            return None
        answer, used = "", selected
        if generate:
            t = time.perf_counter()
            partials = self._map_communities(question, selected)
            if not partials:
                return None
            used = [community for community, _ in partials]
            partial_text = "\n\n".join(f"[C{c['id']}] (điểm {r['score']:.0f}) {r['answer']}" for c, r in partials)
            answer = self.complete(REDUCE_PROMPT.format(partials=partial_text, question=question))
            timings["generate"] = time.perf_counter() - t
        result = self.make_result(question, answer, [], [], timings, start, search_type="Global",
                                  seed_entities=[], graph_paths=[], subgraph=communities_to_subgraph(used),
                                  communities=[{"id": c["id"], "title": c["title"]} for c in used],
                                  # False khi chỉ truy hồi: ngữ cảnh chưa qua bộ lọc điểm của bước map
                                  map_filtered=generate)
        result["contexts"] = [f"{c['title']}: {c['summary']}" for c in used]
        result["sources"] = ([f"Cụm tri thức C{c['id']}: {c['title']}" for c in used]
                             + unique(source for c in used for source in c.get("sources", [])))
        return result

    # ===== Pipeline =====
    def query(self, question: str, generate: bool = True) -> dict:
        start = time.perf_counter()
        timings = {}
        t = time.perf_counter()
        analysis = self.analyze(question)
        timings["analyze"] = time.perf_counter() - t
        if config.GRAPH_SEARCH_MODE in ("local", "global"):
            analysis["type"] = config.GRAPH_SEARCH_MODE.upper()

        if analysis["type"] == "GLOBAL":
            result = self._global_search(question, generate, timings, start)
            if result is not None:
                result["analysis_fallback"] = analysis["analysis_fallback"]
                return result

        retrieved = self.retrieve(question, analysis["entities"])
        timings.update(retrieved.pop("timings"))
        chunks, facts = retrieved.pop("chunks"), retrieved.pop("facts")
        answer = ""
        if generate:
            t = time.perf_counter()
            answer = self.complete(answer_prompt(question, chunks, facts))
            timings["generate"] = time.perf_counter() - t
        result = self.make_result(question, answer, chunks, facts, timings, start,
                                  analysis_fallback=analysis["analysis_fallback"], **retrieved)
        if facts:
            result["sources"].append(f"Đồ thị tri thức: {len(facts)} đường quan hệ")
        return result
