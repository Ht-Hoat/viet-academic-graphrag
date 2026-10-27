"""Dựng đồ thị tri thức (offline): LLM trích thực thể–quan hệ từ từng đoạn → chuẩn hoá → gộp → ghi vào store.

Những điểm chính để giải thích khi bảo vệ:
- Schema cố định (config.ENTITY_TYPES / RELATION_TYPES): nhãn tự do làm đồ thị vỡ vụn; nhãn lạ bị gom về
  "liên_quan_đến", nhãn bị động ("được_đề_xuất_bởi") bị đảo chiều về dạng chủ động.
- Chuẩn hoá tên: NFC, bỏ tiền tố chung chung ("mô hình PhoBERT" → "PhoBERT"), gộp khác hoa/thường.
- Gộp các chunk liền nhau tới EXTRACT_UNIT_CHARS cho mỗi lần gọi LLM (đỡ tốn lượt gọi), nhưng nguồn của từng
  thực thể/quan hệ vẫn ghi về đúng chunk nhắc tới nó.
- Cache theo đơn vị trích xuất (data/graph/extractions.jsonl): chạy lại / bị ngắt giữa chừng không tốn thêm quota.
- Output dạng mảng gọn [["tên", "LOẠI"]] thay vì object dài → ít token đầu ra hơn.
"""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src import config
from src.data.chunker import Chunk, to_chunk
from src.llm import call_llm, model_name, parse_json
from src.text import nfc

PROMPT_VERSION = "v1"
MAX_NAME_LEN = 120

TYPE_ALIASES = {
    "ORGANIZATION": "ORG", "ORGANISATION": "ORG", "INSTITUTION": "ORG", "COMPANY": "ORG",
    "AUTHOR": "PERSON", "RESEARCHER": "PERSON",
    "ARTICLE": "PAPER", "PUBLICATION": "PAPER", "BOOK": "PAPER",
    "MODEL": "METHOD", "ALGORITHM": "METHOD", "TECHNIQUE": "METHOD", "ARCHITECTURE": "METHOD", "APPROACH": "METHOD",
    "TOOLKIT": "TOOL", "LIBRARY": "TOOL", "SOFTWARE": "TOOL", "FRAMEWORK": "TOOL",
    "CORPUS": "DATASET", "BENCHMARK": "DATASET", "DATA": "DATASET",
    "MEASURE": "METRIC", "SCORE": "METRIC",
    "PROBLEM": "TASK", "APPLICATION": "TASK",
}
RELATION_ALIASES = {
    "is_a": "là_một", "part_of": "thành_phần_của", "bao_gồm_trong": "thành_phần_của",
    "uses": "sử_dụng", "dùng": "sử_dụng", "dựa_trên": "sử_dụng", "based_on": "sử_dụng", "kế_thừa": "sử_dụng",
    "improves": "cải_tiến", "extends": "cải_tiến", "mở_rộng": "cải_tiến",
    "proposes": "đề_xuất", "giới_thiệu": "đề_xuất", "phát_triển": "đề_xuất", "công_bố": "đề_xuất",
    "author_of": "tác_giả_của", "viết": "tác_giả_của",
    "belongs_to": "thuộc_về", "làm_việc_tại": "thuộc_về", "affiliated_with": "thuộc_về",
    "trained_on": "huấn_luyện_trên", "được_huấn_luyện_trên": "huấn_luyện_trên", "huấn_luyện_bằng": "huấn_luyện_trên",
    "evaluated_on": "đánh_giá_trên", "được_đánh_giá_trên": "đánh_giá_trên", "đo_bằng": "đánh_giá_trên",
    "applied_to": "giải_quyết", "áp_dụng_cho": "giải_quyết", "dùng_cho": "giải_quyết", "solves": "giải_quyết",
    "compared_with": "so_sánh_với", "related_to": "liên_quan_đến",
}
# Nhãn bị động: đảo chiều nguồn/đích rồi dùng nhãn chủ động
REVERSE_RELATION_ALIASES = {
    "được_đề_xuất_bởi": "đề_xuất", "đề_xuất_bởi": "đề_xuất", "proposed_by": "đề_xuất",
    "được_phát_triển_bởi": "đề_xuất", "phát_triển_bởi": "đề_xuất", "developed_by": "đề_xuất",
    "được_công_bố_bởi": "đề_xuất", "viết_bởi": "tác_giả_của", "written_by": "tác_giả_của",
    "được_sử_dụng_bởi": "sử_dụng", "used_by": "sử_dụng",
    "bao_gồm": "thành_phần_của", "has_part": "thành_phần_của", "được_cải_tiến_bởi": "cải_tiến",
}
# Từ chung chung đứng trước tên riêng: "mô hình PhoBERT" → "PhoBERT"
GENERIC_PREFIXES = ("mô hình ", "phương pháp ", "thuật toán ", "kỹ thuật ", "kiến trúc ", "bài báo ", "công cụ ",
                    "thư viện ", "bộ công cụ ", "khái niệm ", "tổ chức ", "bộ dữ liệu ", "độ đo ")

EXTRACT_PROMPT = """Bạn là chuyên gia xây dựng đồ thị tri thức từ tài liệu học thuật tiếng Việt về xử lý ngôn ngữ tự nhiên.
Hãy trích xuất các thực thể quan trọng và quan hệ giữa chúng từ đoạn văn ở cuối.

Loại thực thể được phép:
{entity_types}

Loại quan hệ được phép (hướng: nguồn → đích):
{relation_types}

Quy tắc:
- Chỉ lấy thông tin có trong đoạn văn, không suy diễn.
- Giữ nguyên tên riêng / thuật ngữ như trong văn bản; bỏ các từ chung như "mô hình", "phương pháp" đứng trước tên riêng.
- Nguồn và đích của quan hệ phải là tên một thực thể có trong "entities".
- Tối đa 15 thực thể và 20 quan hệ.

Định dạng trả về (mảng gọn để tiết kiệm token):
{{"entities": [["tên", "LOẠI"], ...], "relations": [["nguồn", "quan_hệ", "đích"], ...]}}

Ví dụ:
Đoạn văn: "PhoBERT do VinAI Research phát triển, dựa trên RoBERTa và được dùng cho bài toán nhận dạng thực thể."
Kết quả:
{{"entities": [["PhoBERT", "METHOD"], ["VinAI Research", "ORG"], ["RoBERTa", "METHOD"], ["nhận dạng thực thể", "TASK"]],
 "relations": [["VinAI Research", "đề_xuất", "PhoBERT"], ["PhoBERT", "sử_dụng", "RoBERTa"], ["PhoBERT", "giải_quyết", "nhận dạng thực thể"]]}}

Chỉ trả về một object JSON theo định dạng trên, không giải thích thêm.

Đoạn văn:
\"\"\"
{text}
\"\"\""""


# ===== Chuẩn hoá =====
def _strip_prefixes(name: str) -> str:
    """Bỏ (các) tiền tố chung chung nếu phần còn lại là tên riêng: "phương pháp mô hình PhoBERT" → "PhoBERT",
    nhưng "mô hình ngôn ngữ" giữ nguyên vì "ngôn ngữ" không phải tên riêng."""
    for prefix in GENERIC_PREFIXES:
        if name[:len(prefix)].lower() == prefix:
            rest = _strip_prefixes(name[len(prefix):])
            if rest[:1] and (rest[:1].isupper() or rest[:1].isdigit()):
                return rest
    return name


def clean_name(name) -> str:
    """NFC, gộp khoảng trắng, bỏ dấu câu bao quanh, bỏ tiền tố chung chung đứng trước tên riêng."""
    if not isinstance(name, str):
        return ""
    name = re.sub(r"\s+", " ", nfc(name)).strip().strip("\"'“”‘’`.,;:()[]{}").strip()
    return _strip_prefixes(name)


def entity_key(name) -> str:
    return clean_name(name).lower()


def normalize_type(value) -> str:
    value = re.sub(r"[\s-]+", "_", str(value or "").strip().upper())
    value = TYPE_ALIASES.get(value, value)
    return value if value in config.ENTITY_TYPES else "CONCEPT"


def normalize_relation(label) -> tuple[str, bool]:
    """Trả (nhãn chuẩn, có_đảo_chiều). Nhãn lạ → 'liên_quan_đến'."""
    label = re.sub(r"[\s-]+", "_", nfc(label).strip().lower())
    if label in REVERSE_RELATION_ALIASES:
        return REVERSE_RELATION_ALIASES[label], True
    label = RELATION_ALIASES.get(label, label)
    return (label if label in config.RELATION_TYPES else "liên_quan_đến"), False


def _entity_fields(item) -> tuple:
    if isinstance(item, dict):
        return item.get("name"), item.get("type")
    if isinstance(item, (list, tuple)) and item:
        return item[0], item[1] if len(item) > 1 else None
    return None, None


def _relation_fields(item) -> tuple:
    if isinstance(item, dict):
        return item.get("source"), item.get("relation") or item.get("type"), item.get("target")
    if isinstance(item, (list, tuple)) and len(item) == 3:
        return tuple(item)
    return None, None, None


def clean_extraction(raw) -> dict:
    """Làm sạch output LLM: bỏ mục sai định dạng, chuẩn hoá loại/quan hệ, tự thêm thực thể mà quan hệ nhắc tới
    (nếu không, quan hệ trỏ tới thực thể "lạ" sẽ bị rơi khi ghi đồ thị). Nhận cả dạng mảng gọn lẫn dạng object."""
    raw = raw if isinstance(raw, dict) else {}
    raw_entities = raw.get("entities") if isinstance(raw.get("entities"), list) else []
    raw_relations = raw.get("relations") if isinstance(raw.get("relations"), list) else []
    entities: dict[str, dict] = {}
    relations, dropped = [], 0

    for item in raw_entities:
        name, etype = _entity_fields(item)
        name = clean_name(name)
        if name and len(name) <= MAX_NAME_LEN:
            entities.setdefault(name.lower(), {"name": name, "type": normalize_type(etype), "inferred": False})

    for item in raw_relations:
        source, label, target = _relation_fields(item)
        source, target = clean_name(source), clean_name(target)
        if not source or not target or source.lower() == target.lower() or max(len(source), len(target)) > MAX_NAME_LEN:
            dropped += 1
            continue
        rel_type, reverse = normalize_relation(label)
        if reverse:
            source, target = target, source
        for name in (source, target):
            entities.setdefault(name.lower(), {"name": name, "type": "CONCEPT", "inferred": True})
        relations.append({"source": source, "relation": rel_type, "target": target})

    return {"entities": list(entities.values()), "relations": relations,
            "raw_relations": len(raw_relations), "dropped_relations": dropped}


# ===== Trích xuất =====
def group_chunks(chunks: list[Chunk], max_chars: int | None = None) -> list[list[Chunk]]:
    """Gộp các chunk liền nhau cùng file thành đơn vị trích xuất ≤ max_chars để giảm số lần gọi LLM."""
    max_chars = max_chars or config.EXTRACT_UNIT_CHARS
    units, current, size = [], [], 0
    for chunk in chunks:
        if current and (current[-1].source != chunk.source or size + len(chunk.text) > max_chars):
            units.append(current)
            current, size = [], 0
        current.append(chunk)
        size += len(chunk.text)
    if current:
        units.append(current)
    return units


def unit_id_for(unit: list[Chunk], model: str) -> str:
    """Khoá cache: đổi chunk, đổi prompt hay đổi model đều ra khoá mới → tự trích xuất lại, không lẫn kết quả cũ."""
    key = "|".join(c.id for c in unit) + f"|{PROMPT_VERSION}|{model}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


class ExtractionCache:
    """Cache kết quả trích xuất (JSONL ghi nối tiếp từng dòng) — tắt máy giữa chừng thì lần sau chạy tiếp."""

    def __init__(self, path=None):
        self.path = Path(path or config.EXTRACTION_CACHE)
        self.items: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # dòng ghi dở khi bị ngắt
                self.items[row["unit_id"]] = row["result"]

    def __len__(self):
        return len(self.items)

    def get(self, unit_id: str) -> dict | None:
        return self.items.get(unit_id)

    def put(self, unit_id: str, chunk_ids: list[str], result: dict):
        self.items[unit_id] = result
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"unit_id": unit_id, "chunk_ids": chunk_ids, "result": result}, ensure_ascii=False) + "\n")


def build_extract_prompt(text: str) -> str:
    return EXTRACT_PROMPT.format(
        entity_types="\n".join(f"- {name}: {desc}" for name, desc in config.ENTITY_TYPES.items()),
        relation_types="\n".join(f"- {name}: {desc}" for name, desc in config.RELATION_TYPES.items()),
        text=text,
    )


def estimate_extraction(chunks: list, chars_per_token: float = 3.0, output_tokens: int = 300) -> dict:
    """Ước tính số lượt gọi và số token trước khi chạy thật — để tính xem quota API có đủ không.
    Tiếng Việt có dấu tốn token hơn tiếng Anh; ~3 ký tự/token chỉ là con số thô, nên chạy thử để đo lại."""
    units = group_chunks([to_chunk(c) for c in chunks])
    prompt_chars = len(build_extract_prompt(""))
    text_chars = sum(len(c.text) for unit in units for c in unit)
    input_tokens = (prompt_chars * len(units) + text_chars) / chars_per_token
    return {"units": len(units), "llm_calls": len(units), "text_chars": text_chars,
            "approx_input_tokens": int(input_tokens), "approx_output_tokens": output_tokens * len(units),
            "approx_total_tokens": int(input_tokens + output_tokens * len(units))}


def extract_units(units: list[list[Chunk]], llm, cache: ExtractionCache, model: str,
                  progress: bool = True) -> list[tuple[list[Chunk], dict | None]]:
    """Trích xuất từng đơn vị (dùng cache nếu có). Lỗi gọi LLM → None (không cache, lần sau chạy lại);
    output không phải JSON → cache {"error": "invalid_json"} để không tốn quota gọi lại."""
    iterator = units
    if progress:
        from tqdm import tqdm

        iterator = tqdm(units, desc="Trích xuất thực thể")
    results = []
    for unit in iterator:
        unit_id = unit_id_for(unit, model)
        result = cache.get(unit_id)
        if result is None:
            try:
                content = call_llm(llm, build_extract_prompt("\n\n".join(c.text for c in unit)), throttle=True)
            except Exception as exc:
                print(f"Lỗi gọi LLM ở đơn vị {unit_id}: {exc}", file=sys.stderr)
                results.append((unit, None))
                continue
            result = parse_json(content) or {"error": "invalid_json"}
            cache.put(unit_id, [c.id for c in unit], result)
        results.append((unit, result))
    return results


# ===== Gộp thành đồ thị =====
def _mentioning(unit: list[Chunk], lowered_texts: list[str], *names: str) -> list[str]:
    return [c.id for c, text in zip(unit, lowered_texts) if all(n.lower() in text for n in names)]


def aggregate(unit_results: list[tuple[list[Chunk], dict | None]]) -> dict:
    """Gộp kết quả mọi đơn vị: gộp thực thể trùng key, cộng trọng số quan hệ, gắn chunk nguồn cho thực thể và cạnh.

    Trả {"chunks", "entities", "relations", "stats"} sẵn sàng ghi vào store.
    """
    chunks: dict[str, Chunk] = {}
    entity_chunks, name_votes, type_votes = defaultdict(set), defaultdict(Counter), defaultdict(Counter)
    relations: dict[tuple, dict] = {}
    stats = Counter(units=len(unit_results))

    for unit, raw in unit_results:
        for chunk in unit:
            chunks[chunk.id] = chunk
        if raw is None or raw.get("error"):
            stats["failed_units"] += 1
            continue
        data = clean_extraction(raw)
        stats["raw_relations"] += data["raw_relations"]
        stats["dropped_relations"] += data["dropped_relations"]
        lowered = [c.text.lower() for c in unit]
        all_ids = [c.id for c in unit]

        for ent in data["entities"]:
            key = entity_key(ent["name"])
            name_votes[key][ent["name"]] += 1
            if not ent["inferred"]:
                type_votes[key][ent["type"]] += 1
            entity_chunks[key].update(_mentioning(unit, lowered, ent["name"]) or all_ids)

        for rel in data["relations"]:
            triple = (entity_key(rel["source"]), rel["relation"], entity_key(rel["target"]))
            record = relations.setdefault(triple, {"weight": 0, "chunk_ids": set()})
            record["weight"] += 1
            record["chunk_ids"].update(
                _mentioning(unit, lowered, rel["source"], rel["target"])
                or _mentioning(unit, lowered, rel["source"]) + _mentioning(unit, lowered, rel["target"])
                or all_ids
            )

    entities = [{
        "key": key,
        "name": votes.most_common(1)[0][0],
        "type": type_votes[key].most_common(1)[0][0] if type_votes[key] else "CONCEPT",
        "aliases": sorted(votes),
        "mentions": sum(votes.values()),
        "chunk_ids": sorted(entity_chunks[key]),
    } for key, votes in name_votes.items()]
    relation_rows = [{"source": s, "type": t, "target": d, "weight": r["weight"], "chunk_ids": sorted(r["chunk_ids"])}
                     for (s, t, d), r in relations.items()]
    chunk_rows = [{"id": c.id, "text": c.text, "source": c.source, "page": c.page} for c in chunks.values()]

    stats.update(entities=len(entities), relations=len(relation_rows), chunks=len(chunk_rows))
    stats["drop_rate"] = round(stats["dropped_relations"] / stats["raw_relations"], 3) if stats["raw_relations"] else 0.0
    return {"chunks": chunk_rows, "entities": entities, "relations": relation_rows, "stats": dict(stats)}


def write_graph(store, graph: dict, reset: bool = True):
    """reset=True xoá đồ thị cũ trước khi ghi — an toàn vì kết quả trích xuất đã nằm trong cache."""
    if reset:
        store.clear()
    store.write_graph(graph["chunks"], graph["entities"], graph["relations"])


def build_knowledge_graph(chunks: list, store, llm, cache_path=None, limit_units: int | None = None,
                          reset: bool = True, progress: bool = True) -> dict:
    """Trích xuất toàn bộ chunks (qua cache) rồi ghi vào store. Trả thống kê."""
    units = group_chunks([to_chunk(c) for c in chunks])
    if limit_units:
        units = units[:limit_units]
    unit_results = extract_units(units, llm, ExtractionCache(cache_path), model_name(llm), progress=progress)
    graph = aggregate(unit_results)
    write_graph(store, graph, reset)
    return graph["stats"]
