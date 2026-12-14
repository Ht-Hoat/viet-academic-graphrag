"""Đánh giá đồ thị tri thức bằng nhãn NGƯỜI gán — không dùng LLM chấm điểm.

Quy trình (hướng dẫn gán nhãn: docs/HUONG_DAN_GAN_NHAN.md):
  1. kg-sample: chọn ngẫu nhiên N đoạn (chunk) trải đều các tài liệu → data/eval/kg_gold/doan_van.csv (+ .md để đọc)
     và file trống cho từng người gán: nguoi_1/, nguoi_2/ (thuc_the.csv, quan_he.csv) và chung/ (bản thống nhất).
  2. Hai người gán ĐỘC LẬP, không xem output của hệ thống nào; sau đó họp thống nhất và điền chung/.
  3. kg-eval: so từng đồ thị (LLM, luật) với bản chuẩn → precision / recall / F1 cho thực thể và quan hệ;
     độ đồng thuận giữa hai người gán; số liệu cấu trúc của từng đồ thị (không cần nhãn).

So khớp tên bằng entity_key() — đúng hàm dùng khi dựng đồ thị (NFC, bỏ "mô hình"/"phương pháp" đứng trước tên riêng,
không phân biệt hoa thường), nên "mô hình PhoBERT" của người gán khớp "PhoBERT" của hệ thống.
"""
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from src import config
from src.data.chunker import to_chunk
from src.graph.extract import entity_key, normalize_relation, normalize_type
from src.text import nfc

PASSAGES_FILE = "doan_van.csv"
ENTITY_FILE = "thuc_the.csv"
RELATION_FILE = "quan_he.csv"
ENTITY_COLUMNS = ["doan_id", "ten", "loai"]
RELATION_COLUMNS = ["doan_id", "nguon", "quan_he", "dich"]
ANNOTATORS = ("nguoi_1", "nguoi_2")
CONSENSUS = "chung"
GENERIC_RELATION = "liên_quan_đến"


# ===== 1. Chọn đoạn và tạo file gán nhãn =====
def _is_prose(text: str, min_chars: int) -> bool:
    """Đoạn văn xuôi đủ dài: bỏ bảng số, danh mục tài liệu tham khảo, đoạn quá ngắn."""
    compact = re.sub(r"\s", "", text)
    if len(text) < min_chars or not compact:
        return False
    letters = sum(c.isalpha() for c in compact) / len(compact)
    digits = sum(c.isdigit() for c in compact) / len(compact)
    years = len(re.findall(r"\b(?:19|20)\d\d\b", text))
    return letters >= 0.75 and digits <= 0.08 and years < 4


def sample_passages(chunks: list, n: int = 30, seed: int = 42, min_chars: int = 350) -> list[dict]:
    """Lấy lần lượt mỗi tài liệu một đoạn (thứ tự tài liệu ngẫu nhiên theo seed) cho tới đủ n đoạn."""
    rng = random.Random(seed)
    by_source = defaultdict(list)
    for chunk in map(to_chunk, chunks):
        if _is_prose(chunk.text, min_chars):
            by_source[chunk.source].append(chunk)
    sources = sorted(by_source)
    rng.shuffle(sources)
    for source in sources:
        rng.shuffle(by_source[source])
    picked = []
    while len(picked) < n and any(by_source[s] for s in sources):
        for source in sources:
            if by_source[source] and len(picked) < n:
                picked.append(by_source[source].pop())
    return [{"doan_id": f"d{i:02d}", "chunk_id": c.id, "nguon": c.source, "trang": c.page or "", "van_ban": c.text}
            for i, c in enumerate(picked, 1)]


def _write_csv(path: Path, columns: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # có BOM để Excel mở đúng tiếng Việt
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        # Excel cài đặt vùng Việt Nam lưu CSV bằng dấu chấm phẩy
        delimiter = ";" if header.count(";") > header.count(",") else ","
        rows = []
        for row in csv.DictReader(f, delimiter=delimiter):
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            if any(row.values()):
                rows.append(row)
        return rows


def has_annotations(folder: Path) -> bool:
    return bool(_read_csv(folder / ENTITY_FILE) or _read_csv(folder / RELATION_FILE))


def write_annotation_files(passages: list[dict], gold_dir=None, force: bool = False) -> Path:
    """Ghi doan_van.csv / doan_van.md và file gán nhãn trống. Không ghi đè nhãn người đã gán, trừ khi force=True."""
    gold_dir = Path(gold_dir or config.KG_GOLD_DIR)
    filled = [name for name in (*ANNOTATORS, CONSENSUS) if has_annotations(gold_dir / name)]
    if filled and not force:
        raise FileExistsError(f"Đã có nhãn trong {', '.join(filled)} ({gold_dir}) — không ghi đè. "
                              "Thêm --force nếu thật sự muốn chọn lại đoạn và xoá nhãn cũ.")
    _write_csv(gold_dir / PASSAGES_FILE, ["doan_id", "chunk_id", "nguon", "trang", "van_ban"], passages)
    lines = ["# Đoạn văn cần gán nhãn", "",
             "Gán nhãn theo docs/HUONG_DAN_GAN_NHAN.md. Mỗi người điền vào thư mục của mình, KHÔNG xem nhãn của "
             "người kia và output của hệ thống.", ""]
    for p in passages:
        lines += [f"## {p['doan_id']} — {p['nguon']}, trang {p['trang']}", "", p["van_ban"], ""]
    (gold_dir / "doan_van.md").write_text("\n".join(lines), encoding="utf-8")
    for name in (*ANNOTATORS, CONSENSUS):
        _write_csv(gold_dir / name / ENTITY_FILE, ENTITY_COLUMNS, [])
        _write_csv(gold_dir / name / RELATION_FILE, RELATION_COLUMNS, [])
    return gold_dir


TEXTS_DIR = "van_ban_sach"
MANUAL_PASSAGES_FILE = "doan_van_tu_chon.md"


def _vn_number(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def export_clean_texts(pages: list[dict], gold_dir=None, sources_csv=None, extra_for_longest: int = 2,
                       force: bool = False) -> list[dict]:
    """Xuất văn bản ĐÃ LÀM SẠCH (đúng thứ hai đồ thị đã đọc) thành mỗi tài liệu một file, để nhóm tự chọn đoạn.

    - van_ban_sach/<tài liệu>.md: từng trang (số trang trong trình đọc PDF), mỗi dòng văn bản sạch một đoạn
    - van_ban_sach/README.md: danh sách tài liệu, số trang, số ký tự, trang giữa (bắt đầu tìm đoạn từ đó)
    - doan_van_tu_chon.md: khung để dán đoạn đã chọn — mỗi tài liệu một mục, thêm mục cho các tài liệu dài nhất.
      Không ghi đè khung đã có đoạn dán vào, trừ khi force=True.
    """
    gold_dir = Path(gold_dir or config.KG_GOLD_DIR)
    sources_csv = Path(sources_csv or config.DATA_DIR / "sources.csv")
    titles = {r.get("file"): r for r in _read_csv(sources_csv)} if sources_csv.exists() else {}
    by_source = defaultdict(list)
    for page in pages:
        by_source[page["source"]].append(page)

    texts_dir = gold_dir / TEXTS_DIR
    texts_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for source in sorted(by_source):
        doc_pages = sorted(by_source[source], key=lambda p: p["page"])
        meta = titles.get(source, {})
        row = {"nguon": source, "ten": meta.get("ten_tai_lieu") or source, "loai": meta.get("loai", ""),
               "so_trang": len(doc_pages), "ky_tu": sum(len(p["text"]) for p in doc_pages),
               "trang_giua": doc_pages[len(doc_pages) // 2]["page"], "file": f"{Path(source).stem}.md"}
        lines = [f"# {row['ten']}", "",
                 f"`{source}` · {row['loai'] or 'tài liệu'} · {row['so_trang']} trang · {_vn_number(row['ky_tu'])} ký tự",
                 "", f"**Bắt đầu tìm đoạn từ trang {row['trang_giua']}** (trang giữa tài liệu). Số trang là thứ tự trang "
                 "trong trình đọc PDF. Đây là văn bản đã làm sạch — chép đoạn từ file này, không chép từ PDF. "
                 "Phần tài liệu tham khảo đã bị cắt.", ""]
        for page in doc_pages:
            lines += [f"## Trang {page['page']} · {_vn_number(len(page['text']))} ký tự", ""]
            lines += [f"{line}\n" for line in page["text"].split("\n") if line.strip()]
        (texts_dir / row["file"]).write_text("\n".join(lines), encoding="utf-8")
        index.append(row)

    table = ["# Văn bản đã làm sạch của từng tài liệu", "",
             "Dùng để nhóm tự chọn đoạn gán nhãn — quy tắc ở docs/HUONG_DAN_GAN_NHAN.md, mục 1. "
             "Không commit thư mục này (toàn văn tài liệu có bản quyền).", "",
             "| STT | Tài liệu | Loại | Số trang | Ký tự | Bắt đầu tìm từ trang |", "|---|---|---|---|---|---|"]
    for i, row in enumerate(index, 1):
        table.append(f"| {i} | [{row['ten']}]({row['file']}) | {row['loai']} | {row['so_trang']} "
                     f"| {_vn_number(row['ky_tu'])} | {row['trang_giua']} |")
    (texts_dir / "README.md").write_text("\n".join(table) + "\n", encoding="utf-8")

    template = gold_dir / MANUAL_PASSAGES_FILE
    if template.exists() and not force and _has_pasted_text(template):
        raise FileExistsError(f"{template} đã có đoạn văn được dán — không ghi đè. Thêm --force nếu thật sự muốn tạo lại.")
    slots = index + sorted(index, key=lambda r: -r["ky_tu"])[:extra_for_longest]
    blocks = ["# Đoạn văn nhóm tự chọn để gán nhãn", "",
              "Mỗi mục `## dNN` là một đoạn. Điền `trang:` rồi dán đoạn văn chép từ thư mục van_ban_sach/ vào giữa hai "
              "dòng `---`. Chọn theo quy tắc ở docs/HUONG_DAN_GAN_NHAN.md, mục 1: một đoạn văn trọn vẹn, 600–1.200 ký "
              "tự, bắt đầu tìm từ trang ghi ở dòng chú thích của mục. Không sửa dòng `## dNN` và `nguon:`.", ""]
    for i, row in enumerate(slots, 1):
        blocks += [f"## d{i:02d}", f"nguon: {row['nguon']}", "trang: ", f"<!-- {row['ten']} — bắt đầu tìm từ trang "
                   f"{row['trang_giua']} -->", "---", "", "---", ""]
    template.write_text("\n".join(blocks), encoding="utf-8")
    return index


MIN_PASSAGE_CHARS, MAX_PASSAGE_CHARS = 600, 1200


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_manual_passages(path) -> list[dict]:
    """Đọc doan_van_tu_chon.md → [{doan_id, nguon, trang, van_ban}] (bỏ mục chưa dán đoạn, bỏ dòng chú thích)."""
    passages, current, inside, text = [], None, False, []
    for line in Path(path).read_text(encoding="utf-8").splitlines() + ["## end"]:
        stripped = line.strip()
        if stripped.startswith("## "):
            if current and _squash(" ".join(text)):
                passages.append(dict(current, van_ban=_squash(" ".join(text))))
            current, inside, text = {"doan_id": stripped[3:].strip(), "nguon": "", "trang": ""}, False, []
        elif current is None or stripped.startswith("<!--"):
            continue
        elif stripped == "---":
            inside = not inside
        elif inside:
            text.append(stripped)
        elif stripped.startswith("nguon:"):
            current["nguon"] = stripped[len("nguon:"):].strip()
        elif stripped.startswith("trang:"):
            current["trang"] = stripped[len("trang:"):].strip()
    return passages


def check_manual_passages(passages: list[dict], pages: list[dict]) -> list[str]:
    """Kiểm tra từng đoạn: có nằm NGUYÊN VĂN trong văn bản sạch của tài liệu không (bỏ qua mọi khoảng trắng, nên đoạn
    đã tách chữ dính cho dễ đọc vẫn khớp), số trang có khớp nơi đoạn bắt đầu không, độ dài trong khoảng cho phép,
    có trùng đoạn khác không."""
    docs = defaultdict(list)
    for page in sorted(pages, key=lambda p: (p["source"], p["page"])):
        docs[page["source"]].append(page)
    problems, seen = [], {}
    for p in passages:
        doan, text = p["doan_id"], p["van_ban"]
        if p["nguon"] not in docs:
            problems.append(f"{doan}: không có tài liệu '{p['nguon']}'")
            continue
        offsets, full = [], ""
        for page in docs[p["nguon"]]:
            offsets.append((len(full), page["page"]))
            full += re.sub(r"\s+", "", page["text"])
        start = full.find(re.sub(r"\s+", "", text))
        if start < 0:
            problems.append(f"{doan}: không tìm thấy nguyên văn trong văn bản sạch của {p['nguon']} — chép lại từ van_ban_sach/")
        else:
            page_at_start = max(pg for off, pg in offsets if off <= start)
            if str(page_at_start) != str(p["trang"]).strip():
                problems.append(f"{doan}: đoạn bắt đầu ở trang {page_at_start}, nhưng ghi trang '{p['trang']}'")
        if not MIN_PASSAGE_CHARS <= len(text) <= MAX_PASSAGE_CHARS:
            problems.append(f"{doan}: dài {len(text)} ký tự, ngoài khoảng {MIN_PASSAGE_CHARS}–{MAX_PASSAGE_CHARS}")
        if text[:1].islower():
            problems.append(f"{doan}: bắt đầu bằng chữ thường — có thể đang bắt đầu giữa câu")
        if text[-1:] not in ".!?…\"”)":
            problems.append(f"{doan}: không kết thúc bằng dấu câu — có thể đang kết thúc giữa câu")
        if text in seen:
            problems.append(f"{doan}: trùng với {seen[text]}")
        seen[text] = doan
    return problems


def _has_pasted_text(template: Path) -> bool:
    """Khung đã có nội dung giữa hai dòng `---` của ít nhất một mục chưa."""
    inside = False
    for line in template.read_text(encoding="utf-8").splitlines():
        if line.strip() == "---":
            inside = not inside
        elif inside and line.strip():
            return True
    return False


def load_passages(gold_dir=None) -> list[dict]:
    rows = _read_csv(Path(gold_dir or config.KG_GOLD_DIR) / PASSAGES_FILE)
    if not rows:
        raise SystemExit(f"Chưa có {PASSAGES_FILE} trong {gold_dir or config.KG_GOLD_DIR} — chạy `kg-sample` trước.")
    return rows


# ===== 2. Đọc nhãn người gán / output đồ thị về cùng một dạng =====
def empty_labels() -> dict:
    return {"entities": set(), "relations": set(), "issues": [], "display": {}}


def match_key(name: str) -> str:
    """Khoá so khớp tên: entity_key() rồi bỏ hết dấu cách. Vài PDF mất dấu cách giữa các từ ("kho ngữliệu",
    "sửdụng") nên đồ thị lưu tên bị dính; người gán ghi đúng chính tả ("kho ngữ liệu") vẫn khớp."""
    return entity_key(name).replace(" ", "")


def _key(labels: dict, name: str) -> str:
    key = match_key(name)
    labels["display"].setdefault(key, entity_key(name))  # giữ dạng có dấu cách để in ra cho dễ đọc
    return key


def load_annotations(folder, valid_ids: set[str]) -> dict:
    """Nhãn của một người → {"entities": {(doan, key, loại)}, "relations": {(doan, nguồn, quan_hệ, đích)}, "issues"}.
    Loại / quan hệ chuẩn hoá giống lúc dựng đồ thị; nhãn bị động ("được đề xuất bởi") được đảo chiều."""
    folder = Path(folder)
    labels = empty_labels()
    for i, row in enumerate(_read_csv(folder / ENTITY_FILE), 2):
        doan, name, etype = row.get("doan_id", ""), row.get("ten", ""), row.get("loai", "")
        if doan not in valid_ids or not entity_key(name):
            labels["issues"].append(f"{folder.name}/{ENTITY_FILE} dòng {i}: thiếu tên hoặc doan_id lạ ({doan!r})")
            continue
        normalized = normalize_type(etype)
        if normalized != etype.strip().upper():
            labels["issues"].append(f"{folder.name}/{ENTITY_FILE} dòng {i}: loại {etype!r} → {normalized}")
        labels["entities"].add((doan, _key(labels, name), normalized))
    for i, row in enumerate(_read_csv(folder / RELATION_FILE), 2):
        doan, source, target = row.get("doan_id", ""), row.get("nguon", ""), row.get("dich", "")
        if doan not in valid_ids or not entity_key(source) or not entity_key(target):
            labels["issues"].append(f"{folder.name}/{RELATION_FILE} dòng {i}: thiếu nguồn/đích hoặc doan_id lạ ({doan!r})")
            continue
        relation, reverse = normalize_relation(row.get("quan_he", ""))
        if reverse:
            source, target = target, source
        labels["relations"].add((doan, _key(labels, source), relation, _key(labels, target)))
    named = {(d, k) for d, k, _ in labels["entities"]}
    for doan, source, _, target in labels["relations"]:
        for key in (source, target):
            if (doan, key) not in named:
                labels["issues"].append(f"{folder.name}: '{labels['display'][key]}' ở quan hệ đoạn {doan} chưa có "
                                        f"trong {ENTITY_FILE}")
    return labels


def _compact(text: str) -> str:
    """Viết thường, NFC, bỏ mọi khoảng trắng — để dò tên trong đoạn bất kể chữ dính hay xuống dòng."""
    return re.sub(r"\s+", "", nfc(text).lower())


def locate_passages(passages: list[dict], pages: list[dict], chunks: list) -> tuple[list[dict], list[str]]:
    """Gắn cho mỗi đoạn tự chọn danh sách chunk_ids chồng lên vị trí của nó trong văn bản sạch (so khớp bỏ khoảng
    trắng). Đồ thị ghi nguồn theo chunk, nên đây là cầu nối giữa đoạn chấm và output của đồ thị."""
    full, offsets = {}, defaultdict(dict)
    for page in sorted(pages, key=lambda p: (p["source"], p["page"])):
        offsets[page["source"]][page["page"]] = len(full.get(page["source"], ""))
        full[page["source"]] = full.get(page["source"], "") + re.sub(r"\s+", "", page["text"])
    spans = defaultdict(list)  # tài liệu → [(đầu, cuối, chunk_id)]
    for chunk in map(to_chunk, chunks):
        text, packed = full.get(chunk.source), re.sub(r"\s+", "", chunk.text)
        start = text.find(packed, offsets[chunk.source].get(chunk.page, 0)) if text is not None and packed else -1
        if start >= 0:
            spans[chunk.source].append((start, start + len(packed), chunk.id))
    located, problems = [], []
    for p in passages:
        packed = re.sub(r"\s+", "", p["van_ban"])
        start = full.get(p["nguon"], "").find(packed) if packed else -1
        if start < 0:
            problems.append(f"{p['doan_id']}: không tìm thấy đoạn trong văn bản sạch — chạy kg-check")
            continue
        end = start + len(packed)
        ids = [cid for a, b, cid in spans[p["nguon"]] if a < end and b > start]
        located.append(dict(p, chunk_ids=ids))
    return located, problems


def graph_labels(graph_path, passages: list[dict]) -> dict:
    """Thực thể / quan hệ của một đồ thị gắn với các đoạn được chọn: lấy những gì đồ thị ghi nguồn là các chunk của
    đoạn, rồi chỉ giữ thực thể có tên (hoặc tên gọi khác) xuất hiện trong chính đoạn, và quan hệ có cả hai đầu xuất
    hiện trong đoạn — vì chunk thường dài hơn hoặc lệch so với đoạn, phần nằm ngoài đoạn không được tính."""
    data = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    entities = data.get("entities", {})
    doans_of, texts = defaultdict(set), {}
    for p in passages:
        for cid in p.get("chunk_ids") or [p["chunk_id"]]:
            doans_of[cid].add(p["doan_id"])
        texts[p["doan_id"]] = _compact(p.get("van_ban", ""))

    def in_passage(doan: str, key: str) -> bool:
        text = texts.get(doan)
        if not text:  # đoạn = đúng một chunk (kg-sample): không cần lọc
            return True
        entity = entities.get(key, {})
        names = [key, entity.get("name", ""), *entity.get("aliases", [])]
        return any(_compact(n) and _compact(n) in text for n in names)

    labels = empty_labels()
    for key, entity in entities.items():
        for cid in entity.get("chunk_ids", []):
            for doan in doans_of.get(cid, ()):
                if in_passage(doan, key):
                    labels["entities"].add((doan, _key(labels, key), entity.get("type", "CONCEPT")))
    for rel in data.get("relations", []):
        for cid in rel.get("chunk_ids", []):
            for doan in doans_of.get(cid, ()):
                if in_passage(doan, rel["source"]) and in_passage(doan, rel["target"]):
                    labels["relations"].add((doan, _key(labels, rel["source"]), rel["type"],
                                             _key(labels, rel["target"])))
    return labels


def evaluation_passages(gold_dir: Path) -> tuple[list[dict], list[str]]:
    """Đoạn dùng để chấm: các đoạn tự chọn trong doan_van_tu_chon.md nếu có, nếu không thì doan_van.csv (kg-sample)."""
    manual = gold_dir / MANUAL_PASSAGES_FILE
    if manual.exists() and parse_manual_passages(manual):
        from src.data.chunker import load_chunks

        pages = [json.loads(l) for l in config.PAGES_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
        return locate_passages(parse_manual_passages(manual), pages, load_chunks())
    return load_passages(gold_dir), []


# ===== 3. Chấm điểm =====
def prf(pred: set, gold: set) -> dict:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "tp": tp,
            "pred": len(pred), "gold": len(gold)}


def _views(labels: dict) -> dict:
    """Các cách nhìn để so khớp, từ chặt tới lỏng."""
    ents, rels = labels["entities"], labels["relations"]
    explicit = {r for r in rels if r[2] != GENERIC_RELATION}
    return {
        "entity_strict": ents,                                            # đúng tên + đúng loại
        "entity_name": {(d, k) for d, k, _ in ents},                      # đúng tên, bỏ qua loại
        "relation_strict": rels,                                          # đúng nguồn, quan hệ, đích
        "relation_explicit": explicit,                                    # như trên, bỏ cạnh "liên_quan_đến"
        "relation_pair": {(d, frozenset((s, t))) for d, s, _, t in rels},  # đúng cặp thực thể, bỏ nhãn và chiều
    }


def score(pred: dict, gold: dict) -> dict:
    pv, gv = _views(pred), _views(gold)
    result = {name: prf(pv[name], gv[name]) for name in gv}
    types = sorted({t for *_, t in gold["entities"] | pred["entities"]})
    result["by_entity_type"] = {t: prf({e for e in pred["entities"] if e[2] == t},
                                       {e for e in gold["entities"] if e[2] == t}) for t in types}
    relations = sorted({r[2] for r in gold["relations"] | pred["relations"]})
    result["by_relation"] = {r: prf({x for x in pred["relations"] if x[2] == r},
                                    {x for x in gold["relations"] if x[2] == r}) for r in relations}
    return result


def error_rows(system: str, pred: dict, gold: dict) -> list[dict]:
    """Từng thực thể / quan hệ bị thừa (hệ thống có, nhãn chuẩn không có) hoặc thiếu — để phân tích lỗi."""
    rows = []
    for kind, field in (("thực thể", "entities"), ("quan hệ", "relations")):
        for label, items, source in (("thừa", pred[field] - gold[field], pred), ("thiếu", gold[field] - pred[field], gold)):
            display = source.get("display", {})
            for item in sorted(items):
                rows.append({"he_thong": system, "doan_id": item[0], "loai": kind, "kieu": label,
                             "noi_dung": " | ".join(display.get(part, part) for part in item[1:])})
    return rows


def graph_structure(graph_path, communities_path=None) -> dict:
    """Số liệu cấu trúc, không cần nhãn: kích thước, độ thưa, tỉ lệ cạnh chung chung, độ liên thông, số cụm."""
    import networkx as nx

    data = json.loads(Path(graph_path).read_text(encoding="utf-8"))
    entities, relations = data.get("entities", {}), data.get("relations", [])
    graph = nx.Graph()
    graph.add_nodes_from(entities)
    graph.add_edges_from((r["source"], r["target"]) for r in relations if r["source"] != r["target"])
    degrees = [d for _, d in graph.degree()]
    components = sorted((len(c) for c in nx.connected_components(graph)), reverse=True) if len(graph) else [0]
    types = Counter(e.get("type", "CONCEPT") for e in entities.values())
    communities = None
    if communities_path and Path(communities_path).exists():
        communities = len(json.loads(Path(communities_path).read_text(encoding="utf-8")))
    n = max(len(entities), 1)
    return {
        "entities": len(entities), "relations": len(relations),
        "avg_degree": round(sum(degrees) / n, 2),
        "share_degree_le_1": round(sum(d <= 1 for d in degrees) / n, 3),
        "share_generic_relations": round(sum(r["type"] == GENERIC_RELATION for r in relations) / max(len(relations), 1), 3),
        "components": len(components), "largest_component_share": round(components[0] / n, 3),
        "communities": communities,
        "entity_types": {t: round(c / n, 3) for t, c in types.most_common()},
    }


def choose_gold(gold_dir: Path, valid_ids: set[str]) -> tuple[str, dict]:
    for name in (CONSENSUS, ANNOTATORS[0]):
        if has_annotations(gold_dir / name):
            return name, load_annotations(gold_dir / name, valid_ids)
    raise SystemExit(f"Chưa có nhãn nào trong {gold_dir}/{CONSENSUS} hoặc {ANNOTATORS[0]} — gán nhãn trước khi chấm.")


def evaluate_graphs(systems: dict, gold_dir=None) -> dict:
    """systems: tên → (đường dẫn graph.json, đường dẫn communities.json hoặc None)."""
    gold_dir = Path(gold_dir or config.KG_GOLD_DIR)
    passages, passage_issues = evaluation_passages(gold_dir)
    valid_ids = {p["doan_id"] for p in passages}
    gold_name, gold = choose_gold(gold_dir, valid_ids)
    report = {"gold": gold_name, "passages": len(passages), "gold_entities": len(gold["entities"]),
              "gold_relations": len(gold["relations"]), "issues": passage_issues + list(gold["issues"]),
              "systems": {}, "structure": {}, "errors": []}
    if all(has_annotations(gold_dir / a) for a in ANNOTATORS):
        first, second = (load_annotations(gold_dir / a, valid_ids) for a in ANNOTATORS)
        report["agreement"] = score(second, first)
        report["issues"] += [i for i in first["issues"] + second["issues"] if i not in report["issues"]]
    for name, (graph_path, communities_path) in systems.items():
        if not Path(graph_path).exists():
            report["issues"].append(f"Bỏ qua {name}: chưa có {graph_path}")
            continue
        pred = graph_labels(graph_path, passages)
        report["systems"][name] = score(pred, gold)
        report["structure"][name] = graph_structure(graph_path, communities_path)
        report["errors"] += error_rows(name, pred, gold)
    return report


# ===== 4. Xuất báo cáo =====
def _cell(m: dict) -> str:
    return f"{m['precision']:.3f} / {m['recall']:.3f} / **{m['f1']:.3f}**"


def to_markdown(report: dict) -> str:
    lines = ["# Đánh giá đồ thị tri thức bằng nhãn người gán", "",
             f"Bản chuẩn: `{report['gold']}` — {report['passages']} đoạn, {report['gold_entities']} thực thể, "
             f"{report['gold_relations']} quan hệ. Ô ghi precision / recall / **F1**.", ""]
    if "agreement" in report:
        a = report["agreement"]
        lines += ["## Độ đồng thuận giữa hai người gán (F1 của nguoi_2 so với nguoi_1)", "",
                  "| Thực thể (tên + loại) | Thực thể (chỉ tên) | Quan hệ (đủ nhãn) | Cặp thực thể |", "|---|---|---|---|",
                  f"| {a['entity_strict']['f1']:.3f} | {a['entity_name']['f1']:.3f} | {a['relation_strict']['f1']:.3f} "
                  f"| {a['relation_pair']['f1']:.3f} |", ""]
    systems = report["systems"]
    lines += ["## Kết quả chính", "",
              "| Đồ thị | Thực thể (tên + loại) | Thực thể (chỉ tên) | Quan hệ (đủ nhãn) | Quan hệ có nhãn rõ "
              "(bỏ liên_quan_đến) | Cặp thực thể (bỏ nhãn, chiều) |", "|---|---|---|---|---|---|"]
    for name, s in systems.items():
        lines.append(f"| {name} | {_cell(s['entity_strict'])} | {_cell(s['entity_name'])} | {_cell(s['relation_strict'])} "
                     f"| {_cell(s['relation_explicit'])} | {_cell(s['relation_pair'])} |")
    for title, field in (("Theo loại thực thể (tên + loại)", "by_entity_type"), ("Theo loại quan hệ", "by_relation")):
        keys = sorted({k for s in systems.values() for k in s[field]})
        lines += ["", f"## {title}", "", "| Loại | Số nhãn chuẩn | " + " | ".join(f"{n} (P / R / F1)" for n in systems) + " |",
                  "|---|---|" + "---|" * len(systems)]
        for key in keys:
            support = next((s[field][key]["gold"] for s in systems.values() if key in s[field]), 0)
            cells = [_cell(s[field][key]) if key in s[field] else "–" for s in systems.values()]
            lines.append(f"| {key} | {support} | " + " | ".join(cells) + " |")
    structure = report["structure"]
    if structure:
        rows = [("Thực thể", "entities"), ("Quan hệ", "relations"), ("Bậc trung bình", "avg_degree"),
                ("Tỉ lệ thực thể có ≤ 1 cạnh", "share_degree_le_1"),
                ("Tỉ lệ cạnh liên_quan_đến", "share_generic_relations"), ("Số thành phần liên thông", "components"),
                ("Thành phần lớn nhất / tổng thực thể", "largest_component_share"), ("Số cụm (Leiden)", "communities")]
        lines += ["", "## Cấu trúc đồ thị (toàn bộ kho, không cần nhãn)", "",
                  "| Chỉ số | " + " | ".join(structure) + " |", "|---|" + "---|" * len(structure)]
        for label, key in rows:
            lines.append(f"| {label} | " + " | ".join(str(s[key]) for s in structure.values()) + " |")
        lines.append("| Loại thực thể (tỉ lệ) | " + " | ".join(
            ", ".join(f"{t} {v:.0%}" for t, v in list(s["entity_types"].items())[:5]) for s in structure.values()) + " |")
    if report["issues"]:
        lines += ["", "## Cần kiểm tra trong file nhãn", ""] + [f"- {i}" for i in report["issues"][:50]]
    return "\n".join(lines) + "\n"


def save_report(report: dict, out_dir) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = {k: v for k, v in report.items() if k != "errors"}
    (out_dir / "ket_qua.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "bao_cao.md").write_text(to_markdown(report), encoding="utf-8")
    _write_csv(out_dir / "loi_tung_doan.csv", ["he_thong", "doan_id", "loai", "kieu", "noi_dung"], report["errors"])
    return out_dir
