#!/usr/bin/env python3
"""Pre-render dependency graph SVGs and split statement modals out of dep_graph_document.html.

The blueprint dependency graph page embeds every theorem statement inline (several megabytes
of HTML) and lays out each graph in the browser with WebAssembly Graphviz (d3-graphviz), which
takes tens of seconds on large chapters and the full graph.

This script post-processes a built blueprint directory in place:
- moves each statement modal out of dep_graph_document.html into per-section JSON files under
  dep_graph_data/statements/, fetched on demand when a node is clicked;
- runs native Graphviz (dot -Tsvg) in parallel for the default views (chapter overview, full
  graph, each chapter's section map and full view, and each section) and stores them under
  dep_graph_data/svg/;
- injects a manifest into dep_graph_document.html so the page loads the pre-rendered SVGs and
  lazy statements automatically, falling back to d3-graphviz for dynamic views (focus views,
  filters, or toggled options).

Usage: python3 scripts/prerender_dep_graph.py [--require-dot] [--skip-svg] <blueprint-dir>
"""

import argparse
import concurrent.futures
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

CONFIG = {
    "labelWrapChars": 26,
    "labelMaxLines": 3,
    "fastLayoutThreshold": 300,
    "leafStaggerLevels": 3,
    "shapeMaxNodes": 600,
    "externalsPerRow": 8,
    "clusterStyle": {"color": "#b6d7c4", "fillcolor": "#f4faf6", "fontcolor": "#1f2328"},
    "externalStyle": {"color": "#8c959f", "fillcolor": "#f6f8fa", "fontcolor": "#57606a"},
    "overviewStyle": {"color": "#1a7f37", "fillcolor": "#eaf7ee"},
    "formalizedFills": {"#1cac78", "#9cec8b", "#b0eca3"},
}

TEX_MAP = {
    "infty": "\u221e", "omega": "\u03c9", "alpha": "\u03b1", "beta": "\u03b2", "gamma": "\u03b3",
    "delta": "\u03b4", "epsilon": "\u03b5", "varepsilon": "\u03b5", "phi": "\u03c6", "varphi": "\u03c6",
    "lambda": "\u03bb", "Lambda": "\u039b", "mu": "\u03bc", "ell": "\u2113", "circ": "\u2218",
    "le": "\u2264", "ge": "\u2265", "ne": "\u2260", "times": "\u00d7", "max": "max",
}
BB_MAP = {"R": "\u211d", "C": "\u2102", "N": "\u2115", "Z": "\u2124", "1": "1"}
SUB_MAP = {"1": "\u2081", "2": "\u2082", "p": "\u209a", "n": "\u2099", "\u221e": "\u221e"}

PRECOMPUTED_RE = re.compile(
    r"/\*\s*__DEP_PRECOMPUTED__\s*\*/.*?/\*\s*__END_DEP_PRECOMPUTED__\s*\*/",
    re.DOTALL,
)


# === 1. Parsing embedded data & modals from dep_graph_document.html ===

def js_literal_to_json(src: str) -> str:
    """Convert a JS object/array literal (bare keys, trailing commas) into strict JSON."""
    out: list[str] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch == '"':
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                elif src[j] == '"':
                    j += 1
                    break
                else:
                    j += 1
            out.append(src[i:j])
            i = j
        elif ch == ",":
            k = i + 1
            while k < n and src[k] in " \t\r\n":
                k += 1
            if k < n and src[k] in "]}":
                i += 1  # drop trailing comma
            else:
                out.append(ch)
                i += 1
        elif ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            k = j
            while k < n and src[k] in " \t\r\n":
                k += 1
            if k < n and src[k] == ":":
                out.append(f'"{word}"')
            else:
                out.append(word)
            i = j
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def extract_embedded_data(html: str) -> tuple[str, list[dict], dict[str, str]]:
    """Read RAW_DOT, CHAPTERS, and NODE_TITLES injected by plasTeX."""
    decoder = json.JSONDecoder()

    dot_marker = "const RAW_DOT = "
    dot_pos = html.index(dot_marker) + len(dot_marker)
    raw_dot, _ = decoder.raw_decode(html, dot_pos)

    ch_marker = "const CHAPTERS = "
    ch_start = html.index(ch_marker, dot_pos) + len(ch_marker)
    titles_marker = "const NODE_TITLES = "
    titles_decl = html.index(titles_marker, ch_start)
    ch_end = html.rindex(";", ch_start, titles_decl)
    chapters = json.loads(js_literal_to_json(html[ch_start:ch_end].strip()))

    titles_start = titles_decl + len(titles_marker)
    sec3_pos = html.index("// === 3.", titles_start)
    titles_end = html.rindex(";", titles_start, sec3_pos)
    node_titles = json.loads(js_literal_to_json(html[titles_start:titles_end].strip()))

    return raw_dot, chapters, node_titles


DIV_TAG_RE = re.compile(r"<div\b|</div>", re.IGNORECASE)
MODAL_OPEN_RE = re.compile(r'<div\s+class="dep-modal-container"\s+id="([^"]+)_modal">')


def find_matching_div_end(html: str, open_end: int) -> int:
    """Given the index right after a <div ...>, return the end index of its matching </div>."""
    depth = 1
    for m in DIV_TAG_RE.finditer(html, open_end):
        if m.group().lower() == "</div>":
            depth -= 1
            if depth == 0:
                return m.end()
        else:
            depth += 1
    raise ValueError("Unmatched <div> in dep_graph_document.html")


def extract_statements(html: str) -> tuple[str, dict[str, str]]:
    """Remove modals from <div id=\"statements\"> and return (stripped_html, {node_id: modal_html})."""
    marker = '<div id="statements">'
    start = html.index(marker)
    body_start = start + len(marker)
    end_with_close = find_matching_div_end(html, body_start)
    body_end = end_with_close - len("</div>")
    body = html[body_start:body_end]

    modals: dict[str, str] = {}
    pos = 0
    while True:
        m = MODAL_OPEN_RE.search(body, pos)
        if not m:
            break
        node_id = m.group(1)
        modal_end = find_matching_div_end(body, m.end())
        modals[node_id] = body[m.start():modal_end]
        pos = modal_end

    stripped = html[:body_start] + html[body_end:]
    return stripped, modals


# === 2. Text formatting, DOT parsing & view builders (mirrors blueprint/src/dep-graph.html) ===

def clean_tex(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw)
    s = s.replace("\\\\", "\\")
    s = re.sub(r"\\texorpdfstring\{([^}]*)\}\{[^}]*\}", r"\1", s)
    s = s.replace("--", "\u2013")
    s = re.sub(r"\\`\{?e\}?", "\u00e8", s)
    s = re.sub(r"\\'\{?e\}?", "\u00e9", s)
    s = re.sub(r"\\`\{?a\}?", "\u00e0", s)
    s = re.sub(r'\\"\{?o\}?', "\u00f6", s)
    s = re.sub(r'\\"\{?u\}?', "\u00fc", s)
    s = re.sub(
        r"\\mathbb(?:\s*\{([RCNZ1])\}|\s+([RCNZ1]))",
        lambda m: BB_MAP[m.group(1) or m.group(2)],
        s,
    )
    s = re.sub(r"\^\{?\\top\}?", "\u1d40", s)
    s = re.sub(
        r"\\dot(?:\s*\{([^}]*)\}|\s+([A-Za-z]))",
        lambda m: (m.group(1) or m.group(2)) + "\u0307",
        s,
    )
    s = re.sub(r"\\sqrt\{([^}]*)\}", "\u221a(\\1)", s)
    s = re.sub(
        r"\\(?:mathcal|mathsf|emph|texttt|text|mathrm)(?:\s*\{([^}]*)\}|\s+([A-Za-z]))",
        lambda m: m.group(1) or m.group(2),
        s,
    )
    s = re.sub(
        r"\\([A-Za-z]+)(?![A-Za-z])",
        lambda m: TEX_MAP.get(m.group(1), m.group(0)),
        s,
    )
    s = re.sub(r"\^n\b", "\u207f", s)
    s = re.sub(r"\^T\b", "\u1d40", s)
    s = re.sub(
        r"_\{?([12pn\u221e])\}?",
        lambda m: SUB_MAP.get(m.group(1), "_" + m.group(1)),
        s,
    )
    s = re.sub(r"[\${}]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def esc_dot(s: str) -> str:
    return str(s).replace("\\", "\\\\").replace('"', '\\"')


def unquote(s: str) -> str:
    t = s.strip()
    if len(t) >= 2 and t[0] == '"' and t[-1] == '"':
        return t[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return t


ATTR_RE = re.compile(r'([A-Za-z_]\w*)\s*=\s*("(?:\\.|[^"\\])*"|[^,\s\]\;]+)')
STMT_RE = re.compile(
    r'("(?:\\.|[^"\\])*"|[^\s\[;]+)\s*'
    r'(?:->\s*("(?:\\.|[^"\\])*"|[^\s\[;]+)\s*)?'
    r'(\[(?:[^\]"]|"(?:\\.|[^"\\])*")*\])?\s*;?'
)
RESERVED_DOT = {"graph", "node", "edge", "subgraph"}


def parse_dot(dot_text: str) -> tuple[dict[str, dict[str, str]], list[dict[str, str]]]:
    nodes: dict[str, dict[str, str]] = {}
    edges: list[dict[str, str]] = []
    a = dot_text.find("{")
    b = dot_text.rfind("}")
    if a < 0 or b <= a:
        return nodes, edges
    body = dot_text[a + 1:b]
    for m in STMT_RE.finditer(body):
        lhs = unquote(m.group(1))
        if not lhs or lhs.lower() in RESERVED_DOT:
            continue
        attrs: dict[str, str] = {}
        if m.group(3):
            for am in ATTR_RE.finditer(m.group(3)):
                attrs[am.group(1)] = unquote(am.group(2))
        if m.group(2):
            edges.append({"src": lhs, "dst": unquote(m.group(2)), "style": attrs.get("style", "")})
        else:
            existing = nodes.setdefault(lhs, {})
            existing.update(attrs)
            existing["id"] = lhs
    return nodes, edges


def wrap_label(text: str) -> str:
    words = text.split()
    lines: list[str] = []
    cur = ""
    max_chars = CONFIG["labelWrapChars"]
    max_lines = CONFIG["labelMaxLines"]
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_chars:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
            if len(lines) == max_lines - 1:
                break
    if cur:
        lines.append(cur)
    if len(" ".join(lines)) < len(" ".join(words)):
        lines[-1] = lines[-1][:max_chars - 1] + "\u2026"
    return "\n".join(lines)


def smart_id(node_id: str) -> str:
    parts = node_id.split(":")
    if len(parts) >= 3 and parts[0] == "ctds":
        return ":".join(parts[2:])
    return ":".join(parts[1:]) if len(parts) >= 2 else node_id


class GraphModel:
    def __init__(self, raw_dot: str, chapters: list[dict], node_titles: dict[str, str]) -> None:
        self.raw_dot = raw_dot
        self.dot_nodes, self.dot_edges = parse_dot(raw_dot)
        self.all_ids = list(self.dot_nodes.keys())
        self.node_titles = node_titles
        self.node_loc: dict[str, dict[str, str]] = {}
        self.clean_chapters: list[dict] = []

        for ch in chapters:
            title = clean_tex(ch.get("title")) or f"Chapter {ch['num']}"
            ch_obj = {
                "id": ch["id"],
                "num": ch["num"],
                "fullTitle": f"{ch['num']}. {title}",
                "sections": [],
                "nodeCount": 0,
                "unprovedCount": 0,
            }
            seen: set[str] = set()

            def register(nid: str, sec_obj: dict) -> None:
                if nid not in self.dot_nodes or nid in seen:
                    return
                seen.add(nid)
                self.node_loc[nid] = {
                    "chapterId": ch_obj["id"],
                    "chapterNum": ch_obj["num"],
                    "chapterTitle": ch_obj["fullTitle"],
                    "sectionId": sec_obj["id"],
                    "sectionTitle": sec_obj["fullTitle"],
                }
                sec_obj["nodeCount"] += 1
                ch_obj["nodeCount"] += 1

            for sec in ch.get("sections", []):
                sec_title = clean_tex(sec.get("title")) or f"Section {sec['num']}"
                sec_obj = {
                    "id": sec["id"],
                    "fullTitle": f"{sec['num']} {sec_title}",
                    "nodeCount": 0,
                    "unprovedCount": 0,
                }
                for nid in sec.get("nodes", []):
                    register(nid, sec_obj)
                if sec_obj["nodeCount"] > 0:
                    ch_obj["sections"].append(sec_obj)

            intro_sec = {
                "id": ch["id"] + "_s_0",
                "fullTitle": f"{ch_obj['num']} Chapter introduction",
                "nodeCount": 0,
                "unprovedCount": 0,
            }
            for nid in ch.get("directNodes", []):
                register(nid, intro_sec)
            if intro_sec["nodeCount"] > 0:
                ch_obj["sections"].insert(0, intro_sec)
            if ch_obj["nodeCount"] > 0:
                self.clean_chapters.append(ch_obj)

        self.group_order: dict[str, int] = {}
        for ch in self.clean_chapters:
            self.group_order[ch["id"]] = len(self.group_order)
            for s in ch["sections"]:
                self.group_order[s["id"]] = len(self.group_order)

        ch_by_id = {c["id"]: c for c in self.clean_chapters}
        sec_by_id = {s["id"]: s for c in self.clean_chapters for s in c["sections"]}
        for nid in self.all_ids:
            if self.node_status(nid) != "formalized":
                loc = self.node_loc.get(nid)
                if loc:
                    ch_by_id[loc["chapterId"]]["unprovedCount"] += 1
                    sec_by_id[loc["sectionId"]]["unprovedCount"] += 1

        self.has_chapters = len(self.clean_chapters) > 1 and len(self.all_ids) > 0

    def node_status(self, nid: str) -> str:
        d = self.dot_nodes.get(nid)
        if not d:
            return "formalized"
        fill = d.get("fillcolor", "").lower()
        border = d.get("color", "").lower()
        if fill in CONFIG["formalizedFills"]:
            return "formalized"
        return "ready" if (fill == "#a3d6ff" or border == "blue") else "unproved"

    def node_dot_line(self, nid: str, is_ext: bool) -> str:
        d = self.dot_nodes.get(nid, {})
        shape = d.get("shape", "ellipse")
        if self.node_titles.get(nid):
            lbl = wrap_label(clean_tex(self.node_titles[nid]))
        else:
            sid = smart_id(nid)
            lbl = sid[:32] + "\u2026" if len(sid) > 34 else sid
        dot_lbl = esc_dot(lbl).replace("\n", "\\n")
        if is_ext:
            ex = CONFIG["externalStyle"]
            loc = self.node_loc.get(nid)
            ch_num = f"\\n(Ch. {esc_dot(loc['chapterNum'])})" if loc else ""
            return (
                f'    "{esc_dot(nid)}" [label="{dot_lbl}{ch_num}", shape={shape}, '
                f'style="filled,dashed", color="{ex["color"]}", fillcolor="{ex["fillcolor"]}", '
                f'fontcolor="{ex["fontcolor"]}"];'
            )
        attrs = [f'label="{dot_lbl}"', f"shape={shape}"]
        for k in ("style", "color", "fillcolor"):
            if d.get(k):
                attrs.append(f'{k}="{esc_dot(d[k])}"')
        return f'    "{esc_dot(nid)}" [{", ".join(attrs)}];'

    def build_overview_dot(self, ch: dict | None) -> tuple[str, str]:
        units = ch["sections"] if ch else self.clean_chapters
        in_map = {u["id"] for u in units}
        links: dict[str, int] = {}
        ext_used: dict[str, set[str]] = {}

        for e in self.dot_edges:
            ls = self.node_loc.get(e["src"])
            lt = self.node_loc.get(e["dst"])
            if not ls or not lt:
                continue
            ut = lt["sectionId"] if ch else lt["chapterId"]
            if ut not in in_map:
                continue
            us = ls["sectionId"] if ch else ls["chapterId"]
            if us in in_map:
                if us != ut:
                    k = f"{us}->{ut}"
                    links[k] = links.get(k, 0) + 1
            elif ch:
                k = f"{ls['chapterId']}->{ut}"
                links[k] = links.get(k, 0) + 1
                ext_used.setdefault(ls["chapterId"], set()).add(e["src"])

        ov = CONFIG["overviewStyle"]
        ex = CONFIG["externalStyle"]
        lines = [
            'digraph "" { bgcolor="transparent"; rankdir=TB; ranksep=0.7; nodesep=0.5;',
            (
                '  node [shape=box, style="rounded,filled", penwidth=1.8, '
                f'fontname="Helvetica-Bold", fontsize=12, color="{ov["color"]}", '
                f'fillcolor="{ov["fillcolor"]}", margin="0.22,0.14"];'
            ),
            '  edge [arrowhead=vee, color="#57606a", fontname="Helvetica", fontsize=10, fontcolor="#57606a"];',
        ]
        for u in units:
            progress = (
                f" \u00b7 {u['nodeCount'] - u['unprovedCount']}/{u['nodeCount']} proved"
                if u["unprovedCount"] > 0
                else ""
            )
            lines.append(
                f'  "{esc_dot(u["id"])}" [label="{esc_dot(u["fullTitle"])}\\n'
                f'({u["nodeCount"]} nodes{progress} \u2014 click to open)"];'
            )

        if ext_used:
            ch_by_id = {c["id"]: c for c in self.clean_chapters}
            ids = sorted(ext_used.keys(), key=lambda x: self.group_order.get(x, 10**9))
            for cid in ids:
                c = ch_by_id.get(cid)
                n = len(ext_used[cid])
                plural = "s" if n > 1 else ""
                lines.append(
                    f'  "{esc_dot(cid)}" [label="From {esc_dot(c["fullTitle"] if c else cid)}\\n'
                    f'({n} result{plural} used)", style="rounded,filled,dashed", fontname="Helvetica", '
                    f'color="{ex["color"]}", fillcolor="{ex["fillcolor"]}", fontcolor="{ex["fontcolor"]}"];'
                )
            lines.append("  { rank=min; " + "; ".join(f'"{esc_dot(cid)}"' for cid in ids) + "; }")

        for k, w in links.items():
            src, dst = k.split("->")
            pw = min(4.5, 0.8 + math.log2(w + 1) * 0.55)
            extra_color = "" if src in in_map else ', color="#adb5bd"'
            lines.append(f'  "{esc_dot(src)}" -> "{esc_dot(dst)}" [label=" {w}", penwidth={pw:.2f}{extra_color}];')
        lines.append("}")

        inner = sum(1 for k in links if k.split("->")[0] in in_map)
        stats = (
            f"{len(ch['sections'])} sections \u00b7 {inner} links between sections (click a section to open)"
            if ch
            else f"{len(self.clean_chapters)} chapters \u00b7 {inner} inter-chapter links (click a chapter to open)"
        )
        return "\n".join(lines), stats

    def build_graph_dot(self, ch_id: str, sec_id: str) -> tuple[str, str]:
        is_full = not self.has_chapters or ch_id == "ALL"
        use_clusters = self.has_chapters
        include_ext = self.has_chapters and not is_full

        primary: list[str] = []
        primary_set: set[str] = set()
        for nid in self.all_ids:
            if is_full:
                primary.append(nid)
                primary_set.add(nid)
                continue
            loc = self.node_loc.get(nid)
            if loc and (loc["chapterId"] == ch_id if sec_id == "ALL" else loc["sectionId"] == sec_id):
                primary.append(nid)
                primary_set.add(nid)

        external: list[str] = []
        external_set: set[str] = set()
        active_edges: list[dict] = []
        for e in self.dot_edges:
            s_in = e["src"] in primary_set
            t_in = e["dst"] in primary_set
            if s_in and t_in:
                active_edges.append({**e, "isExt": False})
            elif include_ext and not s_in and t_in and e["src"] in self.dot_nodes:
                if e["src"] not in external_set:
                    external_set.add(e["src"])
                    external.append(e["src"])
                active_edges.append({**e, "isExt": True})

        total_n = len(primary) + len(external)
        fast = " splines=polyline; nslimit=2; mclimit=0.2;" if total_n > CONFIG["fastLayoutThreshold"] else ""
        shape = total_n <= CONFIG["shapeMaxNodes"]
        collapse = (not shape) and len(external) > 0

        ext_box_of: dict[str, str] = {}
        ext_boxes: dict[str, dict] = {}
        if collapse:
            for nid in external:
                loc = self.node_loc.get(nid)
                b = "@sec:" + (loc["sectionId"] if loc else "other")
                ext_box_of[nid] = b
                if b not in ext_boxes:
                    ext_boxes[b] = {"loc": loc, "n": 0}
                ext_boxes[b]["n"] += 1

        def grp_order(k: str) -> int:
            return self.group_order.get(k, 10**9)

        lines = [
            f'digraph "" {{ bgcolor="transparent"; compound=true; newrank=true; ranksep=0.55; nodesep=0.35;{fast}',
            '  node [penwidth=1.8, fontname="Helvetica", fontsize=11]; edge [arrowhead=vee, color="#57606a"];',
        ]

        def emit_externals() -> None:
            if not collapse:
                for nid in external:
                    lines.append(self.node_dot_line(nid, True))
                return
            ex = CONFIG["externalStyle"]
            by_ch: dict[str, list[str]] = {}
            for b, g in ext_boxes.items():
                k = g["loc"]["chapterId"] if g["loc"] else "other"
                by_ch.setdefault(k, []).append(b)
            n = 0
            for k in sorted(by_ch.keys(), key=grp_order):
                boxes = by_ch[k]
                loc0 = ext_boxes[boxes[0]]["loc"]
                if use_clusters:
                    n += 1
                    lbl = esc_dot(loc0["chapterTitle"] if loc0 else "other chapters")
                    lines.append(
                        f'  subgraph cluster_ext_{n} {{ label="From {lbl}"; style="rounded,dashed"; '
                        f'color="{ex["color"]}"; fontcolor="{ex["fontcolor"]}"; fontname="Helvetica-Bold"; fontsize=12;'
                    )
                for b in sorted(boxes, key=lambda x: grp_order(x[5:])):
                    g = ext_boxes[b]
                    title = esc_dot(wrap_label(g["loc"]["sectionTitle"] if g["loc"] else "Other")).replace("\n", "\\n")
                    plural = "s" if g["n"] > 1 else ""
                    lines.append(
                        f'    "{esc_dot(b)}" [label="{title}\\n{g["n"]} prerequisite{plural}", '
                        f'shape=box, style="rounded,filled,dashed", color="{ex["color"]}", '
                        f'fillcolor="{ex["fillcolor"]}", fontcolor="{ex["fontcolor"]}"];'
                    )
                if use_clusters:
                    lines.append("  }")

        if use_clusters:
            groups: dict[str, dict] = {}
            for nid in primary:
                loc = self.node_loc.get(nid)
                k = (loc["chapterId"] if is_full else loc["sectionId"]) if loc else "other"
                if k not in groups:
                    t = (loc["chapterTitle"] if is_full else loc["sectionTitle"]) if loc else "Other"
                    groups[k] = {"title": t, "ids": []}
                groups[k]["ids"].append(nid)
            cs = CONFIG["clusterStyle"]
            emit_externals()
            for idx, k in enumerate(sorted(groups.keys(), key=grp_order), start=1):
                grp = groups[k]
                lines.append(
                    f'  subgraph cluster_{idx} {{ label="{esc_dot(grp["title"])}"; style="rounded,filled"; '
                    f'color="{cs["color"]}"; fillcolor="{cs["fillcolor"]}"; fontname="Helvetica-Bold"; '
                    f'fontsize=13; fontcolor="{cs["fontcolor"]}";'
                )
                for nid in grp["ids"]:
                    lines.append(self.node_dot_line(nid, False))
                lines.append("  }")
        else:
            for nid in primary:
                lines.append(self.node_dot_line(nid, False))
            emit_externals()

        def inv(s: str, t: str, minlen: int) -> str:
            ml = f", minlen={minlen}" if minlen > 1 else ""
            return f'  "{s}" -> "{esc_dot(t)}" [style=invis, weight=0{ml}];'

        has_out = {e["src"] for e in active_edges}

        def gate_roots() -> None:
            primary_in = {e["dst"] for e in active_edges if not e["isExt"]}
            for nid in primary:
                if nid not in primary_in:
                    lines.append(inv("__gate", nid, 1))

        if collapse:
            lines.append('  "__gate" [style=invis, width=0, height=0, label=""];')
            for b in ext_boxes:
                lines.append(f'  "{esc_dot(b)}" -> "__gate" [style=invis, weight=0];')
            gate_roots()
        elif shape and external:
            lines.append('  "__top" [style=invis, width=0, height=0, label=""]; "__gate" [style=invis, width=0, height=0, label=""];')
            rows = math.ceil(len(external) / CONFIG["externalsPerRow"])
            for i, nid in enumerate(external):
                row = i % rows
                lines.append(inv("__top", nid, row + 1))
                lines.append(f'  "{esc_dot(nid)}" -> "__gate" [style=invis, weight=0, minlen={rows - row}];')
            gate_roots()

        leaf_level: dict[str, int] = {}
        if shape:
            for e in active_edges:
                dst = e["dst"]
                if dst in has_out or dst in leaf_level:
                    continue
                leaf_level[dst] = len(leaf_level) % CONFIG["leafStaggerLevels"]

        box_edges: set[str] = set()
        for e in active_edges:
            src = ext_box_of[e["src"]] if (e["isExt"] and collapse) else e["src"]
            if src != e["src"]:
                edge_key = f"{src}->{e['dst']}"
                if edge_key in box_edges:
                    continue
                box_edges.add(edge_key)
            attrs: list[str] = []
            lvl = leaf_level.get(e["dst"])
            if e["style"] == "dashed":
                attrs.append("style=dashed")
            if e["isExt"]:
                attrs.append('color="#adb5bd"')
            if lvl:
                attrs.append(f"minlen={lvl + 1}")
            attr_str = f" [{', '.join(attrs)}]" if attrs else ""
            lines.append(f'  "{esc_dot(src)}" -> "{esc_dot(e["dst"])}"{attr_str};')

        lines.append("}")
        ext_txt = f" (+{len(external)} external)" if external else ""
        stats = f"{len(primary)} nodes{ext_txt} \u00b7 {len(active_edges)} edges"
        return "\n".join(lines), stats

    def build_internal_section_dot(self, sec_id: str) -> str:
        """Build a compact DOT graph for one section's internal nodes and edges only."""
        primary = [nid for nid in self.all_ids if (self.node_loc.get(nid) or {}).get("sectionId") == sec_id]
        primary_set = set(primary)
        edges = [e for e in self.dot_edges if e["src"] in primary_set and e["dst"] in primary_set]
        fast = " splines=polyline; nslimit=2; mclimit=0.2;" if len(primary) > CONFIG["fastLayoutThreshold"] else ""
        lines = [
            f'digraph "" {{ bgcolor="transparent"; ranksep=0.5; nodesep=0.32;{fast}',
            '  node [penwidth=1.8, fontname="Helvetica", fontsize=11]; edge [arrowhead=vee, color="#57606a"];',
        ]
        for nid in primary:
            lines.append(self.node_dot_line(nid, False))

        has_in = {e["dst"] for e in edges}
        has_out = {e["src"] for e in edges}
        # Wrap isolated nodes (no internal edges) into a compact grid so flat definition lists stay tidy.
        isolated = [nid for nid in primary if nid not in has_in and nid not in has_out]
        if len(isolated) > 12:
            cols = max(4, min(10, math.ceil(math.sqrt(len(isolated) * 1.4))))
            for i in range(cols, len(isolated)):
                lines.append(f'  "{esc_dot(isolated[i - cols])}" -> "{esc_dot(isolated[i])}" [style=invis, weight=0];')

        leaf_level: dict[str, int] = {}
        for e in edges:
            dst = e["dst"]
            if dst in has_out or dst in leaf_level:
                continue
            leaf_level[dst] = len(leaf_level) % CONFIG["leafStaggerLevels"]

        for e in edges:
            attrs: list[str] = []
            if e["style"] == "dashed":
                attrs.append("style=dashed")
            lvl = leaf_level.get(e["dst"])
            if lvl:
                attrs.append(f"minlen={lvl + 1}")
            attr_str = f" [{', '.join(attrs)}]" if attrs else ""
            lines.append(f'  "{esc_dot(e["src"])}" -> "{esc_dot(e["dst"])}"{attr_str};')

        lines.append("}")
        return "\n".join(lines)

    def group_links(self, ch: dict | None, include_external: bool = False) -> tuple[dict[tuple[str, str], int], dict[str, set[str]]]:
        """Aggregate directed dependency counts between sections of `ch` (or between chapters if ch is None)."""
        units = ch["sections"] if ch else self.clean_chapters
        in_map = {u["id"] for u in units}
        links: dict[tuple[str, str], int] = {}
        ext_used: dict[str, set[str]] = {}
        for e in self.dot_edges:
            ls = self.node_loc.get(e["src"])
            lt = self.node_loc.get(e["dst"])
            if not ls or not lt:
                continue
            ut = lt["sectionId"] if ch else lt["chapterId"]
            if ut not in in_map:
                continue
            us = ls["sectionId"] if ch else ls["chapterId"]
            if us in in_map:
                if us != ut:
                    links[(us, ut)] = links.get((us, ut), 0) + 1
            elif ch and include_external:
                k = f"@ch:{ls['chapterId']}"
                links[(k, ut)] = links.get((k, ut), 0) + 1
                ext_used.setdefault(ls["chapterId"], set()).add(e["src"])
        return links, ext_used

    def view_stats(self, ch_id: str, sec_id: str) -> str:
        """Compute the exact stats summary string for a chapter or full-graph view."""
        is_full = not self.has_chapters or ch_id == "ALL"
        primary = {
            nid for nid in self.all_ids
            if is_full or (
                (loc := self.node_loc.get(nid)) is not None
                and (loc["chapterId"] == ch_id if sec_id == "ALL" else loc["sectionId"] == sec_id)
            )
        }
        external: set[str] = set()
        edge_count = 0
        include_ext = self.has_chapters and not is_full
        for e in self.dot_edges:
            s_in, t_in = e["src"] in primary, e["dst"] in primary
            if s_in and t_in:
                edge_count += 1
            elif include_ext and not s_in and t_in and e["src"] in self.dot_nodes:
                external.add(e["src"])
                edge_count += 1
        ext_txt = f" (+{len(external)} external)" if external else ""
        return f"{len(primary)} nodes{ext_txt} \u00b7 {edge_count} edges"

    def flat_views(self) -> list[tuple[str, str, str, str]]:
        """Return [(view_key, filename, dot_source, stats_text), ...] for non-hierarchical views."""
        views: list[tuple[str, str, str, str]] = []
        if not self.all_ids:
            return views
        if not self.has_chapters:
            dot, stats = self.build_graph_dot("ALL", "ALL")
            views.append(("||ALL|ALL|true|true|true", "full.svg", dot, stats))
            return views

        dot, stats = self.build_overview_dot(None)
        views.append(("|OVERVIEW|ALL|ALL|true|true|true", "overview.svg", dot, stats))

        for ch in self.clean_chapters:
            if len(ch["sections"]) > 1:
                dot, stats = self.build_overview_dot(ch)
                views.append((f"|{ch['id']}|OVERVIEW|ALL|true|true|true", f"{ch['id']}_overview.svg", dot, stats))
            # Small or single-section chapters stay direct Graphviz; large multi-section chapters use two-stage layout.
            if len(ch["sections"]) <= 1 or ch["nodeCount"] <= CONFIG["shapeMaxNodes"]:
                dot, stats = self.build_graph_dot(ch["id"], "ALL")
                views.append((f"|{ch['id']}|ALL|ALL|true|true|true", f"{ch['id']}_all.svg", dot, stats))
            for sec in ch["sections"]:
                dot, stats = self.build_graph_dot(ch["id"], sec["id"])
                views.append((f"|{ch['id']}|{sec['id']}|ALL|true|true|true", f"{sec['id']}.svg", dot, stats))

        return views


# === 3. Rendering SVGs, two-stage composition & writing outputs ===

VIEWBOX_RE = re.compile(r'viewBox="([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)\s+([-\d.eE]+)"')
GRAPH0_RE = re.compile(r'<g\s+id="graph0"[^>]*transform="([^"]*)"[^>]*>(.*)</g>\s*</svg>', re.DOTALL)
BG_POLY_RE = re.compile(r'<polygon\s+fill="(?:transparent|none|white|#ffffff)"\s+stroke="none"\s+points="[^"]*"\s*/>', re.IGNORECASE)
G_TAG_RE = re.compile(r"<g\b|</g>")
NODE_G_RE = re.compile(r'<g\s+[^>]*class="node"[^>]*>')
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.DOTALL)
POLY_PTS_RE = re.compile(r'<polygon[^>]*points="([^"]+)"')
ID_ATTR_RE = re.compile(r'\bid="([^"]+)"')


def parse_svg_geometry(svg: str, id_prefix: str) -> tuple[float, float, str]:
    """Return (width, height, inner_g_xml) where inner_g_xml maps the sub-SVG into [0, w] x [0, h]."""
    vb = VIEWBOX_RE.search(svg)
    g0 = GRAPH0_RE.search(svg)
    if not vb or not g0:
        raise ValueError("Could not parse viewBox or graph0 from Graphviz SVG")
    w, h = float(vb.group(3)), float(vb.group(4))
    tf = g0.group(1)
    inner = BG_POLY_RE.sub("", g0.group(2), count=1)
    # Remove any top-level <title> inside graph0 so nested sub-SVGs don't carry anonymous graph titles.
    inner = re.sub(r"^\s*<title>.*?</title>", "", inner, count=1, flags=re.DOTALL)
    inner = ID_ATTR_RE.sub(lambda m: f'id="{id_prefix}_{m.group(1)}"', inner)
    return w, h, f'<g transform="{tf}">{inner}</g>'


def find_matching_g_end(svg: str, open_end: int) -> int:
    depth = 1
    for m in G_TAG_RE.finditer(svg, open_end):
        if m.group() == "</g>":
            depth -= 1
            if depth == 0:
                return m.end()
        else:
            depth += 1
    raise ValueError("Unmatched <g> in Graphviz SVG")


def polygon_bbox(points_str: str) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for pair in points_str.strip().split():
        x_s, y_s = pair.split(",")
        xs.append(float(x_s))
        ys.append(float(y_s))
    return min(xs), min(ys), max(xs), max(ys)


def wrap_cover_lines(text: str, bw: float, bh: float) -> list[str]:
    """Wrap a cluster title into 1-3 lines adapted to the box aspect ratio."""
    ratio = bw / max(bh, 1.0)
    target = max(12, min(28, int(ratio * 10)))
    if len(text) <= target:
        return [text]
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= target:
            cur += " " + w
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > 3:
        lines = lines[:2] + [" ".join(lines[2:])]
    return lines


ATTR_SCALE_RE = re.compile(r'(data-(?:box-w|box-h|node-scale))="([-\d.eE]+)"')


def rescale_nested_lod_attrs(xml: str, factor: float) -> str:
    """Scale nested cluster data-box-w / data-box-h / data-node-scale when embedding a sub-SVG."""
    return ATTR_SCALE_RE.sub(lambda m: f'{m.group(1)}="{float(m.group(2)) * factor:.6g}"', xml)


def compose_macro_svg(
    dot_bin: str,
    units: list[dict],
    unit_svgs: dict[str, tuple[float, float, str]],
    links: dict[tuple[str, str], int],
    ext_chapters: dict[str, set[str]],
    chapters_by_id: dict[str, dict],
    group_order: dict[str, int],
    cluster_style: dict[str, str],
    lod_level: str = "section",
    timeout: int = 300,
) -> str:
    """Lay out `units` as balanced boxes using the overview DAG and embed scaled sub-SVGs inside."""
    present = [u for u in units if u["id"] in unit_svgs]
    weights = [math.sqrt(max(1, u.get("nodeCount", 1))) for u in present]
    w_min = min(weights) if weights else 1.0
    w_max = max(weights) if weights else 1.0

    # Normalize box sizes into a harmonious ~2.5x range so small groups stay readable and
    # inter-group dependency arrows stay prominent instead of drowning next to huge chapters.
    base_w = 1350.0
    pad = 42.0
    font_size = 44.0
    header_h = font_size * 1.85
    stroke_w = 5.0
    radius = 22.0
    edge_pw_base = 4.2
    edge_fs = 34.0
    ranksep = 2.4
    nodesep = 1.4
    arrowsize = 2.0

    box_dims: dict[str, tuple[float, float]] = {}
    for u, wt in zip(present, weights):
        uid = u["id"]
        sub_w, sub_h, _ = unit_svgs[uid]
        t = (wt - w_min) / (w_max - w_min) if w_max > w_min else 0.5
        bw = base_w * (0.68 + 1.05 * t)
        sub_aspect = max(1.35, min(2.8, sub_w / max(sub_h, 1.0)))
        bh = max(480.0, bw / sub_aspect)
        box_dims[uid] = (bw, bh)

    ex = CONFIG["externalStyle"]
    unit_by_id = {u["id"]: u for u in units}
    lines = [
        f'digraph "" {{ bgcolor="transparent"; rankdir=TB; ranksep={ranksep:.2f}; nodesep={nodesep:.2f}; splines=polyline;',
        f'  edge [arrowhead=vee, color="#4b5563", fontname="Helvetica-Bold", fontsize={edge_fs:.1f}, fontcolor="#374151", arrowsize={arrowsize:.2f}];',
    ]
    for u in present:
        uid = u["id"]
        bw, bh = box_dims[uid]
        lines.append(f'  "{esc_dot(uid)}" [label="", shape=box, fixedsize=true, width={bw / 72.0:.3f}, height={bh / 72.0:.3f}];')

    if ext_chapters:
        ext_ids = sorted(ext_chapters.keys(), key=lambda c: group_order.get(c, 10**9))
        for cid in ext_ids:
            c = chapters_by_id.get(cid)
            n = len(ext_chapters[cid])
            plural = "s" if n > 1 else ""
            lbl = esc_dot(c["fullTitle"] if c else cid)
            lines.append(
                f'  "@ch:{esc_dot(cid)}" [label="From {lbl}\\n({n} result{plural} used)", '
                f'shape=box, style="rounded,filled,dashed", fontname="Helvetica-Bold", fontsize=34, '
                f'penwidth={stroke_w:.1f}, margin="0.55,0.35", '
                f'color="{ex["color"]}", fillcolor="{ex["fillcolor"]}", fontcolor="{ex["fontcolor"]}"];'
            )
        lines.append("  { rank=min; " + "; ".join(f'"@ch:{esc_dot(cid)}"' for cid in ext_ids) + "; }")

    for (src, dst), w in links.items():
        if src not in unit_by_id and not src.startswith("@ch:"):
            continue
        if dst not in unit_by_id:
            continue
        pw = edge_pw_base * min(3.2, 0.85 + math.log2(w + 1) * 0.45)
        extra_color = "" if src in unit_by_id else ', color="#9ca3af"'
        lines.append(f'  "{esc_dot(src)}" -> "{esc_dot(dst)}" [label=" {w}", penwidth={pw:.2f}{extra_color}];')
    lines.append("}")

    macro_svg = render_svg(dot_bin, "\n".join(lines), timeout=timeout)

    # Replace each macro placeholder box with a cluster frame containing its scaled sub-SVG
    # plus a strictly box-fitted centered cover title shown when zoomed out.
    out: list[str] = []
    pos = 0
    min_node_scale = 1.0
    for m in NODE_G_RE.finditer(macro_svg):
        if m.start() < pos:
            continue
        end = find_matching_g_end(macro_svg, m.end())
        block = macro_svg[m.start():end]
        tm = TITLE_RE.search(block)
        uid = tm.group(1).strip() if tm else ""
        if uid not in unit_svgs:
            continue
        pm = POLY_PTS_RE.search(block)
        if not pm:
            continue
        min_x, min_y, max_x, max_y = polygon_bbox(pm.group(1))
        bw, bh = max_x - min_x, max_y - min_y
        w, h, inner_g = unit_svgs[uid]
        avail_w = max(bw - 2.0 * pad, 1.0)
        avail_h = max(bh - header_h - 2.0 * pad, 1.0)
        fit_s = min(avail_w / max(w, 1.0), avail_h / max(h, 1.0))
        scaled_w, scaled_h = w * fit_s, h * fit_s
        inner_x = min_x + (bw - scaled_w) / 2.0
        inner_y = min_y + header_h + (bh - header_h - scaled_h) / 2.0

        nested_g = rescale_nested_lod_attrs(inner_g, fit_s)
        min_node_scale = min(min_node_scale, fit_s)
        for sm in re.finditer(r'data-node-scale="([-\d.eE]+)"', nested_g):
            min_node_scale = min(min_node_scale, float(sm.group(1)))

        unit = unit_by_id[uid]
        raw_title = unit["fullTitle"]
        title = xml_escape(raw_title)
        hdr_fs = min(font_size, (bw - 2.0 * pad) / (max(len(raw_title), 6) * 0.62))

        # Centered cover title & subtitle strictly clamped inside bw x bh (zero overflow).
        c_lines = wrap_cover_lines(raw_title, bw, bh)
        max_chars = max(len(ln) for ln in c_lines)
        sub_text = (
            f"{len(unit['sections'])} sections \u00b7 {unit['nodeCount']} nodes"
            if lod_level == "chapter" and "sections" in unit
            else f"{unit['nodeCount']} nodes"
        )
        cover_fs = min(
            bh * 0.48 / (len(c_lines) + 0.85),
            (bw * 0.84) / (max(max_chars, 5) * 0.64),
        )
        sub_fs = min(
            cover_fs * 0.50,
            (bw * 0.84) / (max(len(sub_text), 5) * 0.58),
            bh * 0.16,
        )
        line_h = cover_fs * 1.18
        block_h = len(c_lines) * line_h + sub_fs * 1.45
        cx = min_x + bw / 2.0
        y0 = min_y + (bh - block_h) / 2.0 + cover_fs * 0.85
        cover_texts = [
            f'<text x="{cx:.2f}" y="{y0 + i * line_h:.2f}" text-anchor="middle" '
            f'font-family="Helvetica,sans-serif" font-weight="bold" font-size="{cover_fs:.1f}" '
            f'fill="{cluster_style["fontcolor"]}">{xml_escape(ln)}</text>'
            for i, ln in enumerate(c_lines)
        ]
        sub_y = y0 + len(c_lines) * line_h + sub_fs * 0.30
        cover_texts.append(
            f'<text x="{cx:.2f}" y="{sub_y:.2f}" text-anchor="middle" '
            f'font-family="Helvetica,sans-serif" font-size="{sub_fs:.1f}" '
            f'fill="#57606a">{xml_escape(sub_text)}</text>'
        )

        cluster_xml = (
            f'<g class="cluster" data-group-id="{xml_escape(uid)}" data-lod="{lod_level}" '
            f'data-box-w="{bw:.2f}" data-box-h="{bh:.2f}" data-node-scale="{fit_s:.6g}">'
            f'<rect class="dep-cluster-bg" x="{min_x:.2f}" y="{min_y:.2f}" width="{bw:.2f}" height="{bh:.2f}" '
            f'rx="{radius:.1f}" ry="{radius:.1f}" fill="{cluster_style["fillcolor"]}" '
            f'stroke="{cluster_style["color"]}" stroke-width="{stroke_w:.2f}"/>'
            f'<g class="dep-cluster-detail">'
            f'<text x="{min_x + pad:.2f}" y="{min_y + pad * 0.45 + hdr_fs:.2f}" '
            f'font-family="Helvetica,sans-serif" font-weight="bold" font-size="{hdr_fs:.1f}" '
            f'fill="{cluster_style["fontcolor"]}">{title}</text>'
            f'<g transform="translate({inner_x:.2f},{inner_y:.2f}) scale({fit_s:.6g})">{nested_g}</g>'
            f"</g>"
            f'<g class="dep-cluster-cover">'
            f'<rect x="{min_x:.2f}" y="{min_y:.2f}" width="{bw:.2f}" height="{bh:.2f}" fill="transparent"/>'
            f'{"".join(cover_texts)}'
            f"</g>"
            f"</g>"
        )
        out.append(macro_svg[pos:m.start()])
        out.append(cluster_xml)
        pos = end
    out.append(macro_svg[pos:])
    result = "".join(out)
    return result.replace("<svg ", f'<svg data-hierarchical="1" data-min-scale="{min_node_scale:.6g}" ', 1)


def render_svg(dot_bin: str, dot_src: str, timeout: int = 300) -> str:
    proc = subprocess.run(
        [dot_bin, "-Tsvg"],
        input=dot_src.encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=True,
    )
    svg = proc.stdout.decode("utf-8")
    idx = svg.find("<svg")
    if idx < 0:
        raise RuntimeError("dot output did not contain <svg>")
    return svg[idx:]


def inject_manifest(html: str, manifest: dict) -> str:
    payload = json.dumps(manifest, separators=(",", ":"))
    if PRECOMPUTED_RE.search(html):
        return PRECOMPUTED_RE.sub(
            lambda _: f"/* __DEP_PRECOMPUTED__ */ {payload} /* __END_DEP_PRECOMPUTED__ */",
            html,
            count=1,
        )
    anchor = '<script src="js/jquery.min.js"'
    if anchor in html:
        return html.replace(
            anchor,
            f"<script>window.__DEP_PRECOMPUTED = /* __DEP_PRECOMPUTED__ */ {payload} /* __END_DEP_PRECOMPUTED__ */;</script>\n{anchor}",
            1,
        )
    raise ValueError("Could not find manifest injection point in dep_graph_document.html")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-render dependency graph SVGs and split statement modals.")
    parser.add_argument("blueprint_dir", type=Path, help="Path to built blueprint web directory")
    parser.add_argument("--require-dot", action="store_true", help="Fail if Graphviz `dot` is not installed")
    parser.add_argument("--skip-svg", action="store_true", help="Only split statement modals; skip SVG rendering")
    parser.add_argument("--timeout", type=int, default=300, help="Per-view dot timeout in seconds (default: 300)")
    parser.add_argument("--file", default="dep_graph_document.html", help="Target HTML filename inside blueprint_dir")
    args = parser.parse_args()

    page_path = args.blueprint_dir / args.file
    if not page_path.is_file():
        sys.exit(f"Not found: {page_path}")

    t0 = time.monotonic()
    html = page_path.read_text(encoding="utf-8")
    orig_size = len(html.encode("utf-8"))

    raw_dot, chapters, node_titles = extract_embedded_data(html)
    model = GraphModel(raw_dot, chapters, node_titles)

    data_dir = args.blueprint_dir / "dep_graph_data"
    stmt_dir = data_dir / "statements"
    svg_dir = data_dir / "svg"
    if data_dir.exists():
        shutil.rmtree(data_dir)
    stmt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract statement modals into per-section JSON chunks.
    stripped_html, modals = extract_statements(html)
    buckets: dict[str, dict[str, str]] = {}
    for nid, modal_html in modals.items():
        loc = model.node_loc.get(nid)
        bucket = loc["sectionId"] if loc else "other"
        buckets.setdefault(bucket, {})[nid] = modal_html
    for bucket, chunk in buckets.items():
        (stmt_dir / f"{bucket}.json").write_text(
            json.dumps(chunk, separators=(",", ":")),
            encoding="utf-8",
        )

    manifest: dict = {"graphs": {}}
    if modals:
        manifest["statementDir"] = "dep_graph_data/statements"

    # 2. Pre-render canonical views with native Graphviz dot.
    dot_bin = None if args.skip_svg else shutil.which("dot")
    if not args.skip_svg and not dot_bin:
        msg = "Graphviz `dot` not found in PATH; skipping SVG pre-rendering."
        if args.require_dot:
            sys.exit(msg)
        print(f"warning: {msg}", file=sys.stderr)

    rendered = 0
    svg_bytes = 0
    if dot_bin:
        svg_dir.mkdir(parents=True, exist_ok=True)
        workers = max(1, min(os.cpu_count() or 4, 8))

        def save_view(key: str, fname: str, stats: str, svg: str) -> None:
            nonlocal rendered, svg_bytes
            encoded = svg.encode("utf-8")
            (svg_dir / fname).write_bytes(encoded)
            svg_bytes += len(encoded)
            rendered += 1
            manifest["graphs"][key] = {"file": f"dep_graph_data/svg/{fname}", "stats": stats}

        # 2a. Render flat views (overviews, small chapters, individual sections) in parallel.
        views = model.flat_views()

        def run_flat(item: tuple[str, str, str, str]) -> tuple[str, str, str, str | None, str | None]:
            key, fname, dot_src, stats = item
            try:
                return key, fname, stats, render_svg(dot_bin, dot_src, timeout=args.timeout), None
            except Exception as exc:  # noqa: BLE001
                return key, fname, stats, None, str(exc)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for key, fname, stats, svg, err in pool.map(run_flat, views):
                if svg is None:
                    print(f"warning: failed to render {fname}: {err}", file=sys.stderr)
                    continue
                save_view(key, fname, stats, svg)

        # 2b. Two-stage overview-guided composition for large chapters (>600 nodes) and full graph.
        if model.has_chapters:
            all_sections = [sec for ch in model.clean_chapters for sec in ch["sections"]]

            def run_inner_sec(sec: dict) -> tuple[str, tuple[float, float, str] | None, str | None]:
                sid = sec["id"]
                try:
                    svg = render_svg(dot_bin, model.build_internal_section_dot(sid), timeout=args.timeout)
                    return sid, parse_svg_geometry(svg, sid), None
                except Exception as exc:  # noqa: BLE001
                    return sid, None, str(exc)

            sec_inner: dict[str, tuple[float, float, str]] = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for sid, geom, err in pool.map(run_inner_sec, all_sections):
                    if geom is None:
                        print(f"warning: failed internal section {sid}: {err}", file=sys.stderr)
                    else:
                        sec_inner[sid] = geom

            ch_by_id = {c["id"]: c for c in model.clean_chapters}
            sec_style = CONFIG["clusterStyle"]
            ch_style = {"color": "#7cb697", "fillcolor": "#eaf4ee", "fontcolor": "#1f2328"}
            ch_inner: dict[str, tuple[float, float, str]] = {}

            for ch in model.clean_chapters:
                cid = ch["id"]
                secs = [s for s in ch["sections"] if s["id"] in sec_inner]
                if not secs:
                    continue
                if len(secs) == 1:
                    ch_inner[cid] = sec_inner[secs[0]["id"]]
                else:
                    try:
                        inner_links, _ = model.group_links(ch, include_external=False)
                        ch_svg_inner = compose_macro_svg(
                            dot_bin, secs, sec_inner, inner_links, {}, ch_by_id,
                            model.group_order, sec_style, lod_level="section", timeout=args.timeout,
                        )
                        ch_inner[cid] = parse_svg_geometry(ch_svg_inner, cid)
                    except Exception as exc:  # noqa: BLE001
                        print(f"warning: failed internal chapter {cid}: {exc}", file=sys.stderr)

                if len(ch["sections"]) > 1 and ch["nodeCount"] > CONFIG["shapeMaxNodes"]:
                    try:
                        ch_links, ch_ext = model.group_links(ch, include_external=True)
                        ch_svg = compose_macro_svg(
                            dot_bin, secs, sec_inner, ch_links, ch_ext, ch_by_id,
                            model.group_order, sec_style, lod_level="section", timeout=args.timeout,
                        )
                        save_view(f"|{cid}|ALL|ALL|true|true|true", f"{cid}_all.svg", model.view_stats(cid, "ALL"), ch_svg)
                        vb = VIEWBOX_RE.search(ch_svg)
                        if vb:
                            w, h = float(vb.group(3)), float(vb.group(4))
                            print(f"  hierarchical {cid}_all.svg: {len(ch_svg)/1e6:.2f} MB, {w:.0f}x{h:.0f} ({w/h:.1f}:1)")
                    except Exception as exc:  # noqa: BLE001
                        print(f"warning: failed hierarchical {cid}_all.svg: {exc}", file=sys.stderr)

            # Compose full.svg from the 7 chapter boxes arranged by the chapter overview.
            if ch_inner:
                try:
                    full_links, _ = model.group_links(None, include_external=False)
                    full_svg = compose_macro_svg(
                        dot_bin, model.clean_chapters, ch_inner, full_links, {}, ch_by_id,
                        model.group_order, ch_style, lod_level="chapter", timeout=args.timeout,
                    )
                    save_view("|ALL|ALL|ALL|true|true|true", "full.svg", model.view_stats("ALL", "ALL"), full_svg)
                    vb = VIEWBOX_RE.search(full_svg)
                    if vb:
                        w, h = float(vb.group(3)), float(vb.group(4))
                        print(f"  hierarchical full.svg: {len(full_svg)/1e6:.2f} MB, {w:.0f}x{h:.0f} ({w/h:.1f}:1)")
                except Exception as exc:  # noqa: BLE001
                    print(f"warning: failed hierarchical full.svg: {exc}", file=sys.stderr)

    final_html = inject_manifest(stripped_html, manifest)
    page_path.write_text(final_html, encoding="utf-8")
    new_size = len(final_html.encode("utf-8"))
    elapsed = time.monotonic() - t0

    print(
        f"dep_graph_document.html: {orig_size / 1e6:.2f} MB -> {new_size / 1e6:.2f} MB | "
        f"statements: {len(modals)} modals in {len(buckets)} chunks | "
        f"SVGs: {rendered} rendered ({svg_bytes / 1e6:.2f} MB) | "
        f"time: {elapsed:.1f}s"
    )


if __name__ == "__main__":
    main()
