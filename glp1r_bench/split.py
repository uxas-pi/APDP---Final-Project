"""Context/answer splitter for JATS XML (dataset structure of 2026-12-07, teammate spec).

Every top-level body section, plus front/back matter, is classified as one of:
    CONTEXT    introduction | methods          -> context/<id>.json  (agents read)
    ANSWER     results | discussion | conclusions -> answers/<id>.json (scoring reads)
    DROP       supplementary, declarations, references, highlights, ...
    UNMATCHED  untitled or unrecognised        -> excluded from both, flagged for hand review

Rules (from the dataset spec):
  * match on sec-type and title text, never on position;
  * DROP title patterns are checked first, so "Supplementary materials" can never
    match a methods rule;
  * supplementary-material, figures, figure captions and tables are removed from
    context text; title and abstract never enter context;
  * prose stays prose: sections are markdown strings.
Additionally, sentences in context that announce the paper's own findings
("Here we show that ...") are removed and logged as REDACT lines.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

from lxml import etree

SPLITTER_VERSION = "v1.0-b"  # "-b": this pipeline (Europe PMC newest-500 pull), distinct from teammate v1.2

PARSER = etree.XMLParser(resolve_entities=False, no_network=True, load_dtd=False, recover=False)

# Elements never allowed in agent-visible text.
CONTEXT_STRIP = ("fig", "fig-group", "table-wrap", "table-wrap-group", "supplementary-material",
                 "media", "graphic", "inline-supplementary-material")

# ------------------------------------------------------------------ classification

SECTYPE_MAP = {
    "intro": ("CONTEXT", "introduction"), "introduction": ("CONTEXT", "introduction"),
    "background": ("CONTEXT", "introduction"),
    "methods": ("CONTEXT", "methods"), "materials|methods": ("CONTEXT", "methods"),
    "methods|materials": ("CONTEXT", "methods"), "materials": ("CONTEXT", "methods"),
    "results": ("ANSWER", "results"), "results|discussion": ("ANSWER", "results"),
    "discussion": ("ANSWER", "discussion"), "conclusions": ("ANSWER", "conclusions"),
    "conclusion": ("ANSWER", "conclusions"), "discussion|conclusions": ("ANSWER", "discussion"),
    "supplementary-material": ("DROP", None), "display-objects": ("DROP", None),
}

_R = lambda p: re.compile(p)  # noqa: E731
DROP_TITLE = [_R(p) for p in (
    r"supplement", r"supporting information", r"^acknowledg", r"funding", r"financial support",
    r"contributions?$", r"^author", r"conflicts? of interest", r"competing interest", r"^declarations?",
    r"disclosure", r"data( and (code|materials?|software))? (availability|sharing|access)",
    r"availability of (data|materials?)", r"^code availability", r"^ethic", r"ethical (approval|statement)",
    r"^consent", r"^abbreviations?", r"^footnotes?", r"\breferences?$", r"^bibliography", r"^credit\b",
    r"article information", r"associated data", r"significance", r"highlights?", r"graphical abstract",
    r"research in context", r"key (points|messages|findings)", r"what is (already )?known",
    r"what (this|the) study adds", r"^abstract$", r"^summary$", r"^lay summary", r"^plain language",
    r"^glossary", r"^nomenclature", r"^appendix", r"^orcid", r"^publisher", r"^notes?$",
    r"contributor information", r"manuscript information", r"article and author information",
    r"lived experience", r"patient and public involvement", r"institutional review board", r"informed consent",
    r"^online content", r"source data", r"extended data", r"^peer review", r"^reporting summary",
    r"^data sharing", r"^trial registration", r"^related links",
    r"key takeaways?", r"key summary points?", r"^contributors?$", r"^additional (information|files?)",
    r"^grants?$", r"accession codes?", r"generative ai", r"prior presentation", r"research awareness",
    r"^editor", r"^reviewer", r"^supporting material", r"^study highlights?", r"^take-?home",
)]
RESULTS_BEARING_DROP = re.compile(r"supplement|supporting|source data|extended data|appendix")
ANSWER_TITLE = [(_R(p), slot) for p, slot in (
    (r"results? and discussion", "results"), (r"discussion and results?", "results"),
    (r"^results?\b", "results"), (r"\bresults?$", "results"), (r"^findings$", "results"),
    (r"^discussion", "discussion"), (r"discussion$", "discussion"),
    (r"^conclusions?", "conclusions"), (r"concluding remarks", "conclusions"), (r"conclusions?$", "conclusions"),
    (r"limitations?", "discussion"), (r"future (directions|perspectives|work)", "discussion"),
    (r"^(perspectives?|outlook)$", "discussion"),
)]
CONTEXT_TITLE = [(_R(p), slot) for p, slot in (
    (r"^introduction", "introduction"), (r"^background", "introduction"), (r"^intro$", "introduction"),
    # Nature-family journals title the introduction "Main" (results follow under their own headings).
    (r"^main$", "introduction"),
    (r"materials? and methods?", "methods"), (r"methods? and materials?", "methods"),
    (r"^(online |star ?)?methods?\b", "methods"), (r"\bmethods?$", "methods"), (r"methodology", "methods"),
    (r"^experimental( (procedures|section|methods|design|model|models|details))?$", "methods"),
    (r"research design", "methods"), (r"study design", "methods"),
    (r"^materials?$", "methods"),
)]


def norm_title(t: str) -> str:
    t = " ".join(t.split()).lower().replace("&", "and")
    t = re.sub(r"^(\d+(\.\d+)*\.?|[ivx]+\.|[a-h]\.)\s*[|:.)\-–]?\s*", "", t)  # "2.", "2 |", "II.", "A."
    t = re.sub(r"[^\w\s|]", " ", t)
    return " ".join(t.split())


def classify(sec: etree._Element) -> tuple[str, str | None, str]:
    """Return (label, slot, how) for a top-level <sec>."""
    title_el = sec.find("title")
    raw_title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
    t = norm_title(raw_title)
    sectype = (sec.get("sec-type") or "").strip().lower()
    if t and any(p.search(t) for p in DROP_TITLE):
        return "DROP", None, "title"
    if sectype in SECTYPE_MAP:
        label, slot = SECTYPE_MAP[sectype]
        return label, slot, "sec-type"
    if not t:
        return "UNMATCHED", None, "untitled"
    for p, slot in ANSWER_TITLE:
        if p.search(t):
            return "ANSWER", slot, "title"
    for p, slot in CONTEXT_TITLE:
        if p.search(t):
            return "CONTEXT", slot, "title"
    return "UNMATCHED", None, "unrecognised title"


# ------------------------------------------------------------------ rendering

def _remove_keep_tail(el: etree._Element) -> None:
    parent = el.getparent()
    if parent is None:
        return
    tail = el.tail or ""
    prev = el.getprevious()
    if tail.strip():
        if prev is not None:
            prev.tail = (prev.tail or "") + " " + tail
        else:
            parent.text = (parent.text or "") + " " + tail
    parent.remove(el)


def strip_elements(el: etree._Element, tags: tuple[str, ...]) -> tuple[etree._Element, dict]:
    el = copy.deepcopy(el)
    counts: dict[str, int] = {}
    for tag in tags:
        for x in el.findall(".//" + tag):
            counts[tag] = counts.get(tag, 0) + 1
            _remove_keep_tail(x)
    return el, counts


def text_of(el: etree._Element) -> str:
    return " ".join("".join(el.itertext()).split())


def render_table(tw: etree._Element) -> str:
    lines = []
    label, cap = tw.findtext("label") or "", tw.find("caption")
    lines.append(f"[Table{(' ' + label) if label else ''}] {text_of(cap) if cap is not None else ''}".rstrip())
    for tr in tw.iter("tr"):
        cells = [text_of(c) for c in tr if etree.QName(c).localname in ("td", "th")]
        if any(cells):
            lines.append("| " + " | ".join(cells) + " |")
    for fn in tw.findall(".//table-wrap-foot"):
        lines.append(text_of(fn))
    return "\n".join(lines)


def render_fig(fig: etree._Element) -> str:
    label, cap = fig.findtext("label") or "", fig.find("caption")
    return f"[Figure{(' ' + label) if label else ''}] {text_of(cap) if cap is not None else ''}".rstrip()


def render(sec: etree._Element, level: int = 2) -> str:
    """Section -> markdown. Nested <sec> become headings; title of `sec` itself is not emitted."""
    out = []
    for child in sec:
        if not isinstance(child.tag, str):
            continue
        tag = etree.QName(child).localname
        if tag in ("title", "label"):
            continue
        if tag == "sec":
            st = child.find("title")
            heading = text_of(st) if st is not None else ""
            body = render(child, level + 1)
            if heading:
                out.append("#" * min(level, 6) + " " + heading)
            if body:
                out.append(body)
        elif tag in ("list",):
            out.append("\n".join("- " + text_of(li) for li in child.findall("list-item")))
        elif tag in ("table-wrap", "table-wrap-group"):
            out.extend(render_table(t) for t in ([child] if tag == "table-wrap" else child.findall("table-wrap")))
        elif tag in ("fig", "fig-group"):
            out.extend(render_fig(f) for f in ([child] if tag == "fig" else child.findall("fig")))
        else:
            # paragraphs may embed figs/tables (common in JATS); render those separately
            inner_figs = child.findall(".//fig") + child.findall(".//table-wrap")
            stripped, _ = strip_elements(child, ("fig", "table-wrap"))
            txt = text_of(stripped)
            if txt:
                out.append(txt)
            for x in inner_figs:
                out.append(render_table(x) if etree.QName(x).localname == "table-wrap" else render_fig(x))
    return "\n\n".join(o for o in out if o)


# ------------------------------------------------------------------ redaction of finding claims

_ABBR = re.compile(r"\b(et al|e\.g|i\.e|Fig|Figs|vs|approx|ca|cf|No|Ref|Refs|Eq|Dr|St|Inc|Ltd|Co|Corp|resp)\.", re.I)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_ADV = r"(here\s+|now\s+|further\s+|also\s+|additionally\s+|then\s+|next\s+|subsequently\s+|finally\s+)?"
# Strong patterns: applied to every context section (intro and methods).
_CLAIM_STRONG = [re.compile(p, re.I) for p in (
    r"\bwe\s+" + _ADV + r"(show|showed|shown|demonstrate|demonstrated|reveal|revealed)\b",
    r"\bwe\s+" + _ADV + r"(find|found|observed|discovered|uncovered|established|confirmed|report)\s+(that|a|an|the|novel|new)\b",
    r"\b(our|the present|the current)\s+(results|findings|data|observations)\b",
    r"\b(this|the present|the current|our)\s+(study|work|report|paper|manuscript|research)\s+"
    r"(shows|showed|demonstrates|demonstrated|reveals|revealed|finds|found|identifies|identified|provides|"
    r"establishes|uncovers|highlights|suggests|indicates|supports|validates|positions|reframes|offers|"
    r"underscores|expands|advances|presents)\b",
    r"\boverall,? (our|this)\b",
)]
# Additional patterns: introduction only (in methods, "we identified individuals ..." is procedure).
_CLAIM_INTRO = _CLAIM_STRONG + [re.compile(p, re.I) for p in (
    r"\bwe\s+" + _ADV + r"(identify|identified|uncover|uncovered|discover|discovered|establish|established|"
    r"provide evidence|characteri[sz]ed|developed|designed|generated|engineered)\b(?![^.]*\b(whether|if)\b)",
    r"\b(here|in this (study|work|report|paper)|in the present study)\b[^.]{0,200}\b(found|showed|demonstrated|"
    r"revealed|observed|identified|uncovered|discovered)\s+(that|a|an|the)\b",
    r"\bour (studies|experiments|analyses) (reveal|show|demonstrate|identify|establish|suggest|indicate)",
)]
# "In this study, X normalized Y." -- a claim with no "we"/"our". Lead-in sentences are
# treated as claims unless phrased as an aim or a description of approach.
_LEAD_IN = re.compile(r"^\W*(in this (study|work|report|paper)|in the (present|current) (study|work)|here)\b", re.I)
_AIM = re.compile(r"\b(whether|aim|aimed|sought|seek|investigat\w*|examin\w*|evaluat\w*|explor\w*|assess\w*|"
                  r"test\w*|to (determine|understand|define|characteri[sz]e|identify|address|elucidate|clarify|compare)|"
                  r"we (use|used|employ|employed|apply|applied|combine|combined)|using)\b", re.I)


# A sentence that cites a figure AND carries statistics is reporting data, wherever it sits.
_FIG_REF = re.compile(r"\b(fig(ure)?s?\.?\s*[S]?\d+|supplementary (fig|table))", re.I)
# Percentages are deliberately not used: methods are full of "0.5% w/w", "10% FBS", "0.9% saline".
_STATS = re.compile(r"±|\+/-|\bp\s*[<>=≤]\s*0?\.\d|\bSEM\b|\bSD\b|fold[- ]change", re.I)


def _is_claim(s: str, patterns) -> bool:
    if any(p.search(s) for p in patterns):
        return True
    if _FIG_REF.search(s) and _STATS.search(s):
        return True
    return patterns is _CLAIM_INTRO and bool(_LEAD_IN.search(s)) and not _AIM.search(s)


def split_sentences(text: str) -> list[str]:
    protected = _ABBR.sub(lambda m: m.group(0).replace(".", "\x00"), text)
    return [s.replace("\x00", ".") for s in _SENT.split(protected)]


def redact_claims(md: str, slot: str) -> tuple[str, list[str]]:
    """Remove sentences announcing the paper's own findings.

    Introduction: once a claim sentence appears in a paragraph, the rest of that
    paragraph is removed too (findings summaries continue without trigger words,
    e.g. "We show X. Inhibiting this population restores Y.").
    """
    patterns = _CLAIM_INTRO if slot == "introduction" else _CLAIM_STRONG
    tail_rule = slot == "introduction"
    removed, out_paras = [], []
    for para in md.split("\n\n"):
        if para.startswith("#") or para.startswith("|"):
            out_paras.append(para)
            continue
        keep, tripped = [], False
        for s in split_sentences(para):
            if tripped or _is_claim(s, patterns):
                removed.append(s)
                tripped = tripped or tail_rule
            else:
                keep.append(s)
        if keep:
            out_paras.append(" ".join(keep))
    return "\n\n".join(out_paras), removed


# ------------------------------------------------------------------ main entry

@dataclass
class SplitResult:
    context: dict[str, str] = field(default_factory=dict)     # introduction, methods
    answers: dict[str, str] = field(default_factory=dict)     # results, discussion, conclusions, unclassified
    log: list[tuple] = field(default_factory=list)           # (label, title, n_paragraphs, note)
    redactions: list[tuple[str, str]] = field(default_factory=list)
    stripped_from_context: dict[str, int] = field(default_factory=dict)
    sectype_used: int = 0
    n_top_sections: int = 0


def split_article(xml_bytes: bytes) -> SplitResult:
    root = etree.fromstring(xml_bytes, PARSER)
    res = SplitResult()
    ctx_parts: dict[str, list[str]] = {"introduction": [], "methods": []}
    # "unclassified": body text whose heading matched no rule (e.g. Nature-style topic headings
    # such as "GLP1RAs induce distinct brain activation"). It is kept on the ANSWER side, never in
    # context, so an unrecognised heading can never leak; the audit log flags each one for review.
    ans_parts: dict[str, list[str]] = {"results": [], "discussion": [], "conclusions": [], "unclassified": []}
    FLOATING = {"fig", "fig-group", "table-wrap", "table-wrap-group", "supplementary-material",
                "boxed-text", "def-list", "graphic", "media", "disp-formula"}
    lead_paras: list[tuple[int, int]] = []  # (index in unclassified, index in log)
    seen_section = False

    front = root.find("front")
    if front is not None:
        if front.find(".//article-title") is not None:
            res.log.append(("DROP", "Title", 0, "never in context"))
        for ab in front.findall(".//abstract"):
            kind = ab.get("abstract-type") or "abstract"
            res.log.append(("DROP", f"Abstract ({kind})", len(ab.findall(".//p")), "never in context"))

    body = root.find("body")
    if body is not None:
        for child in body:
            if not isinstance(child.tag, str):
                continue
            tag = etree.QName(child).localname
            if tag in FLOATING:  # figures/tables/boxes floating in the body: never context
                res.log.append(("DROP", f"(floating <{tag}>)", len(child.findall(".//p")),
                                "may contain result tables"))
                continue
            if tag != "sec":
                # Untitled content directly under <body>: cannot be classified, so it goes to the
                # ANSWER side (never context) and is flagged. A leading run of such paragraphs may
                # be recovered as the introduction after the loop (see lead_para_idx).
                n_p = 1 if tag == "p" else len(child.findall(".//p"))
                # A bare <p> holds text, not child elements, so render() would return "".
                txt = text_of(child) if tag == "p" else (render(child) or text_of(child))
                if txt:
                    if not seen_section:
                        lead_paras.append((len(ans_parts["unclassified"]), len(res.log)))
                    ans_parts["unclassified"].append(txt)
                res.log.append(("UNMATCHED", f"(untitled <{tag}>)", n_p,
                                ">>> REVIEW BY HAND (kept in answers.unclassified)"))
                continue
            seen_section = True
            res.n_top_sections += 1
            label, slot, how = classify(child)
            if how == "sec-type":
                res.sectype_used += 1
            title = text_of(child.find("title")) if child.find("title") is not None else "(untitled)"
            n_p = len(child.findall(".//p"))
            note = ""
            if label == "CONTEXT":
                clean, counts = strip_elements(child, CONTEXT_STRIP)
                for k, v in counts.items():
                    res.stripped_from_context[k] = res.stripped_from_context.get(k, 0) + v
                md, removed = redact_claims(render(clean), slot)
                res.redactions.extend((title, s) for s in removed)
                ctx_parts[slot].append(f"## {title}\n\n{md}" if ctx_parts[slot] else md)
                bits = [f"{v} {k} removed" for k, v in counts.items()]
                if removed:
                    bits.append(f"{len(removed)} claim sentence(s) redacted")
                note = "; ".join(bits)
            elif label == "ANSWER":
                ans_parts[slot].append(f"## {title}\n\n{render(child)}" if ans_parts[slot] else render(child))
                if slot == "results" and "discussion" in norm_title(title):
                    note = "combined results+discussion -> results"
            elif label == "DROP":
                note = "may contain result tables" if RESULTS_BEARING_DROP.search(norm_title(title)) else ""
            else:  # UNMATCHED <sec>: keep on the answer side, never context
                body_md = render(child)
                if body_md or title != "(untitled)":
                    ans_parts["unclassified"].append(
                        f"## {title}\n\n{body_md}" if title != "(untitled)" else body_md)
                note = ">>> REVIEW BY HAND (kept in answers.unclassified)"
            res.log.append((label, title, n_p, f"[{how}] {note}".strip() if label != "UNMATCHED" else note))

    # Flat "Communication" layouts: the article opens with untitled paragraphs and only later has
    # real sections. Those leading paragraphs are the introduction -- but ONLY when a Results or
    # Discussion section exists further down. Without one, the whole body is a single narrative
    # that contains the findings, and nothing may be promoted into context.
    if lead_paras and not ctx_parts["introduction"] and (ans_parts["results"] or ans_parts["discussion"]):
        taken = [ans_parts["unclassified"][i] for i, _ in lead_paras]
        md, removed = redact_claims("\n\n".join(taken), "introduction")
        ctx_parts["introduction"].append(md)
        res.redactions.extend(("(lead paragraphs)", s) for s in removed)
        for i, _ in reversed(lead_paras):
            ans_parts["unclassified"].pop(i)
        for _, li in lead_paras:
            res.log[li] = ("CONTEXT", "(lead paragraphs before first section)", res.log[li][2],
                           "[position] treated as introduction: a Results/Discussion section follows")

    back = root.find("back")
    if back is not None:
        for child in back:
            if not isinstance(child.tag, str):
                continue
            tag = etree.QName(child).localname
            title_el = child.find("title")
            name = text_of(title_el) if title_el is not None else f"<{tag}>"
            res.log.append(("DROP", f"Back: {name}", len(child.findall(".//p")),
                            "may contain result tables" if tag in ("app-group", "app", "supplementary-material") else ""))
    # floating supplementary-material / figures outside body
    for fg in root.findall("floats-group"):
        res.log.append(("DROP", "Floats group", len(fg.findall(".//p")), "figures/tables outside body"))

    res.context = {k: "\n\n".join(v) for k, v in ctx_parts.items()}
    res.answers = {k: "\n\n".join(v) for k, v in ans_parts.items()}
    return res
