"""Generate the README diagrams as standalone SVG files (no dependencies).

    python docs/diagrams.py
"""

from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent

INK, MUTED, LINE = "#1f2937", "#6b7280", "#9ca3af"
PALETTE = {
    "llm": ("#f0f9ff", "#0284c7"),
    "rag": ("#ecfdf5", "#059669"),
    "robot": ("#fff7ed", "#ea580c"),
    "ctx": ("#f5f3ff", "#7c3aed"),
    "io": ("#f9fafb", "#6b7280"),
    "warn": ("#fef2f2", "#dc2626"),
}
FONT = "font-family='Inter, Segoe UI, Helvetica, Arial, sans-serif'"
MONO = "font-family='JetBrains Mono, Consolas, Menlo, monospace'"


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.parts = w, h, []
        self.parts.append(f"<rect width='{w}' height='{h}' rx='14' fill='#ffffff'/>")
        self.text(24, 36, title, size=18, weight=700)

    def text(self, x, y, s, size=13, color=INK, weight=400, anchor="start", mono=False):
        self.parts.append(
            f"<text x='{x}' y='{y}' {MONO if mono else FONT} font-size='{size}' font-weight='{weight}' "
            f"fill='{color}' text-anchor='{anchor}'>{escape(s)}</text>")

    def box(self, x, y, w, h, title, lines=(), kind="io", mono_lines=False, dashed=False):
        fill, stroke = PALETTE[kind]
        dash = " stroke-dasharray='6 4'" if dashed else ""
        self.parts.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='10' fill='{fill}' "
                          f"stroke='{stroke}' stroke-width='1.6'{dash}/>")
        self.parts.append(f"<rect x='{x}' y='{y}' width='6' height='{h}' rx='3' fill='{stroke}'/>")
        self.text(x + 18, y + 24, title, size=14, weight=700)
        for i, line in enumerate(lines):
            self.text(x + 18, y + 45 + i * 18, line, size=12, color=MUTED, mono=mono_lines)

    def legend(self, x, y, items, title="Colour key:"):
        """Colour key: one swatch (same fill + edge as the boxes) per meaning; kind 'dashed' = optional."""
        self.text(x, y + 4, title, size=12, weight=700)
        x += 8 * len(title) + 8
        x_start = x
        for kind, label in items:
            if x + 26 + 6.6 * len(label) > self.w - 16:   # wrap instead of running off the edge
                x, y = x_start, y + 26
            if kind == "dashed":
                self.parts.append(f"<rect x='{x}' y='{y - 9}' width='18' height='16' rx='4' fill='#ffffff' "
                                  f"stroke='{MUTED}' stroke-width='1.6' stroke-dasharray='4 3'/>")
            else:
                fill, stroke = PALETTE[kind]
                self.parts.append(f"<rect x='{x}' y='{y - 9}' width='18' height='16' rx='4' fill='{fill}' "
                                  f"stroke='{stroke}' stroke-width='1.6'/>")
                self.parts.append(f"<rect x='{x}' y='{y - 9}' width='5' height='16' rx='2' fill='{stroke}'/>")
            self.text(x + 26, y + 4, label, size=12)
            x += 26 + 6.6 * len(label) + 22

    def arrow(self, pts, label=None, color=LINE, lx=None, ly=None, both=False, dashed=False):
        d = "M " + " L ".join(f"{x} {y}" for x, y in pts)
        dash = " stroke-dasharray='5 4'" if dashed else ""
        start = " marker-start='url(#ah)'" if both else ""
        self.parts.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='1.8'{dash}"
                          f" marker-end='url(#ah)'{start}/>")
        if label:
            if lx is None:
                (x1, y1), (x2, y2) = pts[len(pts) // 2 - 1], pts[len(pts) // 2]
                lx, ly = (x1 + x2) / 2, (y1 + y2) / 2
            width = 7 * len(label) + 12
            self.parts.append(f"<rect x='{lx - width / 2}' y='{ly - 11}' width='{width}' height='20' rx='5' "
                              f"fill='#ffffff' stroke='#e5e7eb'/>")
            self.text(lx, ly + 4, label, size=11, color=INK, anchor="middle", mono=True)

    def save(self, name):
        defs = ("<defs><marker id='ah' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' "
                f"orient='auto-start-reverse'><path d='M0 0 L10 5 L0 10 z' fill='{LINE}'/></marker></defs>")
        svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{self.w}' height='{self.h}' "
               f"viewBox='0 0 {self.w} {self.h}'>{defs}{''.join(self.parts)}</svg>\n")
        (OUT / name).write_text(svg, encoding="utf-8")
        print("wrote", OUT / name)


def architecture():
    s = Svg(1040, 872, "System architecture")
    # context layer
    s.box(300, 60, 320, 104, "Context builder  (context.py)",
          ["persona + embodiment", "pinned facts + tool protocol", "-> system instruction"], "ctx")
    s.box(700, 60, 300, 104, "Fact extraction  (facts.py)",
          ["offline, on document upload", "LLM proposes -> human approves", "conflicts held back"], "ctx", dashed=True)
    s.arrow([(700, 112), (622, 112)], "pinned facts", lx=661, ly=92)
    # I/O
    s.box(30, 210, 200, 64, "Microphone", ["mono, any device"], "io")
    s.box(30, 300, 200, 64, "Speaker", ["mono, any device"], "io")
    s.box(30, 390, 200, 64, "Head camera", ["optional"], "io", dashed=True)
    # agent
    s.box(300, 210, 320, 220, "Realtime session  (providers/)",
          ["uplink: mic -> realtime audio", "downlink: audio, transcripts, tool calls",
           "tools run as asyncio tasks", "barge-in: flush speaker + stop motion",
           "inactivity reset per visitor", "resume after drops (if supported)",
           "one adapter per provider"], "llm")
    s.arrow([(460, 166), (460, 208)], "system instruction", lx=460, ly=187)
    s.arrow([(232, 242), (298, 242)], "PCM16", lx=265, ly=226)
    s.arrow([(298, 332), (232, 332)], "PCM16", lx=265, ly=316)
    s.arrow([(232, 422), (298, 422)], "JPEG", lx=265, ly=406)
    # model
    s.box(720, 210, 280, 220, "LLM provider  (your API key)",
          ["gemini-live  (example default)", "openai-realtime", "openai-compatible (text):",
           "  OpenAI, Gemini, Groq, OpenRouter,", "  Ollama, vLLM ...", "",
           "server VAD, function calling"], "llm")
    s.arrow([(622, 280), (718, 280)], "audio + text", lx=670, ly=264)
    s.arrow([(718, 360), (622, 360)], "audio, tool_call", lx=670, ly=344)
    s.text(670, 400, "WebSocket", size=11, color=MUTED, anchor="middle")
    # tools
    s.box(300, 480, 320, 100, "ToolRouter  (tools.py)",
          ["JSON Schema tools, one adapter per provider", "blocking: search_knowledge, log_unanswered, look",
           "non-blocking: greet, express, crouch, photo_mode"],
          "llm")
    s.arrow([(420, 432), (420, 478)], "tool call", lx=380, ly=455)
    s.arrow([(500, 478), (500, 432)], "tool result", lx=545, ly=455)
    # bottom row
    s.box(30, 630, 290, 100, "HybridRetriever  (retrieval/)",
          ["TF-IDF + sentence embeddings", "RRF fusion + exact-title boost", "redaction before the model"], "rag")
    s.box(370, 630, 290, 100, "HumanoidInterface  (robot/)",
          ["gesture(name) / set_posture()", "set_speaking(bool) / stop_motion()", "hold_still() / capture_image()"],
          "robot")
    s.box(710, 630, 290, 100, "Event log  (runtime/)",
          ["searches and what they returned", "unanswered questions", "no personal data"], "io")
    s.arrow([(360, 582), (360, 604), (175, 604), (175, 628)], "search_knowledge", lx=250, ly=604)
    s.arrow([(500, 582), (500, 628)], "gestures", lx=500, ly=606)
    s.arrow([(600, 582), (600, 604), (855, 604), (855, 628)], "search / unanswered", lx=760, ly=604)
    s.arrow([(622, 420), (680, 420), (680, 680), (662, 680)], None, dashed=True)
    s.text(688, 520, "speaking state,", size=11, color=MUTED)
    s.text(688, 535, "barge-in stop", size=11, color=MUTED)
    # beneath
    s.box(30, 750 - 6, 290, 40, "knowledge/*.md", [], "rag", dashed=True)
    s.box(370, 750 - 6, 290, 40, "motion service | simulator | logger", [], "robot", dashed=True)
    s.arrow([(175, 742), (175, 732)])
    s.arrow([(515, 732), (515, 742)])
    s.legend(30, 822, [("ctx", "instructions"), ("io", "audio / camera / log"), ("llm", "model session + tools"),
                       ("rag", "documents + retrieval"), ("robot", "robot body"), ("dashed", "optional / offline")])
    s.save("architecture.svg")


def rag_pipeline():
    s = Svg(1040, 510, "Retrieval pipeline - from documents to the tool result")
    y = 70
    steps = [
        ("Markdown docs", ["re-read on every", "query (live edits)"], "io"),
        ("Chunking", ["one chunk per ## section", "long ones split ~180 w", "heading on every piece"], "rag"),
        ("Redaction", ["price figures removed", "sources untouched"], "warn"),
        ("Normalise", ["lowercase", "strip accents", "keep single digits"], "rag"),
    ]
    x = 30
    for i, (t, lines, kind) in enumerate(steps):
        s.box(x, y, 220, 110, t, lines, kind)
        if i < len(steps) - 1:
            s.arrow([(x + 222, y + 55), (x + 258, y + 55)])
        x += 258
    # two scorers
    s.box(150, 250, 280, 100, "Lexical: TF-IDF cosine", ["exact names, codes, rare terms", "no model, always available"],
          "rag")
    s.box(500, 250, 300, 100, "Dense: sentence embeddings", ["multilingual MiniLM-L12", "paraphrases, no shared words",
                                                               "corpus vectors cached by hash"], "rag")
    s.arrow([(912, 182), (912, 215), (290, 215), (290, 248)])
    s.arrow([(650, 215), (650, 248)])
    s.box(860, 250, 160, 100, "Fallback", ["no model ->", "TF-IDF only"], "io", dashed=True)
    s.arrow([(802, 300), (858, 300)])
    # fusion
    s.box(150, 380, 300, 74, "Reciprocal Rank Fusion", ["score = sum 1 / (k + rank),  k = 10"], "rag",
          mono_lines=True)
    s.arrow([(290, 352), (290, 378)])
    s.arrow([(650, 352), (650, 366), (420, 366), (420, 378)])
    s.box(500, 380, 220, 74, "Exact-title boost", ["title fully in query -> top"], "rag")
    s.arrow([(452, 417), (498, 417)])
    s.box(770, 380, 250, 74, "Tool result", ["top-k = 8 chunks, <= 6000 chars", "plain text to the model"], "llm")
    s.arrow([(722, 417), (768, 417)])
    s.legend(30, 488, [("io", "source files"), ("rag", "retrieval step"), ("warn", "data removed before the model"),
                       ("llm", "what the model gets"), ("dashed", "fallback")])
    s.save("rag_pipeline.svg")


def context_budget():
    s = Svg(1040, 300, "What enters the model - and what does not")
    s.box(30, 60, 310, 180, "Always in context", [
        "Persona (template + profile fields)", "Embodiment: what the body can do",
        "Pinned facts (human-approved)", "Tool protocol: when to call what",
        "Rolling conversation (audio +", "  transcripts, sliding window)"], "ctx")
    s.box(365, 60, 310, 180, "On demand, via tools", [
        "Document chunks  <- search_knowledge", "Camera still  <- look",
        "Web results  <- Google Search (opt.)", "", "Only when the model asks,",
        "bounded in size, then forgotten", "as the window slides."], "rag")
    s.box(700, 60, 310, 180, "Never sent to the model", [
        "Full documents", "Price figures (when redaction is on)",
        "Previous visitor's conversation", "Continuous video (stills only on look)",
        "Joint-level data: the model only", "  names gestures"], "warn")
    s.legend(30, 276, [("ctx", "always in the model's context"), ("rag", "only when the model asks"),
                       ("warn", "never sent")])
    s.save("context_budget.svg")


def turn_sequence():
    lanes = [("Visitor", 70), ("Microphone/Speaker", 220), ("Realtime session", 390), ("LLM provider", 680),
             ("HybridRetriever", 850), ("Humanoid", 980)]
    s = Svg(1040, 670, "One conversational turn")
    for name, x in lanes:
        s.text(x, 70, name, size=13, weight=700, anchor="middle")
        s.parts.append(f"<line x1='{x}' y1='82' x2='{x}' y2='600' stroke='#e5e7eb' stroke-width='2'/>")
    L = dict(lanes)
    msgs = [
        ("Visitor", "Microphone/Speaker", "\"Hi! Which planet has the most moons?\"", 110),
        ("Microphone/Speaker", "Realtime session", "PCM16 16 kHz chunks", 145),
        ("Realtime session", "LLM provider", "realtime audio", 180),
        ("LLM provider", "LLM provider", "VAD: 600 ms silence -> end of turn", 215),
        ("LLM provider", "Realtime session", "greet()  [NON_BLOCKING]", 255),
        ("Realtime session", "Humanoid", "gesture('greet')", 290),
        ("LLM provider", "Realtime session", "search_knowledge('most moons')  [BLOCKING]", 330),
        ("Realtime session", "HybridRetriever", "search_text(query, k=8)  (thread)", 365),
        ("HybridRetriever", "Realtime session", "Saturn ... 274 moons ...", 400),
        ("Realtime session", "LLM provider", "tool result", 435),
        ("LLM provider", "Realtime session", "audio 24 kHz + transcript", 475),
        ("Realtime session", "Humanoid", "set_speaking(True)", 510),
        ("Realtime session", "Microphone/Speaker", "PCM16 -> speaker", 545),
        ("Microphone/Speaker", "Visitor", "\"Saturn - 274 known moons!\"", 580),
    ]
    for a, b, label, y in msgs:
        x1, x2 = L[a], L[b]
        if x1 == x2:
            s.parts.append(f"<rect x='{x1 - 6}' y='{y - 14}' width='12' height='26' rx='3' fill='#2563eb'/>")
            s.text(x1 - 14, y + 4, label, size=11, color=MUTED, anchor="end", mono=True)
            continue
        off = 4 if x2 > x1 else -4
        s.arrow([(x1 + off, y), (x2 - off, y)], None, color="#2563eb" if "LLM" in (a + b) else LINE)
        width = 6.7 * len(label) + 10
        s.parts.append(f"<rect x='{(x1 + x2) / 2 - width / 2}' y='{y - 20}' width='{width}' height='16' "
                       f"fill='#ffffff' opacity='0.92'/>")
        s.text((x1 + x2) / 2, y - 7, label, size=11, anchor="middle", mono=True)
    s.parts.append("<rect x='30' y='612' width='980' height='40' rx='8' fill='#fef2f2' stroke='#dc2626'/>")
    s.text(46, 637, "Barge-in: if the visitor speaks over the answer, the server sends 'interrupted' -> the agent "
           "flushes the speaker queue and calls stop_motion(): the robot goes quiet and still.", size=12, color=INK)
    s.save("turn_sequence.svg")


def session_lifecycle():
    s = Svg(1040, 380, "Session lifecycle")
    s.box(30, 140, 170, 80, "Connect", ["new context", "flush speaker"], "llm")
    s.box(290, 140, 200, 80, "Conversation", ["turns, tools, gestures"], "llm")
    s.box(600, 60, 200, 80, "Resume", ["same context via", "resumption handle"], "io")
    s.box(600, 220, 200, 80, "Reset", ["inactivity > 45 s", "next visitor = blank"], "ctx")
    s.box(860, 60, 160, 80, "Abort", ["> 5 failed retries", "or config error"], "warn")
    s.arrow([(202, 180), (288, 180)])
    s.arrow([(492, 160), (598, 90)], "GoAway / 1006, 1011", lx=520, ly=112)
    s.arrow([(598, 115), (492, 180)])
    s.arrow([(492, 205), (598, 255)], "idle", lx=545, ly=220)
    s.arrow([(600, 290), (115, 290), (115, 222)], "blank session for the next visitor", lx=340, ly=290)
    s.arrow([(802, 100), (858, 100)])
    s.text(830, 160, "backoff 1, 2, 4, 8 s", size=11, color=MUTED, anchor="middle")
    s.legend(30, 352, [("llm", "connected"), ("io", "reconnecting"), ("ctx", "cleared for a new visitor"),
                       ("warn", "stopped")])
    s.save("session_lifecycle.svg")


def rag_context_flow():
    s = Svg(1040, 650, "How retrieval and context reach the model in one turn")
    # left: what the model holds
    s.text(30, 70, "MODEL CONTEXT (provider session)", size=12, color=MUTED, weight=700)
    rows = [
        ("System instruction", "persona + body + pinned facts + tool protocol  ~400 tok", "ctx", 0),
        ("Tool declarations", "8 tools as JSON Schema  ~500 tok", "ctx", 0),
        ("Conversation so far", "earlier turns (audio/transcripts), sliding window", "io", 0),
        ("Visitor: \"And how long is a day there?\"", "new user turn", "io", 0),
        ("Model -> search_knowledge(\"Saturn day length\")", "query rewritten with the subject", "llm", 0),
        ("Tool result: 8 chunks, <= 6000 chars", "## Saturn ... A day on Saturn lasts about 10.7 hours ...", "rag", 0),
        ("Model answer (spoken)", "\"A day on Saturn lasts about ten point seven hours.\"", "llm", 0),
    ]
    y = 84
    for title, sub, kind, _ in rows:
        s.box(30, y, 470, 62, title, [sub], kind)
        y += 72
    # right: retriever steps
    s.text(560, 70, "INSIDE search_knowledge (local CPU, median 32 ms)", size=12, color=MUTED, weight=700)
    steps = [
        ("1. Load + chunk", "knowledge/*.md, one chunk per ## section"),
        ("2. Redact", "price figures -> 'a price (ask a specialist)'"),
        ("3. Score every chunk twice", "TF-IDF cosine  |  MiniLM cosine (cached)"),
        ("4. Fuse by rank (RRF, k = 10)", "Saturn: #1 lexical + #1 dense -> #1"),
        ("5. Exact-title boost", "title fully named in the query -> top"),
        ("6. Top 8, cap 6000 chars", "plain text, one block per chunk"),
    ]
    y = 84
    for title, sub in steps:
        s.box(560, y, 450, 62, title, [sub], "rag")
        y += 72
    s.arrow([(502, 400), (530, 400), (530, 115), (558, 115)], "query", lx=530, ly=260)
    s.arrow([(785, 518), (785, 545), (530, 545), (530, 484), (502, 484)], "chunks", lx=640, ly=545)
    s.legend(30, 618, [("ctx", "fixed instructions"), ("io", "conversation"), ("llm", "generated by the model"),
                       ("rag", "retrieval / documents")])
    s.save("rag_context_flow.svg")


if __name__ == "__main__":
    architecture()
    rag_pipeline()
    context_budget()
    turn_sequence()
    session_lifecycle()
    rag_context_flow()
