# Grounded Real-Time Voice Agent for Humanoid Robots

A speech-to-speech conversational agent that lets a humanoid robot hold a natural,
interruptible spoken conversation while answering **only from its own knowledge base**.
It streams microphone audio to a real-time LLM — **bring your own API key**: Gemini Live
is the example default, OpenAI Realtime and any OpenAI-compatible endpoint plug in the
same way — retrieves
facts on demand with a **hybrid lexical + semantic RAG**, and turns the model's tool
calls into a small, hardware-agnostic set of **robot outputs** — gestures, posture,
speaking state and stop.

The core idea is a strict separation of *what the model always knows*, *what it may look
up*, and *what it never sees*. A short, human-approved context lives in the system
instruction; documents are retrieved through a blocking tool call so the model cannot
start talking before the facts arrive; and body actions are non-blocking, so a wave never
adds latency to the answer. The robot side is a six-method interface: any humanoid, a
physics simulator or a plain logger can sit behind it.

The component was extracted from a voice assistant deployed on a humanoid robot at
public events, and generalised so the conversation, the retrieval and the body can be
developed and tested independently.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Gemini Live API](https://img.shields.io/badge/Gemini-Live_API-4285F4?logo=googlegemini&logoColor=white)
![OpenAI compatible](https://img.shields.io/badge/OpenAI--compatible-any_endpoint-412991)
![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-MiniLM-FF6F00)
![MuJoCo](https://img.shields.io/badge/MuJoCo-Simulation-0B5FFF)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)

---

## Demo

**Conversational gestures driven by agent outputs — simulated humanoids (MuJoCo)**

| Unitree G1 model | Apptronik Apollo model |
|---|---|
| ![Simulated G1 humanoid performing conversational gestures](docs/media/g1_gesture_demo.gif) | ![Simulated Apollo humanoid performing conversational gestures](docs/media/apptronik_apollo_gesture_demo.gif) |

*Each label in the corner is the agent output that triggered the motion
(`tool_call: greet()`, `speaking…`, `handshake()`, …). Full-quality videos:
[G1](docs/media/g1_gesture_demo.mp4) · [Apollo](docs/media/apptronik_apollo_gesture_demo.mp4).
Kinematic playback of models from MuJoCo Menagerie, rendered with [`examples/mujoco_gesture_demo`](examples/mujoco_gesture_demo). The agent is robot-agnostic: these are two different bodies behind the same interface.*

|  | |
|---|---|
| **Task** | Spoken Q&A for visitors at a venue, grounded in the venue's documents, with body language |
| **Input** | Microphone, 16 kHz mono PCM16 (optional: head-camera stills) |
| **Output** | Speech, 24 kHz mono PCM16 + robot actions (`gesture`, `set_posture`, `set_speaking`, `stop_motion`, `hold_still`) |
| **LLM** | Any provider with an API key: Gemini Live (default example), OpenAI Realtime, or any OpenAI-compatible endpoint in text mode |
| **Retrieval** | TF-IDF ⊕ multilingual MiniLM embeddings, Reciprocal Rank Fusion, exact-title boost |
| **Turn taking** | Server VAD (600 ms end-of-turn silence), barge-in with immediate speaker flush |
| **Sample knowledge** | Solar System facts (NASA, public domain) + a fictional planetarium |

---

## How it works

![System architecture](docs/architecture.svg)

Audio flows in one long-lived process: the microphone and speaker tasks live for the
whole run, while the **conversation** (the LLM session) is created per visitor and, where
the provider supports it, resumed transparently if the connection drops. The model never touches motors — it only
names actions, and the `HumanoidInterface` decides how to perform them.

### Modules

| Module | Role | Consumes | Produces |
|---|---|---|---|
| **`providers/`** — `RealtimeSession` + adapters | One adapter per LLM provider. The shared base owns audio queues, barge-in, inactivity reset and reconnect; each adapter only translates tools and events to its provider's wire format. | Mic PCM16, system instruction, `ToolSpec` list | Speaker PCM16, `set_speaking`, `stop_motion`, transcripts |
| **`context.py`** | Assembles the system instruction from four layers: persona, embodiment, pinned facts, tool protocol. | Profile JSON | System instruction text |
| **`facts.py`** | Offline: proposes pinned facts from a new document with structured JSON output; a human approves; conflicts with published facts are held back. | Document text | Candidate facts, `(publish, conflicts)` |
| **`tools.py`** — `ToolSpec`, `ToolRouter` | Declares tools once as JSON Schema (blocking vs non-blocking) and routes each call to retrieval, the robot or the event log. | Tool name + arguments | Tool result text |
| **`retrieval/`** — `HybridRetriever` | Chunks Markdown by section, scores every chunk lexically and semantically, fuses with RRF, boosts exact titles, redacts. | Query, `knowledge/*.md` | ≤ 6000 chars of plain text |
| **`robot/`** — `HumanoidInterface` | The robot contract. `LoggingHumanoid` (no hardware) and `HttpGestureHumanoid` (local motion service) included. | Action names | Gestures, posture, speaking state |

### Robot outputs (the humanoid contract)

The agent emits only these; implement them for your robot or simulator.

| Output | When the agent emits it | Robot-side expectation |
|---|---|---|
| `play audio` (PCM16, 24 kHz, mono) | While the model speaks | Low-latency playback; must be flushable |
| `stop_audio` / speaker flush | User barge-in (`interrupted`) | Silence within a few hundred ms |
| `set_speaking(True/False)` | First audio chunk of a turn / turn complete or interrupted | Talking body language (beat gestures, LEDs) |
| `gesture(name)` | Tool calls `greet`, `express` | One-shot gesture from a fixed vocabulary: `greet, handshake, thanks, invite, point, high_five, think, farewell` |
| `set_posture("crouch"/"stand")` | Tool calls `crouch`, `stand_up` | Safe whole-body transition, or a polite refusal string |
| `hold_still()` | Tool call `photo_mode` | Freeze, relax arms; only an operator resumes |
| `stop_motion()` | Barge-in and shutdown | Abort current gesture, return to idle pose |
| `capture_image()` → JPEG | Tool call `look` | One still from the head camera |

Every method returns immediately; motion runs in its own control loop. Keeping the
real-time controller in a **separate process** means a slow LLM response or a Python
garbage-collection pause can never stall the arms.

### One conversational turn

![Sequence of one turn](docs/turn_sequence.svg)

The greeting gesture and the knowledge search are both requested in the same model turn,
but they behave differently: `greet` is **NON_BLOCKING** (the wave happens while the model
keeps going), `search_knowledge` is **BLOCKING** (the model waits for the chunks before
saying anything about moons).

### What enters the model — and what does not

![Context budget](docs/context_budget.svg)

| Layer | Where it lives | Why |
|---|---|---|
| Persona | System instruction | Voice, tone, venue; `{placeholders}` filled from the profile, so editing a field updates the prompt without rewriting it |
| Embodiment | System instruction | The model must know what its body can and cannot do, or it promises actions it has no tool for |
| Pinned facts | System instruction | A handful of facts needed in almost every conversation (hours, location, safety) — quoted without a tool call |
| Tool protocol | System instruction | Fixed rules for *when* to call each tool; without them a model with tools still answers from general knowledge |
| Documents | Retrieved per question | Per-turn cost stays flat as the knowledge base grows; the context window stays free for the conversation |
| Prices / sensitive figures | Redacted before indexing | A figure the model never sees is a figure it cannot repeat — more reliable than asking it not to |
| Previous visitor | Dropped | Each visitor starts a blank session after 45 s of inactivity |

### Session lifecycle

![Session lifecycle](docs/session_lifecycle.svg)

---

## LLM providers and API keys

Context assembly, retrieval, tools and robot outputs are provider-independent. A provider
adapter only translates the tool list and the session events; switching provider is a
configuration change.

| `VOICE_AGENT_PROVIDER` | Mode | Transport | Key read from | Blocking tools | Resume after drop |
|---|---|---|---|---|---|
| **`gemini-live`** (default example) | Speech ⇄ speech | `google-genai` WebSocket | `VOICE_AGENT_API_KEY` or `GOOGLE_API_KEY` | Native (`behavior`) | Yes (resumption handle) |
| `openai-realtime` *(experimental)* | Speech ⇄ speech | WebSocket, JSON events | `VOICE_AGENT_API_KEY` or `OPENAI_API_KEY` | Implicit (a response that calls a tool waits for its output) | No (new conversation) |
| `openai-compatible` | Text | HTTP Chat Completions | `VOICE_AGENT_API_KEY` (optional for local servers) | Implicit | n/a |

`openai-compatible` covers any service that speaks the Chat Completions format — OpenAI,
**Gemini** (`https://generativelanguage.googleapis.com/v1beta/openai/`), Groq, OpenRouter,
Mistral, Together, or a local Ollama / vLLM / llama.cpp server. It runs the exact same
system instruction, tools and retriever, which makes it the quickest way to inspect the RAG
behaviour before connecting a microphone, and the building block for a cascaded
STT → LLM → TTS deployment.

```bash
# .env
VOICE_AGENT_PROVIDER=gemini-live
VOICE_AGENT_API_KEY=<your key>
# optional: VOICE_AGENT_MODEL=..., VOICE_AGENT_BASE_URL=...
```

**Adding a provider** means writing one adapter (`voice_agent/providers/<name>.py`) that:

1. translates `ToolSpec` (name, description, JSON Schema, blocking flag) to the provider's tool format;
2. implements `converse(resume)` — open a session with the system instruction, push
   `self.mic` chunks up, call `self.play(pcm)` for audio down, `self.on_interrupted()` on
   barge-in, `self.turn_done()` at the end of a turn;
3. sends each tool call to `ToolRouter.handle(name, args)` (via `self.spawn`, so retrieval
   never blocks the receive loop) and returns the result;

and registering it in `voice_agent/providers/__init__.py`.

---

## How retrieval and context reach the model

![How retrieval and context reach the model in one turn](docs/rag_context_flow.svg)

This is a **tool-calling RAG**: the model decides *when* to search and *what* to search
for. Nothing from the documents is in the prompt until the model asks. The steps below
are taken from a real run (`--text --trace --redact-prices`, full log in
[`docs/trace_example.md`](docs/trace_example.md)).

**1 · Once per session: the system instruction.** Assembled by `context.py` from the
profile; ~1,550 characters (≈ 400 tokens) for the sample venue:

```text
You are Nova, a friendly guide at the Planetarium Hall. [...persona...]

YOUR BODY: you are a humanoid robot. [...what it can and cannot do...]

PINNED FACTS (use these exact values, never contradict them):
- show_times: Planetarium shows start every hour on the hour, from 10:00 to 17:00. (source: venue_info.md)
- restrooms: Restrooms are next to the main entrance, on the left. (source: venue_info.md)

TOOL PROTOCOL (always follow it):
- On a greeting, call 'greet' immediately, before answering with words.
- If you are asked something specific that is not in PINNED FACTS, call 'search_knowledge'
  before answering. [...]
- SPEECH FORMAT: everything you write is spoken aloud. [...]
```

**2 · Once per session: the tool declarations** (≈ 1,900 characters for all eight). The
argument description is part of the retrieval design — it asks the model to resolve
references before searching:

```json
{"name": "search_knowledge",
 "description": "Search the venue's documents for specific information. Use it before answering any factual question that is not in PINNED FACTS.",
 "parameters": {"type": "object", "required": ["query"], "properties": {
   "query": {"type": "string", "description": "A short, self-contained search query (resolve 'it'/'that' to the actual subject)."}}}}
```

**3 · Per question: the model writes the query.** After talking about Saturn, the visitor
asks *"And how long is a day there?"*. The model calls
`search_knowledge({"query": "Saturn day length"})` — the follow-up is resolved by the LLM
itself, so the retriever never sees the ambiguous "there".

**4 · Per question: local retrieval** (median 32 ms on CPU, no network). Saturn is #1 in
both the lexical and the dense ranking, and therefore #1 after fusion:

```text
[rag] query: 'Saturn day length'
[rag]   1. hybrid-rrf score=0.1818  planets.md :: Saturn
[rag]   2. hybrid-rrf score=0.1538  planets.md :: Mercury
[rag]   3. hybrid-rrf score=0.1500  planets.md :: Mars
       ... 8 chunks, 2,555 characters returned to the model
```

**5 · Per question: what the model receives.** Plain text, one block per chunk, top 8,
capped at 6,000 characters. Redaction has already run, so a price never reaches it — this
is the start of the block returned for *"How much is a ticket?"*:

```text
## Tickets
General admission: a price (ask a specialist). Children under 6 enter free. The planetarium show is included with admission.

## The Kuiper Belt
The Kuiper Belt is a donut-shaped region of icy bodies beyond the orbit of Neptune. [...]
```

**6 · The answer.** *"A day on Saturn lasts about 10.7 hours."* With the price question,
the model answered that a specialist at the counter can give the price — it never saw the figure.

**What stays in context afterwards**

| Item | Realtime providers | Text mode |
|---|---|---|
| System instruction + tools | Whole session | Every request |
| Visitor / assistant turns | Session context, sliding-window compression | `history` (question + answer text) |
| Tool results (chunks) | Remain in the session until the window slides | **Not** kept: only the answer is stored, so old chunks never crowd the next search |
| Everything | Dropped after 45 s of silence → blank session for the next visitor | `/reset` |

**Why a tool and not "retrieve on every turn"?** Greetings, thanks and small talk never
pay for a search; the model rewrites follow-ups into self-contained queries; and per-turn
cost stays flat as the knowledge base grows. The price is one model round-trip before a
factual answer — which is why `search_knowledge` is *blocking*: without that flag, a
real-time model starts speaking before the chunks arrive and fills the gap by guessing.

---

## Retrieval pipeline

![Retrieval pipeline](docs/rag_pipeline.svg)

- **Structure-aware chunking.** One chunk per `##` section; sections above 220 words are
  split by paragraphs into ~180-word pieces and **the heading is repeated on every piece**,
  so no fragment loses track of what it describes. Fragments under 20 words are merged into
  a neighbour: a tiny "name + category" chunk otherwise wins TF-IDF against the long chunk
  that actually holds the answer, purely because it has fewer words.
- **Two scorers over the whole corpus.** TF-IDF cosine catches exact names, codes and rare
  terms ("Tombaugh Regio", "JWST"); sentence embeddings catch paraphrases that share no
  words with the document ("the world that spins lying down" → Uranus). Text is lowercased
  and accent-stripped before tokenising, and single digits are kept ("Voyager 1" vs
  "Voyager 2").
- **Reciprocal Rank Fusion.** The two score distributions live on different scales, so
  they are fused by **rank**, not by value: `score = Σ 1 / (k + rank)`. `k = 10` instead of
  the textbook 60: with 60, a family of many near-identical chunks (e.g. dozens of spare
  parts of one product) outranked the single best chunk of either method.
- **Exact-title boost.** If a section title is fully contained in the question it goes to
  the top. Neither scorer can tell *the product* from *a part of the product* when they
  share vocabulary; a title named in full is a strong, model-free signal.
- **Cached, fault-tolerant embeddings.** Corpus vectors are computed once and cached on
  disk, keyed by a hash of the chunk texts, so a live conversation never waits for
  re-indexing. If the embedding model is missing, the retriever degrades to TF-IDF instead
  of failing the tool.
- **Bounded tool result.** Top-8 chunks, capped at 6000 characters, returned as plain
  text. The search runs in a worker thread (`asyncio.to_thread`) so audio I/O never stalls.

---

## Technical approach

- **Speech-to-speech model instead of an STT → LLM → TTS chain** (Gemini Live, OpenAI Realtime). A single streaming session
  receives speech and returns speech, which removes two network hops and two model
  latencies, keeps prosody, and makes barge-in a server event instead of three pipelines to
  cancel. Input and output **transcriptions** are still requested — not for the model, but
  for auditing why it did or did not call a tool.

- **Blocking vs non-blocking tools.** Every `ToolSpec` carries a blocking flag; on Gemini
  Live it becomes the function's `behavior`.
  Retrieval is `BLOCKING`, otherwise the model begins answering before the chunks arrive
  and fills the gap with plausible inventions. Body actions are `NON_BLOCKING` with
  `WHEN_IDLE` scheduling. `SILENT` scheduling looked attractive for gestures but, when the
  model answers a greeting *only* with the gesture call, the turn ends with no speech.

- **Turn taking and barge-in.** Server-side VAD closes the user's turn after 600 ms of
  silence (500–800 ms is the useful range; shorter cuts people mid-sentence, longer feels
  sluggish). When the visitor talks over the robot the server sends `interrupted`; the agent
  flushes the speaker queue *and* calls `stop_motion()`, so the robot goes quiet and still
  together.

- **Session continuity (Gemini Live).** Sliding-window context compression removes the fixed duration
  limit of audio sessions; `GoAway` and transient close codes (1006, 1011, …) trigger a
  reconnect with the last **resumption handle**, keeping the conversation. Configuration
  errors (1007/1008) are not retried. Consecutive failures back off 1–8 s and abort after
  five.

- **One visitor, one context.** A watchdog closes the session after 45 s without speech in
  either direction, so the next person starts blank; sessions that were never used are not
  recycled, which avoids reconnecting forever to an empty room.

- **Human-in-the-loop pinned facts.** When a document is added, a text model proposes at
  most 5–8 facts with the exact quote they came from. A person approves them; new topics are
  published, contradictory values for an existing topic are held for review instead of
  silently overwriting.

- **Tools never block the receive loop.** Each tool call runs as its own `asyncio` task;
  otherwise a 300 ms retrieval would freeze incoming audio — and with non-blocking tools the
  model is still talking while the tool runs.

---

## Installation

```bash
git clone <your-repo-url> grounded-voice-agent
cd grounded-voice-agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pyaudio needs portaudio (apt install portaudio19-dev)
cp .env.example .env                     # choose a provider and add its API key
```

The embedding model (`paraphrase-multilingual-MiniLM-L12-v2`, ~470 MB) downloads on first
use. Without `sentence-transformers` the retriever runs in TF-IDF mode.

---

## Usage

```bash
# Inspect the assembled system instruction (no API key needed)
python main.py --profile examples/profile.json --print-prompt

# Voice with your laptop mic/speaker; robot outputs are printed (.env is loaded automatically)
python main.py                                   # VOICE_AGENT_PROVIDER, default gemini-live
python main.py --provider openai-realtime

# Text console with any OpenAI-compatible endpoint, showing retrieval and tool calls
python main.py --text --trace
VOICE_AGENT_BASE_URL=http://localhost:11434/v1 VOICE_AGENT_MODEL=qwen3:8b python main.py --text --trace   # local, no key

# Send robot outputs to a local motion service
python main.py --robot http --robot-url http://127.0.0.1:8030 --redact-prices
```

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--profile` | `examples/profile.json` | Persona, profile fields, pinned facts, extra rules |
| `--docs` | `knowledge` | Folder of Markdown documents for retrieval |
| `--provider` | `gemini-live` | `gemini-live`, `openai-realtime`, `openai-compatible` (`VOICE_AGENT_PROVIDER`) |
| `--model` | per provider | Model id (`VOICE_AGENT_MODEL`) |
| `--base-url` | per provider | Endpoint (`VOICE_AGENT_BASE_URL`), mainly for `openai-compatible` |
| `--voice` | per provider | Prebuilt voice name |
| `--text` | off | Text console instead of voice |
| `--trace` | off | Print retrieval rankings and tool calls |
| `--robot` | `log` | `log` (print outputs) or `http` (motion service) |
| `--n-results` | `8` | Chunks returned per search |
| `--silence-ms` | `600` | End-of-turn silence for the server VAD |
| `--inactivity` | `45` | Seconds without speech before a blank session |
| `--redact-prices` | off | Remove price figures from documents and facts |
| `--web-search` | off | Gemini only: also expose Google Search grounding |
| `--no-embeddings` | off | TF-IDF only (no model download) |

### Query the knowledge base offline

```bash
python examples/ask.py "which planet has the most moons?"
python examples/eval_retrieval.py          # TF-IDF vs embeddings vs hybrid
```

### Plugging in a robot

```python
from voice_agent.robot import HumanoidInterface

class MyHumanoid(HumanoidInterface):
    def gesture(self, name):      my_motion_service.play(name);  return f"Performing '{name}'."
    def set_speaking(self, on):   my_motion_service.talk_mode(on)
    def stop_motion(self):        my_motion_service.stop()
```

---

## Results

**Retrieval** on the bundled knowledge base (21 chunks) with 20 labelled questions mixing
exact names, paraphrases with no shared words, and near-duplicate titles
(`python examples/eval_retrieval.py`):

| Method | Hit@1 | Hit@3 | Hit@8 | MRR |
|---|---|---|---|---|
| TF-IDF | **13/20** | 16/20 | 18/20 | **0.75** |
| Embeddings (MiniLM-L12) | 11/20 | 14/20 | 19/20 | 0.68 |
| **Hybrid (RRF + title boost)** | 11/20 | **19/20** | **20/20** | 0.74 |

The hybrid is the only method that places the correct section inside the top 8 for
**every** question — and top-8 is exactly what the model receives. It is *not* the best
ranker at position 1: RRF rewards consensus, so a chunk that is #1 in one method and #9 in
the other loses to one that is #2 in both. The end-to-end trace shows the trade-off paying
off: for *"which planet has the most moons?"* the right section came 5th, and the answer was
still correct because the model reads all eight chunks. That trade-off is intentional here, because the
LLM reads all returned chunks and picks the answer itself; recall matters more than the
order. If a single-chunk answer were needed, Hit@1 would argue for a cross-encoder
re-ranker on top.

**Retrieval latency:** median 32 ms, p90 66 ms per query on a laptop CPU (21 chunks,
cached corpus embeddings).

---

## Strengths & limitations

**Strengths**
- Speech-to-speech in one session: low latency, natural prosody, true barge-in.
- Knowledge is grounded and auditable: every search and every unanswered question is logged.
- Retrieval is robust to both exact codes and paraphrases, and degrades gracefully without
  the embedding model.
- Per-turn token cost is independent of the size of the knowledge base.
- Robot-agnostic and provider-agnostic: the same agent drives a real humanoid, a simulator
  or a logger, with whichever LLM API key you have.
- Sensitive figures are removed from the model's input, not merely discouraged in the prompt.

**Limitations**
- Voice mode depends on a cloud real-time LLM: network loss pauses the conversation (resumption covers short drops on Gemini Live).
- The OpenAI Realtime adapter is experimental, and session resumption is Gemini-only.
- No speaker separation in this component: in a crowded room, background speech can open a
  turn. A voice-activity gate or wake word in front of the uplink is recommended.
- TF-IDF is recomputed per query: fine for hundreds of chunks, not for hundreds of thousands
  (swap in an inverted index / BM25 there).
- RRF trades Hit@1 for recall; the model must cope with several partially relevant chunks.
- Gestures are chosen by the model from a fixed vocabulary; timing with speech is approximate.

---

## Project structure

```
grounded-voice-agent/
├── voice_agent/
│   ├── providers/
│   │   ├── base.py              # ProviderConfig, RealtimeSession (barge-in, inactivity, reconnect)
│   │   ├── gemini_live.py       # Gemini Live adapter (example default)
│   │   ├── openai_realtime.py   # OpenAI Realtime adapter (experimental)
│   │   └── openai_compatible.py # Text agent for any Chat Completions endpoint
│   ├── context.py               # System instruction: persona, embodiment, facts, protocol
│   ├── facts.py                 # Pinned-fact proposal (JSON mode, any provider) + conflict check
│   ├── tools.py                 # ToolSpec (JSON Schema) and ToolRouter
│   ├── audio.py                 # PyAudio microphone / speaker tasks
│   ├── retrieval/
│   │   ├── hybrid.py            # Chunking, TF-IDF, embeddings, RRF, title boost
│   │   └── redaction.py         # Input redaction rules (prices)
│   └── robot/
│       └── interface.py         # HumanoidInterface + logging / HTTP implementations
├── knowledge/                   # Sample knowledge base (NASA facts + fictional venue)
├── examples/
│   ├── profile.json             # Sample persona and pinned facts
│   ├── ask.py                   # Offline retrieval CLI
│   ├── eval_retrieval.py        # Retrieval comparison
│   └── mujoco_gesture_demo/     # Simulated humanoid gesture renders
├── docs/
│   ├── diagrams.py              # Generates the SVG diagrams
│   ├── *.svg                    # Architecture, RAG/context flow, pipeline, sequence, lifecycle
│   ├── trace_example.md         # Real traced conversation (text mode)
│   └── media/                   # Demo videos and GIFs
├── tests/
├── main.py
└── requirements.txt
```

---

## Authors

- **Rafael Soto Padilla**

## References

1. Google. *Gemini Live API* — real-time audio sessions, function calling, session
   management. https://ai.google.dev/gemini-api/docs/live
2. OpenAI. *Realtime API* and *Chat Completions API*. https://platform.openai.com/docs
3. Google. *Gemini API — OpenAI compatibility.* https://ai.google.dev/gemini-api/docs/openai
4. P. Lewis et al. "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks."
   *NeurIPS*, 2020.
5. G. V. Cormack, C. L. A. Clarke, S. Büttcher. "Reciprocal Rank Fusion outperforms
   Condorcet and individual rank learning methods." *SIGIR*, 2009.
6. N. Reimers, I. Gurevych. "Sentence-BERT: Sentence Embeddings using Siamese
   BERT-Networks." *EMNLP*, 2019.
7. W. Wang et al. "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression
   of Pre-Trained Transformers." *NeurIPS*, 2020.
8. G. Salton, C. Buckley. "Term-weighting approaches in automatic text retrieval."
   *Information Processing & Management*, 24(5), 1988.
9. E. Todorov, T. Erez, Y. Tassa. "MuJoCo: A physics engine for model-based control."
   *IROS*, 2012.
10. K. Zakka et al. *MuJoCo Menagerie: A collection of high-quality simulation models for
   MuJoCo.* 2022. https://github.com/google-deepmind/mujoco_menagerie
11. NASA Science — Solar System. https://science.nasa.gov/solar-system/ (sample knowledge base)

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Simulation models keep their own licenses — see
[docs/media/CREDITS.md](docs/media/CREDITS.md).
