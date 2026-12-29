import json, logging, os, re, sqlite3, urllib.request
from collections import Counter
from contextlib import closing
from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, Field

DB_PATH = os.getenv("DB_PATH", "notes.db")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
STOPWORDS = set("the and for that this with from are was were have has had but not you your "
                "our they their will would can could should about into than then them its "
                "been also just more some what when which while there here".split())


def query(sql, args=()):
    """Run one statement, commit, and return (rows, cursor)."""
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.row_factory = sqlite3.Row
        cur = db.execute(sql, args)
        return [dict(r) for r in cur.fetchall()], cur


query("""CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, content TEXT NOT NULL,
    summary TEXT, tags TEXT, ai_source TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP)""")


class NoteIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=20000)


class Note(NoteIn):
    id: int
    summary: str
    tags: list[str]
    ai_source: str
    created_at: str
    updated_at: str


def local_ai(title, content):
    """First sentence as summary, most frequent words as tags."""
    first = re.split(r"(?<=[.!?])\s+", content.strip())[0]
    words = re.findall(r"[^\W\d_]{3,}", f"{title} {content}".lower())
    tags = [w for w, _ in Counter(w for w in words if w not in STOPWORDS).most_common(5)]
    return first[:200], tags


def gemini_ai(title, content):
    prompt = ('Return JSON {"summary": "one sentence", "tags": ["up to 5 lowercase tags"]} '
              f"for this note.\nTitle: {title}\nContent: {content}")
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"}}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": GEMINI_KEY})
    with urllib.request.urlopen(req, timeout=15) as res:
        text = json.load(res)["candidates"][0]["content"]["parts"][0]["text"]
    data = json.loads(text)
    return str(data["summary"]), [str(t) for t in data["tags"]][:5]


def enrich(note: NoteIn):
    if GEMINI_KEY:
        try:
            return (*gemini_ai(note.title, note.content), "gemini")
        except Exception as e:  # never fail a write because of the AI call
            logging.warning("Gemini failed, using local fallback: %s", e)
    return (*local_ai(note.title, note.content), "local")


def fetch(note_id: int):
    rows, _ = query("SELECT * FROM notes WHERE id = ?", (note_id,))
    if not rows:
        raise HTTPException(404, "Note not found")
    return rows[0] | {"tags": json.loads(rows[0]["tags"])}


app = FastAPI(title="AI-Powered CRUD API")


@app.get("/health")
def health():
    query("SELECT 1")
    return {"status": "ok", "ai": "gemini" if GEMINI_KEY else "local"}


@app.post("/notes", response_model=Note, status_code=201)
def create_note(note: NoteIn):
    summary, tags, source = enrich(note)
    _, cur = query("INSERT INTO notes (title, content, summary, tags, ai_source) VALUES (?,?,?,?,?)",
                   (note.title, note.content, summary, json.dumps(tags), source))
    return fetch(cur.lastrowid)


@app.get("/notes", response_model=list[Note])
def list_notes(limit: int = 50, offset: int = 0):
    rows, _ = query("SELECT * FROM notes ORDER BY id DESC LIMIT ? OFFSET ?",
                    (max(1, min(limit, 100)), max(0, offset)))
    return [r | {"tags": json.loads(r["tags"])} for r in rows]


@app.get("/notes/{note_id}", response_model=Note)
def get_note(note_id: int):
    return fetch(note_id)


@app.put("/notes/{note_id}", response_model=Note)
def update_note(note_id: int, note: NoteIn):
    fetch(note_id)  # 404 before spending an AI call
    summary, tags, source = enrich(note)
    query("UPDATE notes SET title=?, content=?, summary=?, tags=?, ai_source=?, "
          "updated_at=CURRENT_TIMESTAMP WHERE id=?",
          (note.title, note.content, summary, json.dumps(tags), source, note_id))
    return fetch(note_id)


@app.delete("/notes/{note_id}", status_code=204)
def delete_note(note_id: int):
    _, cur = query("DELETE FROM notes WHERE id = ?", (note_id,))
    if not cur.rowcount:
        raise HTTPException(404, "Note not found")
    return Response(status_code=204)
