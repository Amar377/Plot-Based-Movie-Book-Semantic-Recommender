"""Cinematic Streamlit interface for the plot based recommendation engine."""

import ast
import html
import os
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from textwrap import dedent

import pandas as pd
import streamlit as st
from spellchecker import SpellChecker


ROOT = Path(__file__).resolve().parent


# SQLite database stored alongside app.py in the project folder.
HISTORY_DB = ROOT / "plotfinder_history.db"
SPELL_CHECKER = SpellChecker()
MOOD_PROMPTS = {
    "Happy": "An uplifting, joyful movie with humor, warmth, optimism, and a satisfying feel-good story.",
    "Sad": "An emotional, moving drama about loss, longing, heartbreak, or bittersweet human connections.",
    "Romantic": "A heartfelt love story focused on romance, attraction, relationships, and emotional connection.",
    "Thrilling": "A tense, suspenseful movie with danger, twists, high stakes, and a gripping pace.",
    "Motivational": "An inspiring story about courage, perseverance, overcoming obstacles, and achieving a meaningful goal.",
    "Dark": "A dark, unsettling story with morally complex characters, bleak themes, or ominous atmosphere.",
    "Relaxing": "A gentle, calming movie with a comforting atmosphere, unhurried pace, and low-stress story.",
}


def find_spelling_errors(query: str) -> list[tuple[str, str | None]]:
    """Return likely misspellings, while leaving capitalized names alone."""
    tokens = re.findall(r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b", query)
    errors: list[tuple[str, str | None]] = []
    for position, token in enumerate(tokens):
        word = token.lower()
        if len(word) < 3:
            continue
        # Proper names and titles are common in story descriptions. Check the
        # first word (often capitalized only because it starts the sentence),
        # but avoid flagging capitalized words later in the query.
        if position > 0 and token[0].isupper():
            continue
        if word not in SPELL_CHECKER:
            correction = SPELL_CHECKER.correction(word)
            errors.append((token, correction if correction != word else None))
    return errors


def init_history_db() -> None:
    """Create the search-history table if it does not already exist."""
    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                query TEXT NOT NULL,
                category TEXT NOT NULL,
                genre TEXT NOT NULL,
                searched_at TEXT NOT NULL,
                result_count INTEGER NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_search_history_session
            ON search_history(session_id, id DESC)
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS movie_watchlist (
                movie_key TEXT PRIMARY KEY,
                movie_json TEXT NOT NULL,
                is_favorite INTEGER NOT NULL DEFAULT 0,
                is_watched INTEGER NOT NULL DEFAULT 0,
                saved_at TEXT NOT NULL
            )
            """
        )


def movie_key(row: pd.Series) -> str:
    return str(row.get("tmdb_id") or row.get("movie_id") or row.get("title", ""))


def save_watchlist_movie(row: pd.Series) -> None:
    import json
    key = movie_key(row)
    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        connection.execute(
            "INSERT OR IGNORE INTO movie_watchlist(movie_key, movie_json, saved_at) VALUES (?, ?, ?)",
            (key, json.dumps(row.to_dict(), default=str), datetime.now().astimezone().isoformat(timespec="seconds")),
        )


def update_watchlist_flag(key: str, column: str, enabled: bool) -> None:
    if column not in {"is_favorite", "is_watched"}:
        raise ValueError("Unsupported watchlist flag")
    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        connection.execute(f"UPDATE movie_watchlist SET {column} = ? WHERE movie_key = ?", (int(enabled), key))


def get_watchlist() -> pd.DataFrame:
    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        return pd.read_sql_query("SELECT * FROM movie_watchlist ORDER BY is_favorite DESC, saved_at DESC", connection)


def save_search_history(
    session_id: str,
    query: str,
    category: str,
    genre: str,
    result_count: int,
) -> None:
    """Persist one successful search for the current app session."""
    searched_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        connection.execute(
            """
            INSERT INTO search_history
                (session_id, query, category, genre, searched_at, result_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, query, category, genre, searched_at, int(result_count)),
        )


def get_search_history(session_id: str) -> pd.DataFrame:
    """Return the current session's searches, newest first."""
    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        return pd.read_sql_query(
            """
            SELECT
                searched_at AS "Date & time",
                category AS "Category",
                query AS "Search description",
                genre AS "Genre",
                result_count AS "Results"
            FROM search_history
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT 100
            """,
            connection,
            params=(session_id,),
        )


def clear_search_history(session_id: str) -> None:
    """Delete only the current session's history rows."""
    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        connection.execute(
            "DELETE FROM search_history WHERE session_id = ?",
            (session_id,),
        )

CUSTOM_CSS = r"""
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap');

:root {
  --page: #f4f1e9;
  --paper: #fffdf8;
  --ink: #202923;
  --muted: #707a71;
  --line: #e4e0d5;
  --forest: #17332d;
  --forest-light: #24473f;
  --orange: #e47755;
  --sage: #dbe5d3;
}

.stApp { background: var(--page); color: var(--ink); font-family: 'DM Sans', sans-serif; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 1240px; padding: 1.2rem 2rem 3.5rem; }
[data-testid="stDecoration"] { display: none; }

.brandbar { display:flex; align-items:center; justify-content:space-between; padding:.35rem 0 1rem; margin-bottom:1.65rem; border-bottom:1px solid var(--line); }
.brand { display:flex; align-items:center; gap:.62rem; color:var(--forest); font:700 .9rem 'DM Sans',sans-serif; letter-spacing:.08em; }
.brand-mark { display:grid; place-items:center; width:31px; height:31px; border-radius:10px; background:var(--forest); color:#fffdf8; font:700 .8rem 'DM Sans',sans-serif; }
.brand-right { color:#7a8078; font-size:.62rem; font-weight:600; letter-spacing:.13em; text-transform:uppercase; }
.brand-live { color:var(--orange); padding-right:.5rem; }

.hero { position:relative; overflow:hidden; padding:2.5rem 3rem 2rem; border-radius:25px; background:radial-gradient(ellipse at 83% 22%,rgba(111,146,116,.24),transparent 32%),linear-gradient(118deg,#17332d 0%,#1d3d35 64%,#29473c 100%); box-shadow:0 22px 50px rgba(30,53,42,.12); }
.hero:before { content:''; position:absolute; width:340px; height:280px; right:3%; top:-58%; border-radius:50%; background:rgba(213,228,193,.055); filter:blur(5px); }
.hero-layout { position:relative; z-index:1; display:grid; grid-template-columns:minmax(0,1.08fr) minmax(300px,.92fr); align-items:center; gap:1.5rem; }
.hero-copy-column { position:relative; z-index:2; padding:1rem 0; }
.eyebrow { display:flex; align-items:center; gap:.55rem; color:#d0dfa1; font-size:.65rem; font-weight:700; letter-spacing:.15em; text-transform:uppercase; }
.eyebrow:before { content:''; width:20px; height:1px; background:#d0dfa1; }
.hero h1 { max-width:680px; margin:1rem 0 .9rem; color:#fffdf5; font:600 clamp(2.8rem,5.7vw,5rem)/1.02 'Playfair Display',Georgia,serif; letter-spacing:-.045em; }
.hero h1 em { color:#eaa27e; font-style:normal; }
.hero-copy { max-width:520px; color:rgba(255,253,245,.75); font-size:.95rem; line-height:1.75; }
.hero-foot { display:flex; align-items:center; gap:.75rem; margin-top:1.65rem; color:rgba(255,253,245,.55); font-size:.58rem; font-weight:600; letter-spacing:.12em; text-transform:uppercase; }
.hero-foot b { color:#d0dfa1; }
.hero-foot i { width:4px; height:4px; border-radius:50%; background:#eaa27e; }

/* A quiet, contained 3D still life: one book and one cinema frame. */
.hero-scene { position:relative; height:300px; perspective:1000px; transform-style:preserve-3d; }
.hero-scene:after { content:''; position:absolute; z-index:0; left:10%; right:3%; bottom:10%; height:38px; border-radius:50%; background:rgba(4,17,13,.35); filter:blur(18px); }
.hero-book { position:absolute; z-index:3; width:142px; height:194px; top:15%; right:35%; transform-style:preserve-3d; transform:rotateY(-25deg) rotateX(5deg) rotateZ(-5deg); filter:drop-shadow(15px 20px 13px rgba(0,0,0,.34)); animation:book-drift 7s ease-in-out infinite; }
.hero-book-cover { position:absolute; inset:0 13px 0 0; display:flex; flex-direction:column; justify-content:space-between; padding:1.15rem .9rem; overflow:hidden; border:1px solid rgba(255,255,255,.28); border-radius:3px 7px 7px 3px; background:radial-gradient(circle at 70% 25%,rgba(246,201,143,.55),transparent 24%),linear-gradient(145deg,#df9471,#bd684f 56%,#864b49); transform:translateZ(8px); box-shadow:inset 5px 0 9px rgba(75,31,28,.25),inset -1px 0 rgba(255,255,255,.35); }
.hero-book-cover:before { content:''; position:absolute; inset:10px; border:1px solid rgba(255,241,214,.48); }
.hero-book-cover span { position:relative; z-index:1; margin-top:1.1rem; color:#fff3dd; font:700 1.25rem/.97 'Playfair Display',Georgia,serif; letter-spacing:.04em; text-shadow:0 2px 10px rgba(70,30,22,.3); }
.hero-book-cover small { position:relative; z-index:1; color:#ffead0; font-size:.43rem; font-weight:600; letter-spacing:.12em; }
.hero-book-spine { position:absolute; left:-12px; top:0; width:14px; height:100%; border-radius:3px 0 0 3px; background:linear-gradient(90deg,#884a43,#d07e60); transform:rotateY(-90deg); transform-origin:right; }
.hero-book-pages { position:absolute; top:5px; right:0; width:15px; height:calc(100% - 10px); background:repeating-linear-gradient(0deg,#f0e5d0 0 2px,#c9b99d 3px 4px); transform:rotateY(90deg) translateZ(6px); transform-origin:left; }
.hero-film { position:absolute; z-index:2; width:166px; height:120px; top:29%; right:4%; padding:.72rem; border:1px solid rgba(255,255,255,.32); border-radius:9px; background:linear-gradient(145deg,#e8c88e,#c38d58 54%,#815c4a); box-shadow:0 17px 28px rgba(4,17,13,.3); transform-style:preserve-3d; transform:rotateY(-20deg) rotateX(7deg) rotateZ(7deg); animation:film-drift 8s ease-in-out infinite; }
.hero-film-screen { display:flex; align-items:end; height:81px; padding:.55rem; border:1px solid rgba(255,255,255,.46); background:radial-gradient(ellipse at 72% 32%,rgba(247,224,169,.9),transparent 16%),linear-gradient(153deg,transparent 39%,rgba(27,46,40,.75) 39.5% 57%,transparent 57.5%),linear-gradient(35deg,#263e3a,#6e8776 52%,#d6a26e); transform:translateZ(4px); }
.hero-film-screen span { color:#fff6df; font-size:.42rem; font-weight:700; letter-spacing:.1em; text-shadow:0 1px 5px #333; }
.hero-film-perfs { display:flex; justify-content:space-between; padding-top:.38rem; }
.hero-film-perfs i { width:9px; height:5px; border-radius:2px; background:rgba(47,45,38,.68); }
@keyframes book-drift { 0%,100%{transform:translateY(0) rotateY(-25deg) rotateX(5deg) rotateZ(-5deg)} 50%{transform:translateY(-7px) rotateY(-21deg) rotateX(7deg) rotateZ(-3deg)} }
@keyframes film-drift { 0%,100%{transform:translateY(0) rotateY(-20deg) rotateX(7deg) rotateZ(7deg)} 50%{transform:translateY(6px) rotateY(-24deg) rotateX(9deg) rotateZ(5deg)} }

.section-head { display:flex; align-items:end; justify-content:space-between; margin:2rem 0 .8rem; }
.section-kicker { color:#8a6b4f; font-size:.62rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; }
.section-head h2 { margin:.28rem 0 0; color:var(--ink); font:600 1.35rem 'Playfair Display',Georgia,serif; letter-spacing:-.025em; }
.section-aside { color:#8b8e86; font-size:.6rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase; }
div[data-testid="stSegmentedControl"] { margin:.6rem 0 .75rem; }
div[data-testid="stSegmentedControl"] button { border-radius:9px !important; }
.stForm,[data-testid="stForm"] { padding:1.25rem 1.4rem 1.1rem; border:1px solid var(--line); border-radius:18px; background:var(--paper); box-shadow:0 10px 28px rgba(44,48,37,.045); }
[data-testid="stForm"] label,[data-testid="stForm"] [data-testid="stWidgetLabel"] p { color:#525e54 !important; font-size:.72rem !important; font-weight:700 !important; letter-spacing:.06em; }
[data-testid="stTextArea"] textarea,[data-testid="stSelectbox"] div[data-baseweb="select"]>div { border-color:#e1ddd2 !important; border-radius:10px !important; background:#fbfaf5 !important; color:var(--ink) !important; }
[data-testid="stTextArea"] textarea { font-size:.91rem; line-height:1.65; }
[data-testid="stTextArea"] textarea::placeholder { color:#96998f; }
[data-testid="stSlider"] [data-testid="stTickBar"] { display:none; }
[data-testid="stSlider"] [role="slider"] { background:var(--forest) !important; }
div[data-testid="stFormSubmitButton"] button { min-height:2.9rem; border:1px solid var(--forest) !important; border-radius:10px !important; background:var(--forest) !important; color:#fffdf8 !important; font-weight:700 !important; transition:background .2s ease,transform .2s ease; }
div[data-testid="stFormSubmitButton"] button:hover { transform:translateY(-1px); background:#295147 !important; }
.helper-line { margin:.45rem 0 0; color:#7b8178; font-size:.71rem; }

.prompt-card { min-height:105px; padding:1rem 1.05rem; border:1px solid var(--line); border-radius:14px; background:var(--paper); color:#39443d; font-size:.83rem; line-height:1.55; box-shadow:0 6px 18px rgba(44,48,37,.025); }
.prompt-label { display:block; margin-bottom:.52rem; color:#a17459; font-size:.59rem; font-weight:700; letter-spacing:.12em; }
div.stButton>button[kind="secondary"] { min-height:45px; border:1px solid #d9d5ca; border-radius:10px; background:transparent; color:#46534a; font-size:.73rem; font-weight:600; }
div.stButton>button[kind="secondary"]:hover { border-color:var(--forest); color:var(--forest); }

.results-banner { display:flex; justify-content:space-between; align-items:center; gap:1rem; margin:2.3rem 0 1rem; padding:1.05rem 1.25rem; border:1px solid var(--line); border-radius:14px; background:var(--paper); }
.results-banner h2 { margin:.18rem 0 0; color:var(--ink); font:600 1.3rem 'Playfair Display',Georgia,serif; }
.query-chip { display:inline-block; max-width:410px; overflow:hidden; padding:.52rem .75rem; border:1px solid #e6e0d2; border-radius:9px; color:#697267; font-size:.69rem; text-overflow:ellipsis; white-space:nowrap; }
.story-card { overflow:hidden; height:100%; margin:.35rem 0 1rem; border:1px solid var(--line); border-radius:16px; background:var(--paper); box-shadow:0 9px 25px rgba(44,48,37,.055); transition:transform .2s,border-color .2s,box-shadow .2s; perspective:900px; }
.story-card:hover { transform:translateY(-3px); border-color:#c9cdbd; box-shadow:0 14px 32px rgba(44,48,37,.1); }
.poster { position:relative; height:158px; overflow:hidden; padding:1rem 1.1rem; perspective:700px; transform-style:preserve-3d; }
.poster-1 { background:linear-gradient(120deg,#cad4bf,#aab895 56%,#d6b38d); }
.poster-2 { background:linear-gradient(120deg,#c3cdd0,#889da0 56%,#d8b39d); }
.poster-3 { background:linear-gradient(120deg,#dec9b1,#c38e79 56%,#867b6b); }
.poster-4 { background:linear-gradient(120deg,#bfcfc2,#8da998 56%,#d8c48e); }
.poster-5 { background:linear-gradient(120deg,#d3c8d5,#a896ad 56%,#d9b291); }
.poster:before { content:''; position:absolute; width:180px; height:150px; right:4%; top:-28%; border-radius:50%; background:rgba(255,255,255,.14); filter:blur(20px); }
.poster-topline,.poster-caption { position:relative; z-index:1; display:flex; align-items:center; justify-content:space-between; color:rgba(34,47,39,.68); font-size:.53rem; font-weight:700; letter-spacing:.11em; }
.poster-caption { position:absolute; left:1.1rem; bottom:.9rem; right:auto; max-width:32%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:.5rem; }
.poster-caption i { width:18px; height:1px; background:rgba(34,47,39,.62); }
.media-book { position:absolute; z-index:2; right:19%; bottom:1rem; width:61px; height:89px; transform-style:preserve-3d; transform:translateZ(34px) rotateY(-23deg) rotateX(4deg) rotateZ(-5deg); filter:drop-shadow(8px 9px 6px rgba(39,42,33,.24)); transition:transform .35s ease; }
.story-card:hover .media-book { transform:translateZ(43px) rotateY(-14deg) rotateX(3deg) rotateZ(-3deg) translateY(-3px); }
.media-book-cover { position:absolute; inset:0 7px 0 0; display:flex; flex-direction:column; align-items:center; justify-content:center; border:1px solid rgba(255,255,255,.5); border-radius:2px 4px 4px 2px; background:linear-gradient(145deg,#d89a74,#a95348 58%,#763f46); box-shadow:inset 4px 0 5px rgba(70,31,28,.24); }
.media-book-cover span { color:#fff0d7; font:700 2.5rem/.9 'Playfair Display',Georgia,serif; }
.media-book-cover small { margin-top:.45rem; color:#fae3c7; font-size:.32rem; font-weight:700; letter-spacing:.1em; }
.media-book-pages { position:absolute; top:4px; right:0; width:8px; height:calc(100% - 8px); background:repeating-linear-gradient(0deg,#f2e7d5 0 2px,#c7b89f 3px 4px); transform:rotateY(90deg) translateZ(3px); transform-origin:left; }
.media-clapper { position:absolute; z-index:2; right:12%; bottom:1rem; width:82px; height:59px; transform-style:preserve-3d; transform:translateZ(34px) rotateY(-20deg) rotateX(6deg) rotateZ(5deg); filter:drop-shadow(8px 9px 6px rgba(39,42,33,.22)); transition:transform .35s ease; }
.story-card:hover .media-clapper { transform:translateZ(44px) rotateY(-13deg) rotateX(4deg) rotateZ(2deg) translateY(-3px); }
.clapper-body { position:absolute; right:0; bottom:0; width:75px; height:48px; padding:5px; border:1px solid rgba(255,255,255,.6); border-radius:3px; background:linear-gradient(145deg,#345348,#172d2b); transform:translateZ(5px); }
.clapper-screen { height:24px; border:1px solid rgba(255,255,255,.25); background:linear-gradient(140deg,#dfad77,#8da18b 52%,#354e48); }
.clapper-holes { display:flex; justify-content:space-between; margin-top:5px; }
.clapper-holes i { width:11px; height:7px; border-radius:2px; background:#e6dfcf; }
.clapper-top { position:absolute; z-index:2; top:0; left:1px; width:78px; height:13px; border:1px solid rgba(255,255,255,.55); border-radius:3px; background:repeating-linear-gradient(120deg,#e8e1d0 0 9px,#40544c 9px 18px); transform:translateY(-5px) rotateZ(-12deg) rotateX(9deg); transform-origin:left bottom; }
.story-info { padding:1rem 1.15rem 1.05rem; }
.story-meta { display:flex; justify-content:space-between; align-items:center; color:#858980; font-size:.58rem; font-weight:700; letter-spacing:.1em; }
.match-pill { padding:.32rem .55rem; border-radius:99px; background:#e9efe2; color:#365745; letter-spacing:0; }
.story-info h3 { min-height:2.7rem; margin:.65rem 0 .25rem; color:#26342c; font:600 1.22rem/1.2 'Playfair Display',Georgia,serif; }
.facts { min-height:1.1rem; color:#788076; font-size:.69rem; }
.facts span { color:#b3ad9e; }
.plot-copy { min-height:4.8rem; margin:.8rem 0 .7rem; color:#657067; font-size:.76rem; line-height:1.65; }
.genre-row { display:flex; flex-wrap:wrap; gap:.35rem; min-height:1.5rem; }
.genre-chip { padding:.28rem .48rem; border:1px solid #e7e3d8; border-radius:99px; color:#667267; font-size:.58rem; }
.match-meter { height:2px; margin-top:.9rem; overflow:hidden; background:#e7e5dc; }
.match-meter span { display:block; height:100%; background:#738b68; }
.match-note { display:flex; justify-content:space-between; margin-top:.4rem; color:#96988f; font-size:.51rem; font-weight:600; letter-spacing:.08em; }
.match-note b { color:#697764; font-weight:700; }
.empty-state { padding:2rem; border:1px solid var(--line); border-radius:15px; color:#697267; background:var(--paper); text-align:center; }
.footer { display:flex; justify-content:space-between; margin-top:3rem; padding-top:.9rem; border-top:1px solid var(--line); color:#85887e; font-size:.55rem; font-weight:600; letter-spacing:.1em; text-transform:uppercase; }
[data-testid="stAlert"] { border-radius:12px; }

@media(max-width:900px) {
  [data-testid="stMainBlockContainer"] { padding-left:1.25rem; padding-right:1.25rem; }
  .hero-layout { grid-template-columns:1fr; gap:.2rem; }
  .hero-copy-column { padding:.5rem 0 0; }
  .hero-scene { height:220px; margin:0 auto; width:min(100%,470px); }
  .hero-book { right:42%; top:4%; animation:none; transform:scale(.82) rotateY(-25deg) rotateX(5deg) rotateZ(-5deg); }
  .hero-film { right:13%; top:17%; animation:none; transform:scale(.85) rotateY(-20deg) rotateX(7deg) rotateZ(7deg); }
}
@media(max-width:620px) {
  [data-testid="stMainBlockContainer"] { padding:1rem .9rem 2.5rem; }
  .brand-right { font-size:.49rem; letter-spacing:.07em; }
  .hero { padding:1.7rem 1.35rem 1rem; border-radius:19px; }
  .hero h1 { font-size:2.75rem; }
  .hero-copy { font-size:.86rem; }
  .hero-foot { gap:.45rem; font-size:.48rem; }
  .hero-scene { height:195px; }
  .hero-book { right:44%; transform:scale(.72) rotateY(-25deg) rotateX(5deg) rotateZ(-5deg); }
  .hero-film { right:7%; transform:scale(.73) rotateY(-20deg) rotateX(7deg) rotateZ(7deg); }
  .section-head { align-items:flex-start; }
  .section-aside { display:none; }
  .results-banner { align-items:flex-start; flex-direction:column; }
  .story-info h3,.plot-copy { min-height:0; }
  .footer { gap:1rem; flex-direction:column; }
}
@media(prefers-reduced-motion:reduce) {
  *,*::before,*::after { animation-duration:.01ms !important; animation-iteration-count:1 !important; scroll-behavior:auto !important; transition-duration:.01ms !important; }
}
"""

st.set_page_config(
    page_title="PlotFinder — Find your next story",
    page_icon="P",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner="Warming up the story engine…")
def load_engine():
    """Load the existing recommender and its local model artifacts once."""
    os.chdir(ROOT)
    from src import recommender

    return recommender


def movie_catalog_filename() -> str:
    """Use the global catalog only when its matching global movie index exists."""
    if (ROOT / "datasets/cleaned_global_movies.csv").exists() and (ROOT / "models/global_movie_index.faiss").exists():
        return "cleaned_global_movies.csv"
    return "cleaned_movies.csv"


@st.cache_data
def load_genres(kind: str) -> list[str]:
    """Read genre labels without loading the embedding model on page open."""
    filename = movie_catalog_filename() if kind == "Films" else "cleaned_books.csv"
    frame = pd.read_csv(ROOT / "datasets" / filename, usecols=["genres"])
    found: set[str] = set()
    for value in frame["genres"].dropna():
        try:
            parsed = ast.literal_eval(value) if isinstance(value, str) else value
        except (ValueError, SyntaxError):
            parsed = [value]
        if isinstance(parsed, (list, tuple, set)):
            found.update(str(item).strip() for item in parsed if str(item).strip())
        elif parsed:
            found.add(str(parsed).strip())
    return sorted(found, key=str.casefold)


@st.cache_data
def load_catalog(kind: str) -> pd.DataFrame:
    """Load the cleaned movie or book catalog."""
    filename = movie_catalog_filename() if kind == "Films" else "cleaned_books.csv"
    return pd.read_csv(ROOT / "datasets" / filename)


def safe_text(value, fallback: str = "") -> str:
    """Convert a pandas cell into displayable text without leaking HTML."""
    if value is None:
        return fallback
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item).strip() for item in value if str(item).strip())
    try:
        if pd.isna(value):
            return fallback
    except (TypeError, ValueError):
        pass
    return str(value).strip() or fallback


def list_value(value) -> list[str]:
    text = safe_text(value)
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(item).strip() for item in parsed if str(item).strip()]
    except (ValueError, SyntaxError):
        pass
    return [part.strip() for part in text.split(",") if part.strip()]


def set_prompt(prompt: str) -> None:
    st.session_state["story_query"] = prompt


def render_result(row: pd.Series, position: int, kind: str) -> None:
    title = html.escape(safe_text(row.get("title"), "Untitled story"))
    description = safe_text(row.get("description"), "No plot description is available.")
    description = html.escape(description[:310] + ("…" if len(description) > 310 else ""))
    author = safe_text(row.get("author"))
    if author.startswith("["):
        author = ", ".join(list_value(author))
    year_key = "release_year" if kind == "film" else "publication_year"
    year = safe_text(row.get(year_key))
    if year.endswith(".0"):
        year = year[:-2]
    rating = safe_text(row.get("rating"))
    genres = list_value(row.get("genres"))
    score = row.get("similarity_score")
    try:
        score = max(0.0, min(1.0, float(score)))
        match_label = f"{score:.0%} match"
        match_width = f"{score:.0%}"
    except (TypeError, ValueError):
        match_label, match_width = "A close match", "70%"

    meta = [part for part in (year, f"★ {rating}" if rating else "", author if kind == "book" else "") if part]
    if kind == "film":
        original_title = safe_text(row.get("original_title"))
        original_language = safe_text(row.get("original_language"))
        if original_title and original_title.casefold() != safe_text(row.get("title")).casefold():
            meta.append(f"Original title: {original_title}")
        if original_language:
            meta.append(f"Original language: {original_language}")
    meta_html = "<span> · </span>".join(html.escape(part) for part in meta)
    genre_html = "".join(f'<span class="genre-chip">{html.escape(genre)}</span>' for genre in genres[:3])
    poster_genre = html.escape(genres[0] if genres else ("Novel" if kind == "book" else "Cinema"))
    letter = html.escape((safe_text(row.get("title"), "P")[0]).upper())
    poster_class = f"poster poster-{(position - 1) % 5 + 1}"
    if kind == "book":
        media_object = f"""
          <div class="media-book" aria-hidden="true">
            <div class="media-book-pages"></div>
            <div class="media-book-cover"><span>{letter}</span><small>STORY / {position:02d}</small></div>
          </div>
        """
    else:
        media_object = """
          <div class="media-clapper" aria-hidden="true">
            <div class="clapper-top"><i></i><i></i><i></i><i></i></div>
            <div class="clapper-body"><div class="clapper-screen"></div><div class="clapper-holes"><i></i><i></i><i></i></div></div>
          </div>
        """

    st.html(dedent(
        f"""
        <article class="story-card">
          <div class="{poster_class}">
            <div class="poster-topline"><span>PF / {kind.upper()}</span><span>{position:02d}</span></div>
            {media_object}
            <div class="poster-caption"><span>{poster_genre}</span></div>
          </div>
          <div class="story-info">
            <div class="story-meta"><span>{kind.upper()}</span><span class="match-pill">{match_label}</span></div>
            <h3>{title}</h3>
            <div class="facts">{meta_html or 'A story worth discovering'}</div>
            <p class="plot-copy">{description}</p>
            <div class="genre-row">{genre_html}</div>
            <div class="match-meter"><span style="width:{match_width}"></span></div>
            <div class="match-note">PLOT SIMILARITY <b>{match_label.upper()}</b></div>
          </div>
        </article>
        """,
    ))


def render_catalog_item(row: pd.Series, position: int, kind: str, actions: bool = True) -> None:
    """Render a catalog item without implying a semantic similarity score."""
    title = html.escape(safe_text(row.get("title"), "Untitled story"))
    description = safe_text(row.get("description"), "No description available.")
    description = html.escape(description[:260] + ("…" if len(description) > 260 else ""))
    year_key = "release_year" if kind == "Films" else "publication_year"
    year = safe_text(row.get(year_key), "Year unavailable")
    if year.endswith(".0"):
        year = year[:-2]
    rating = safe_text(row.get("rating"), "Not rated")
    author = safe_text(row.get("author")) if kind == "Books" else ""
    if author.startswith("["):
        author = ", ".join(list_value(author))
    genres = list_value(row.get("genres"))
    genre_text = " · ".join(genres[:4]) if genres else "Genre not listed"
    metadata = [year, f"★ {rating}" if rating != "Not rated" else rating]
    if kind == "Films":
        original_title = safe_text(row.get("original_title"))
        original_language = safe_text(row.get("original_language"))
        if original_title and original_title.casefold() != safe_text(row.get("title")).casefold():
            metadata.append(f"Original title: {original_title}")
        if original_language:
            metadata.append(f"Original language: {original_language}")
    if author:
        metadata.append(author)
    st.markdown(
        f"""
        <div class="story-card" style="padding:1.1rem 1.2rem; min-height:230px;">
          <div class="story-meta"><span>{kind.upper()}</span><span>{position:02d}</span></div>
          <h3 style="margin:.75rem 0 .35rem; color:#26342c; font:600 1.22rem/1.2 'Playfair Display',Georgia,serif;">{title}</h3>
          <div class="facts">{html.escape(' · '.join(metadata))}</div>
          <p class="plot-copy" style="min-height:0;">{description}</p>
          <div class="genre-row">{html.escape(genre_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if kind == "Films" and actions:
        action_col, similar_col = st.columns(2)
        key = movie_key(row)
        with action_col:
            if st.button("＋ Add to watchlist", key=f"watch_{key}", use_container_width=True):
                save_watchlist_movie(row)
                st.toast("Saved to your watchlist")
        with similar_col:
            if st.button("More like this", key=f"similar_{key}", use_container_width=True):
                try:
                    engine = load_engine()
                    genres = ", ".join(list_value(row.get("genres")))
                    query = f"{row.get('title', '')}. {genres}. {row.get('description', '')}"
                    results = engine.recommend_movies(query, top_k=8)
                    identity = str(row.get("tmdb_id") or row.get("movie_id") or "")
                    if identity and "tmdb_id" in results.columns:
                        results = results[results["tmdb_id"].astype(str) != identity]
                    st.session_state["similar_movie_results"] = results.head(6)
                    st.session_state["similar_movie_title"] = safe_text(row.get("title"))
                except Exception as exc:
                    st.error(f"Could not find similar movies: {exc}")


st.markdown(f"<style>{CUSTOM_CSS}</style>", unsafe_allow_html=True)


st.markdown(
    """
    <div class="brandbar">
      <div class="brand"><span class="brand-mark">P.</span> PLOTFINDER</div>
      <div class="brand-right"><span class="brand-live">●</span> SEMANTIC STORY DISCOVERY &nbsp; / &nbsp; FILM + FICTION</div>
    </div>
    <section class="hero">
      <div class="hero-layout">
        <div class="hero-copy-column">
          <div class="eyebrow">The plot is only the beginning</div>
          <h1>Find a story<br>that <em>feels like yours.</em></h1>
          <div class="hero-copy">Describe a world, a what-if, or a feeling. We’ll search the plots of films and books to find your next somewhere else.</div>
          <div class="hero-foot"><b>01 / DESCRIBE</b><i></i><span>02 / DISCOVER</span><i></i><span>03 / GET LOST</span></div>
        </div>
        <div class="hero-scene" aria-hidden="true">
          <div class="hero-film"><div class="hero-film-screen"><span>NOW SHOWING / YOUR NEXT STORY</span></div><div class="hero-film-perfs"><i></i><i></i><i></i><i></i><i></i><i></i></div></div>
          <div class="hero-book"><div class="hero-book-spine"></div><div class="hero-book-pages"></div><div class="hero-book-cover"><span>THE<br>LAST<br>LIBRARY</span><small>A PLOTFINDER EDITION</small></div></div>
        </div>
      </div>
    </section>
    <div class="section-head">
      <div><div class="section-kicker">Your next story starts here</div><h2>What are you in the mood for?</h2></div>
      <div class="section-aside">01 &nbsp; — &nbsp; Tell us what you love</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Each browser session gets a private history partition in the SQLite database.
if "plotfinder_session_id" not in st.session_state:
    st.session_state["plotfinder_session_id"] = str(uuid.uuid4())

try:
    init_history_db()
    history_db_error = None
except sqlite3.Error as exc:
    history_db_error = str(exc)
    st.error(f"Search history database could not be initialized: {history_db_error}")

discover_tab, explore_tab, watchlist_tab, history_tab = st.tabs(
    ["Describe a plot", "Explore collection", "My watchlist", "Search history"]
)

with discover_tab:
    kind = st.segmented_control(
        "Choose your story shelf",
        options=["Films", "Books"],
        default="Films",
        key="content_kind",
        label_visibility="collapsed",
    )
    kind = kind or "Films"

    with st.form("recommendation_form", border=False):
        query = st.text_area(
            "Describe a plot, setting, or feeling",
            placeholder="A stranded astronaut follows a voice through deep space, only to discover it knows her childhood…",
            height=115,
            key="story_query",
            label_visibility="collapsed",
        )
        selected_mood = "Any mood"
        if kind == "Films":
            selected_mood = st.selectbox(
                "MOVIE MOOD",
                ["Any mood"] + list(MOOD_PROMPTS),
                key="movie_mood",
            )
        filter_col, count_col, submit_col = st.columns([1.2, 1, 1.3], vertical_alignment="bottom")
        with filter_col:
            selected_genre = st.selectbox("GENRE", ["All genres"] + load_genres(kind))
        with count_col:
            result_count = st.slider("MATCHES", min_value=3, max_value=10, value=6)
        with submit_col:
            submitted = st.form_submit_button("Find my next story  →", type="primary", use_container_width=True)

    st.markdown('<div class="helper-line">The more you tell us, the closer the match. A mood, a setting, a twist — it all helps.</div>', unsafe_allow_html=True)

    if submitted:
        search_query = query.strip()
        if kind == "Films" and selected_mood != "Any mood":
            search_query = f"{MOOD_PROMPTS[selected_mood]} {search_query}".strip()
        if not search_query:
            st.warning("Give us a plot or a feeling to search for.")
        else:
            try:
                spelling_errors = find_spelling_errors(query.strip()) if query.strip() else []
                if spelling_errors:
                    messages = [
                        f"'{word}' (did you mean '{suggestion}'?)" if suggestion else f"'{word}'"
                        for word, suggestion in spelling_errors
                    ]
                    raise ValueError(
                        "Possible spelling mistake: " + ", ".join(messages) + ". Please correct it and try again."
                    )

                engine = load_engine()
                is_film = kind == "Films"
                recommend = engine.recommend_movies if is_film else engine.recommend_books
                with st.spinner("Reading between the lines…"):
                    matches = recommend(
                        search_query,
                        genre=None if selected_genre == "All genres" else selected_genre,
                        top_k=result_count,
                    )
                st.session_state["plotfinder_results"] = matches
                st.session_state["plotfinder_search"] = {
                    "query": f"{selected_mood} mood" + (f" · {query.strip()}" if query.strip() else "") if kind == "Films" and selected_mood != "Any mood" else search_query,
                    "kind": "film" if is_film else "book",
                    "count": len(matches),
                }

                # Save successful searches in the SQLite database.
                try:
                    save_search_history(
                        session_id=st.session_state["plotfinder_session_id"],
                        query=query.strip(),
                        category=kind,
                        genre=selected_genre,
                        result_count=len(matches),
                    )
                    st.session_state.pop("plotfinder_history_save_error", None)
                except sqlite3.Error as db_exc:
                    # Do not discard successful recommendations if history storage fails.
                    st.session_state["plotfinder_history_save_error"] = str(db_exc)

                st.session_state.pop("plotfinder_error", None)
            except Exception as exc:
                error_message = str(exc)
                if not error_message.startswith("Possible spelling mistake:"):
                    error_message = f"The story search could not finish: {error_message}"
                st.session_state["plotfinder_error"] = error_message
                st.session_state.pop("plotfinder_results", None)

    if st.session_state.get("plotfinder_error"):
        st.error(st.session_state["plotfinder_error"])

    search_info = st.session_state.get("plotfinder_search")
    results = st.session_state.get("plotfinder_results")
    if search_info and results is not None:
        st.markdown(
            f"""
            <div class="results-banner">
              <div><div class="section-kicker">A few stories from your universe</div>
              <h2>{search_info['count']} {html.escape(search_info['kind'])}{'s' if search_info['kind'] == 'film' else 's'} to explore</h2></div>
              <div class="query-chip">“{html.escape(search_info['query'])}”</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if results.empty:
            st.markdown('<div class="empty-state">No close matches found in that genre. Try a broader description or another shelf.</div>', unsafe_allow_html=True)
        else:
            columns = st.columns(2, gap="large")
            for position, (_, row) in enumerate(results.iterrows(), start=1):
                with columns[(position - 1) % 2]:
                    render_result(row, position, search_info["kind"])
    else:
        st.markdown(
            """
            <div class="section-head" style="margin-top:2.3rem">
              <div><div class="section-kicker">A little inspiration</div><h2>Start with a feeling</h2></div>
              <div class="section-aside">Pick a prompt to make it yours</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        prompts = [
            "A brilliant heist crew pulls off one last impossible job",
            "A quiet coming-of-age story in a rain-soaked seaside town",
            "An enchanted kingdom where every spell costs a memory",
        ]
        prompt_cols = st.columns(3, gap="medium")
        for index, (col, prompt) in enumerate(zip(prompt_cols, prompts), start=1):
            with col:
                st.markdown(f'<div class="prompt-card"><span class="prompt-label">PROMPT 0{index}</span>{html.escape(prompt)}</div>', unsafe_allow_html=True)
                st.button("Use this spark  ↗", key=f"prompt_{index}", use_container_width=True, on_click=set_prompt, args=(prompt,))

with explore_tab:
    similar_results = st.session_state.get("similar_movie_results")
    if similar_results is not None:
        st.markdown(f"### More like {html.escape(st.session_state.get('similar_movie_title', 'this movie'))}")
        if similar_results.empty:
            st.info("No similar movies were found in this collection.")
        else:
            for position, (_, similar_row) in enumerate(similar_results.iterrows(), start=1):
                render_result(similar_row, position, "film")

    st.markdown(
        """
        <div class="section-head" style="margin-top:1rem">
          <div><div class="section-kicker">Browse the shelves</div><h2>Explore the collection</h2></div>
          <div class="section-aside">Find a story without a plot prompt</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    catalog_kind = st.segmented_control(
        "Choose catalog",
        options=["Films", "Books"],
        default="Films",
        key="catalog_kind",
        label_visibility="collapsed",
    ) or "Films"

    catalog = load_catalog(catalog_kind).copy()
    year_key = "release_year" if catalog_kind == "Films" else "publication_year"
    catalog["_year"] = pd.to_numeric(catalog[year_key], errors="coerce")
    catalog["_rating"] = pd.to_numeric(catalog["rating"], errors="coerce")
    catalog["_genres"] = catalog["genres"].apply(list_value)

    if catalog_kind == "Films":
        title_col, genre_col, language_col, sort_col = st.columns([1.4, 1, 1, 1])
    else:
        title_col, genre_col, sort_col = st.columns([1.5, 1, 1])
    with title_col:
        title_query = st.text_input("SEARCH BY TITLE", placeholder="Enter a movie or book title…", key="catalog_title_query")
    with genre_col:
        genre_options = ["All genres"] + load_genres(catalog_kind)
        catalog_genre = st.selectbox("GENRE", genre_options, key="catalog_genre_filter")
    catalog_language = "All languages"
    if catalog_kind == "Films":
        with language_col:
            languages = sorted(catalog["original_language"].dropna().astype(str).unique(), key=str.casefold) if "original_language" in catalog else []
            catalog_language = st.selectbox("ORIGINAL LANGUAGE", ["All languages"] + languages, key="catalog_language_filter")
    with sort_col:
        rating_order = st.selectbox(
            "RATING ORDER",
            ["Highest rated first", "Lowest rated first"],
            key="catalog_rating_order",
        )

    filtered = catalog.copy()
    if title_query.strip():
        title_matches = filtered["title"].astype(str).str.contains(
            title_query.strip(), case=False, na=False, regex=False
        )
        if catalog_kind == "Films" and "original_title" in filtered.columns:
            title_matches |= filtered["original_title"].astype(str).str.contains(
                title_query.strip(), case=False, na=False, regex=False
            )
        filtered = filtered[title_matches]
    if catalog_genre != "All genres":
        filtered = filtered[filtered["_genres"].apply(lambda values: catalog_genre in values)]
    if catalog_kind == "Films" and catalog_language != "All languages":
        filtered = filtered[filtered["original_language"].astype(str) == catalog_language]

    valid_years = catalog["_year"].dropna()
    if not valid_years.empty:
        min_year, max_year = int(valid_years.min()), int(valid_years.max())
        if min_year < max_year:
            year_range = st.slider(
                "PUBLICATION / RELEASE YEAR",
                min_value=min_year,
                max_value=max_year,
                value=(min_year, max_year),
                key=f"catalog_year_range_{catalog_kind}",
            )
            filtered = filtered[filtered["_year"].between(year_range[0], year_range[1]) | filtered["_year"].isna()]
        else:
            st.caption(f"Available year: {min_year}")

    ascending = rating_order == "Lowest rated first"
    filtered = filtered.sort_values("_rating", ascending=ascending, na_position="last")

    if catalog_kind == "Films":
        if st.button("🎲 Surprise Me", type="primary", key="surprise_movie"):
            if filtered.empty:
                st.session_state.pop("surprise_movie_choice", None)
                st.info("No movies match the selected preferences yet. Try changing a filter.")
            else:
                st.session_state["surprise_movie_choice"] = filtered.sample(n=1).iloc[0].to_dict()
        surprise = st.session_state.get("surprise_movie_choice")
        if surprise:
            st.markdown("### Your surprise movie")
            render_catalog_item(pd.Series(surprise), 1, "Films")

    st.caption(f"Showing {len(filtered):,} {catalog_kind.lower()} in the collection after applying your filters.")
    if filtered.empty:
        st.markdown('<div class="empty-state">No titles match these filters. Try another title, genre, or year range.</div>', unsafe_allow_html=True)
    else:
        display_limit = 40
        visible = filtered.head(display_limit)
        catalog_columns = st.columns(2, gap="large")
        for position, (_, row) in enumerate(visible.iterrows(), start=1):
            with catalog_columns[(position - 1) % 2]:
                render_catalog_item(row, position, catalog_kind)
        if len(filtered) > display_limit:
            st.info(f"Showing the first {display_limit} results. Narrow your filters to find a specific title.")

with watchlist_tab:
    st.markdown("## My watchlist")
    watchlist = get_watchlist()
    if watchlist.empty:
        st.info("Add films from Explore collection to save them here.")
    else:
        import json
        for _, saved in watchlist.iterrows():
            movie = pd.Series(json.loads(saved["movie_json"]))
            movie_key_value = str(saved["movie_key"])
            render_catalog_item(movie, 1, "Films", actions=False)
            favorite_col, watched_col = st.columns(2)
            with favorite_col:
                favorite = st.checkbox("Favorite", value=bool(saved["is_favorite"]), key=f"fav_{movie_key_value}")
                update_watchlist_flag(movie_key_value, "is_favorite", favorite)
            with watched_col:
                watched = st.checkbox("Watched", value=bool(saved["is_watched"]), key=f"watched_{movie_key_value}")
                update_watchlist_flag(movie_key_value, "is_watched", watched)

with history_tab:
    st.markdown(
        """
        <div class="section-head" style="margin-top:1rem">
          <div><div class="section-kicker">Your recent discoveries</div><h2>Search history</h2></div>
          <div class="section-aside">Stored in SQLite</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("plotfinder_history_save_error"):
        st.warning(
            "Your recommendations were generated, but this search could not be "
            f"saved to the database: {st.session_state['plotfinder_history_save_error']}"
        )

    try:
        history = get_search_history(st.session_state["plotfinder_session_id"])
        if history.empty:
            st.markdown(
                '<div class="empty-state">No searches saved yet. Search for a film or book in the first tab, and it will appear here.</div>',
                unsafe_allow_html=True,
            )
        else:
            history_top_col, history_clear_col = st.columns([3, 1])
            with history_top_col:
                st.caption(
                    f"{len(history)} saved search(es). The latest search appears first."
                )
            with history_clear_col:
                if st.button(
                    "Clear history",
                    key="clear_plotfinder_history",
                    use_container_width=True,
                ):
                    clear_search_history(st.session_state["plotfinder_session_id"])
                    st.rerun()

            history_display = history.copy()
            history_display["Date & time"] = pd.to_datetime(
                history_display["Date & time"], errors="coerce"
            ).dt.strftime("%d %b %Y, %I:%M %p")
            st.dataframe(
                history_display,
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "These records are stored in plotfinder_history.db. "
                "This view is private to the current browser session."
            )
    except (sqlite3.Error, KeyError) as exc:
        st.error(f"Could not load search history from SQLite: {exc}")

st.markdown(
    """
    <div class="footer"><span>PLOTFINDER &nbsp; / &nbsp; STORY, BY SIMILARITY</span><span>MADE FOR THE CURIOUS</span></div>
    """,
    unsafe_allow_html=True,
)
