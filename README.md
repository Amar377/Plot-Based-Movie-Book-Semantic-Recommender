# Plot-Based Movie & Book Semantic Recommender

A semantic recommendation system that discovers movies and books from natural-language plot descriptions, themes, settings, and moods. Instead of relying only on exact keywords or genre labels, it uses Sentence-BERT (SBERT) embeddings and FAISS similarity search to find stories with related meaning.

The Streamlit application also includes a collection browser and SQLite-backed search history.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Workflow](#workflow)
- [Data Model](#data-model)
- [Technology Stack](#technology-stack)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [Example Search](#example-search)
- [Search History Database](#search-history-database)
- [Evaluation and Testing](#evaluation-and-testing)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Acknowledgements](#acknowledgements)
- [Author](#author)

---

## Project Overview

**Plot-Based Movie & Book Semantic Recommender** is a content-based recommendation application that accepts a natural-language description and returns relevant movies or books.

For example, a user can search:

> A mind-bending science fiction story involving time travel and alternate realities.

The system converts the description into a semantic vector and searches the movie or book plot embeddings for the closest matches.

The project uses:

- **Sentence-BERT (`all-MiniLM-L6-v2`)** to generate 384-dimensional semantic embeddings.
- **FAISS** to perform similarity search over the embeddings.
- **Streamlit** to provide an interactive web interface.
- **Pandas** to load and filter the movie and book catalogues.
- **SQLite** to save successful search-history records locally.

## Problem Statement

Traditional movie and book discovery often depends on genre labels, popularity, ratings, or exact keyword matches. These approaches may fail to identify stories that have similar plots or themes but use different words or belong to different genres.

This project addresses that problem by using semantic representations of plot descriptions. Users can describe the kind of story they want in their own words and retrieve movies or books with related plot meaning.

## Objectives

1. Build a unified recommendation experience for movies and books.
2. Convert plot descriptions into semantic embeddings using SBERT.
3. Use FAISS to retrieve the most semantically similar items efficiently.
4. Support optional genre-based filtering.
5. Allow users to browse the available collection without entering a plot description.
6. Save successful search details in a SQLite database.
7. Provide a simple Streamlit interface for discovery, browsing, and history.

## Key Features

### 1. Discover by Description
- Natural-language plot and mood search.
- Separate recommendation options for movies and books.
- SBERT-based semantic understanding of descriptions.
- FAISS vector similarity search.
- Optional genre filtering.
- Adjustable number of recommendation results.
- Result cards showing available metadata such as title, description, genre, year, author, rating, and similarity score.

### 2. Explore Collection
- Browse the available movie and book catalogues without writing a plot prompt.
- Search titles by text.
- Filter by genre.
- Filter by release year for films or publication year for books.
- Sort by rating.
- Browse catalogue entries using metadata from the cleaned CSV datasets.

Explore Collection uses catalogue metadata filtering. It does not run SBERT or FAISS similarity search.

### 3. Search History
- Save successful search descriptions.
- Record the selected category, genre, date/time, and number of recommendations returned.
- Store records in the local SQLite database file `plotfinder_history.db`.
- Display the current browser session's saved searches.
- Clear the current session's history from the application.

The application creates the SQLite database and its `search_history` table automatically when it starts.

---

## System Architecture

```mermaid
flowchart TD
    A[TMDB Movie Dataset] --> B[Data Preprocessing]
    C[Goodreads Book Dataset] --> B
    B --> D[Cleaned Movie CSV]
    B --> E[Cleaned Book CSV]
    D --> F[SBERT Embedding Generation]
    E --> F
    F --> G[Movie Embeddings]
    F --> H[Book Embeddings]
    G --> I[Movie FAISS Index]
    H --> J[Book FAISS Index]

    K[User Natural-Language Query] --> L[SBERT Query Embedding]
    L --> M{Selected Content Type}
    I --> N[Movie Similarity Search]
    J --> O[Book Similarity Search]
    M --> N
    M --> O
    N --> P[Optional Genre Filter]
    O --> P
    P --> Q[Top-K Recommendations]
    Q --> R[Streamlit Discover Tab]

    D --> S[Explore Collection]
    E --> S
    S --> R

    R --> T[Successful Search Details]
    T --> U[(SQLite Search History)]
    U --> V[Search History Tab]
```

## Workflow

1. **Data collection:** Load the movie and book CSV datasets.
2. **Preprocessing:** Select relevant metadata, clean descriptions, extract genres, remove duplicate records, and handle missing descriptions.
3. **Embedding generation:** Encode each movie and book description using `all-MiniLM-L6-v2`.
4. **Vector indexing:** Store the normalized embeddings in separate FAISS inner-product indexes.
5. **Query processing:** Encode the user's natural-language description using the same SBERT model.
6. **Similarity retrieval:** Search the selected FAISS index for the nearest plot embeddings.
7. **Genre filtering:** If a genre is selected, retain only results matching that genre.
8. **Presentation:** Display recommendations in the Streamlit Discover tab.
9. **Collection browsing:** Load cleaned CSV metadata and apply title, genre, year, and rating filters in Explore Collection.
10. **History storage:** After a successful semantic search, insert its query details into the local SQLite database. The Search History tab retrieves records associated with the current browser session.

---

## Data Model

The recommendation catalogue and vector-search artifacts are stored separately from the search-history database.

### Catalogue and recommendation data

- **MOVIE:** Movie metadata from the cleaned movie CSV.
- **BOOK:** Book metadata from the cleaned book CSV.
- **MOVIE_EMBEDDING / BOOK_EMBEDDING:** SBERT vectors aligned with their respective cleaned CSV row order.
- **MOVIE_FAISS_INDEX / BOOK_FAISS_INDEX:** Separate saved FAISS indexes for movie and book vectors.
- **GENRE:** Genre labels used for optional filtering.

The movie and book catalogue data is stored in CSV files. Embeddings are stored in NumPy files, and vector indexes are stored in FAISS files. These are not PostgreSQL tables.

### Implemented SQLite table: `search_history`

The application creates this table in `plotfinder_history.db`:

| Column | Type | Purpose |
|---|---|---|
| `id` | INTEGER PRIMARY KEY AUTOINCREMENT | Unique search record |
| `session_id` | TEXT NOT NULL | Identifies the current Streamlit browser session |
| `query` | TEXT NOT NULL | User's natural-language search |
| `category` | TEXT NOT NULL | Films or Books |
| `genre` | TEXT NOT NULL | Selected genre, including All genres |
| `searched_at` | TEXT NOT NULL | Local timezone-aware search timestamp |
| `result_count` | INTEGER NOT NULL | Number of recommendations returned |

An index is created on `(session_id, id DESC)` to support retrieving the newest history records for a session.

**History scope:** The current implementation associates records with a Streamlit session ID. It does not implement user accounts or cross-session identity. The History tab displays up to the latest 100 records for the current session. Clearing history deletes the current session's records.

---

## Technology Stack

| Technology | Usage |
|---|---|
| Python | Core programming language |
| Pandas | Dataset loading, preprocessing, and catalogue filtering |
| NumPy | Embedding array handling |
| Sentence-Transformers | SBERT model and semantic embeddings |
| `all-MiniLM-L6-v2` | Text embedding model |
| FAISS CPU | Vector similarity search |
| Streamlit | Interactive web application |
| SQLite (`sqlite3`) | Local search-history database |
| Mermaid | Architecture diagram |

## Datasets

The project uses two datasets:

| Dataset | Records after preprocessing | Main content |
|---|---:|---|
| TMDB 5000 Movie Dataset | 4,799 movies | Movie titles, plot descriptions, genres, release years, ratings, and popularity |
| Goodreads 10K Extended Dataset | 9,943 books | Book titles, authors, descriptions, genres, publication years, and ratings |

### Selected cleaned fields

**Movies**
- `movie_id`
- `title`
- `description`
- `genres`
- `release_year`
- `rating`
- `popularity`

**Books**
- `book_id`
- `title`
- `author`
- `description`
- `genres`
- `publication_year`
- `rating`

The cleaned datasets are saved as:
- `datasets/cleaned_movies.csv`
- `datasets/cleaned_books.csv`

Use the datasets in accordance with their original source terms and licenses.

## Project Structure

```text
Plot-Based-Movie-Book-Recommender/
│
├── datasets/
│   ├── tmdb_5000_movies.csv
│   ├── books_enriched.csv
│   ├── cleaned_movies.csv
│   └── cleaned_books.csv
│
├── models/
│   ├── movie_embeddings.npy
│   ├── book_embeddings.npy
│   ├── movie_index.faiss
│   └── book_index.faiss
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── src/
│   ├── data_preprocessing.py
│   ├── embedding_generator.py
│   ├── vector_search.py
│   └── recommender.py
│
├── app.py
├── plotfinder_history.db   # Created automatically at runtime; do not commit
├── .gitignore
├── requirements.txt
└── README.md
```

## How It Works

### 1. Data preprocessing

The raw datasets are loaded and reduced to the fields required for recommendation. Descriptions are cleaned, genre values are parsed, duplicate records are removed, and records without usable descriptions are excluded.

### 2. SBERT embeddings

The model `all-MiniLM-L6-v2` converts each description into a **384-dimensional vector**. Embeddings are generated with normalization enabled and saved as NumPy `.npy` files.

### 3. FAISS indexing

Two separate FAISS indexes are created:
- Movie index: **4,799 vectors**, dimension **384**.
- Book index: **9,943 vectors**, dimension **384**.

The implementation uses `IndexFlatIP`. Because the stored embeddings and query embeddings are normalized, inner-product search corresponds to cosine similarity.

### 4. Recommendation

The user's query is encoded with the same SBERT model. The selected FAISS index searches for similar descriptions. Optional genre filtering is applied, and the requested number of results is returned.

**Similarity scores are similarity measurements, not probabilities or guaranteed measures of recommendation quality.**

### 5. Explore Collection

The application loads the appropriate cleaned CSV and filters its metadata by title, genre, year range, and rating order. This browsing feature does not calculate semantic similarity.

### 6. Search History

After a successful recommendation search, the application writes the search details to `plotfinder_history.db` using Python's built-in `sqlite3` module. The Search History tab reads records for the current session and allows that session's records to be cleared.

---

## Installation and Setup

### Prerequisites

- Python 3.10 or a compatible Python version supported by the installed packages.
- `pip`
- The raw movie and book CSV datasets.

### 1. Clone the repository

```bash
git clone https://github.com/Amar377/Plot-Based-Movie-Book-Semantic-Recommender.git
cd Plot-Based-Movie-Book-Recommender
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

SQLite support is provided by Python's standard-library `sqlite3` module, so a separate SQLite package is not required.

### 4. Add the datasets

Place the original CSV files in the `datasets/` directory using these filenames:

```text
tmdb_5000_movies.csv
books_enriched.csv
```

### 5. Generate the cleaned datasets

Run from the project root:

```bash
python src/data_preprocessing.py
```

### 6. Generate embeddings

```bash
python src/embedding_generator.py
```

This downloads/loads the SBERT model and saves the movie and book embeddings under `models/`.

### 7. Build FAISS indexes

```bash
python src/vector_search.py
```

This creates:
- `models/movie_index.faiss`
- `models/book_index.faiss`

### 8. Launch the application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

The application creates `plotfinder_history.db` and its `search_history` table automatically when it starts. The database file is local runtime data and is excluded from Git.

> If the cleaned datasets, embeddings, and FAISS indexes are already present, you can skip the preprocessing, embedding-generation, and indexing steps and launch the application directly.

---

## Example Search

**User query**

```text
A mind-bending science fiction story involving time travel and alternate realities.
```

**Example movie results observed during project testing**

| Movie | Similarity score |
|---|---:|
| Timecrimes | 0.530 |
| Mr. Peabody & Sherman | 0.518 |
| Kate & Leopold | 0.502 |
| Hot Tub Time Machine | 0.497 |
| Dark City | 0.490 |

**Example book results observed during project testing**

| Book | Similarity score |
|---|---:|
| Time and Again (Time, #1) | 0.543 |
| The Time Machine | 0.528 |
| Einstein's Dreams | 0.525 |
| The Time Keeper | 0.497 |
| Black Holes and Baby Universes | 0.491 |

These are example outputs from one test query, not fixed results or a formal evaluation benchmark.

---

## Search History Database

The local SQLite database is named `plotfinder_history.db` and is created in the project root when the application initializes.

To inspect the stored history locally:

```powershell
python -c "import sqlite3; c=sqlite3.connect('plotfinder_history.db'); print(c.execute('SELECT id, category, query, result_count FROM search_history ORDER BY id DESC').fetchall()); c.close()"
```

The database file is excluded from Git because it contains user search records. Do not commit private search history or other local runtime data.

**Deployment note:** The local project-folder SQLite file is suitable for local development and testing. Streamlit Community Cloud does not guarantee persistence of files written to the app's local filesystem across restarts or redeployments. Reliable persistent history in the deployed app requires a separately hosted persistent database. The current session identifier is also not a login identity, so it does not provide cross-session user history.

---

## Evaluation and Testing

The implementation has been tested through:
- Running the preprocessing script and checking the resulting dataset sizes.
- Generating embeddings and verifying their dimensions.
- Creating FAISS indexes and verifying vector counts and dimensions.
- Running sample movie and book recommendation queries.
- Testing the Streamlit interface, content-type selection, genre filtering, and result display.
- Trying different natural-language descriptions.
- Testing Explore Collection filters.
- Verifying that successful searches are inserted into the local SQLite `search_history` table.

### Verified implementation outputs

| Component | Verified output |
|---|---|
| Cleaned movie dataset | 4,799 rows |
| Cleaned book dataset | 9,943 rows |
| Movie embeddings | `(4799, 384)` |
| Book embeddings | `(9943, 384)` |
| Movie FAISS index | 4,799 vectors, dimension 384 |
| Book FAISS index | 9,943 vectors, dimension 384 |
| SQLite search history | Successful local insert and retrieval verified |

This is functional testing; no formal ground-truth relevance benchmark or ranking metric has been reported.

## Limitations

- Recommendation quality depends on the quality and coverage of the source plot descriptions.
- The system can only recommend items present in the supplied datasets.
- Genre filtering depends on the genre labels available in those datasets.
- Similarity scores indicate vector similarity and are not calibrated probabilities.
- Movie and book catalogue data, embeddings, and FAISS indexes are stored in local files.
- Search history is stored in a local SQLite database. Local SQLite file persistence is not guaranteed on Streamlit Community Cloud.
- Search history is scoped to the current Streamlit session; user accounts and cross-session history are not implemented.
- Results have been functionally tested, but a formal offline evaluation against labelled relevance judgments has not been completed.

## Future Improvements

Possible future work, while keeping the current project scope intact:
- Use a hosted persistent database for reliable deployed search-history storage.
- Add authenticated user identities if cross-session personal history is required.
- Evaluate ranking quality using a labelled test set and metrics such as Precision@K or NDCG@K.
- Improve metadata and description coverage.
- Compare SBERT retrieval with a TF-IDF baseline.
- Explore scalable FAISS indexing if the collection grows substantially.

## Acknowledgements

- **Sentence-Transformers** for the `all-MiniLM-L6-v2` embedding model.
- **FAISS** for vector similarity search.
- **TMDB 5000 Movie Dataset** and **Goodreads 10K Extended Dataset** as the project's movie and book data sources.
- **Streamlit** for the interactive application framework.
- **SQLite** for local search-history storage.

---

## Author

**Boyina Amar**

- GitHub: [https://github.com/Amar377](https://github.com/Amar377)
- Project Repository: [Plot-Based Movie & Book Semantic Recommender](https://github.com/Amar377/Plot-Based-Movie-Book-Semantic-Recommender)
