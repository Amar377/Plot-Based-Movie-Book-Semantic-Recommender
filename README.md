# Plot-Based Movie & Book Semantic Recommender

A semantic recommendation system that discovers movies and books from
natural-language plot descriptions, themes, settings, and moods. Instead
of relying only on exact keywords or genre labels, it uses Sentence-BERT
(SBERT) embeddings and FAISS similarity search to find stories with
related meaning.

------------------------------------------------------------------------

## Table of Contents

-   [Project Overview](#project-overview)
-   [Problem Statement](#problem-statement)
-   [Objectives](#objectives)
-   [Key Features](#key-features)
-   [System Architecture](#system-architecture)
-   [Workflow](#workflow)
-   [Conceptual ER Diagram](#conceptual-er-diagram)
-   [Technology Stack](#technology-stack)
-   [Datasets](#datasets)
-   [Project Structure](#project-structure)
-   [How It Works](#how-it-works)
-   [Installation and Setup](#installation-and-setup)
-   [Running the Application](#running-the-application)
-   [Example Search](#example-search)
-   [Evaluation and Testing](#evaluation-and-testing)
-   [Limitations](#limitations)
-   [Future Improvements](#future-improvements)
-   [Acknowledgements](#acknowledgements)

------------------------------------------------------------------------

## Project Overview

**Plot-Based Movie & Book Semantic Recommender** is a content-based
recommendation application that accepts a natural-language description
and returns relevant movies or books.

For example, a user can search:

> A mind-bending science fiction story involving time travel and
> alternate realities.

The system converts the description into a semantic vector and searches
the movie or book plot embeddings for the closest matches.

The project uses: - **Sentence-BERT (`all-MiniLM-L6-v2`)** to generate
384-dimensional semantic embeddings. - **FAISS** to perform similarity
search over the embeddings. - **Streamlit** to provide an interactive
web interface. - **Genre filtering** to optionally narrow the
recommendation results.

## Problem Statement

Traditional movie and book discovery often depends on genre labels,
popularity, ratings, or exact keyword matches. These approaches may fail
to identify stories that have similar plots or themes but use different
words or belong to different genres.

This project addresses that problem by using semantic representations of
plot descriptions. Users can describe the kind of story they want in
their own words and retrieve movies or books with related plot meaning.

## Objectives

1.  Build a unified recommendation experience for movies and books.
2.  Convert plot descriptions into semantic embeddings using SBERT.
3.  Use FAISS to retrieve the most semantically similar items
    efficiently.
4.  Support optional genre-based filtering.
5.  Provide a simple Streamlit interface for natural-language searches.

## Key Features

-   Natural-language plot and mood search.
-   Separate recommendation options for movies and books.
-   SBERT-based semantic understanding of descriptions.
-   FAISS vector similarity search.
-   Optional genre filtering.
-   Adjustable number of recommendation results.
-   Result cards showing available metadata such as title, description,
    genre, year, author, rating, and similarity score.

------------------------------------------------------------------------

## System Architecture

``` mermaid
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
    Q --> R[Streamlit Interface]
```

## Workflow

1.  **Data collection:** Load the movie and book CSV datasets.
2.  **Preprocessing:** Select relevant metadata, clean descriptions,
    extract genres, remove duplicate records, and handle missing
    descriptions.
3.  **Embedding generation:** Encode each movie and book description
    using `all-MiniLM-L6-v2`.
4.  **Vector indexing:** Store the normalized embeddings in separate
    FAISS inner-product indexes.
5.  **Query processing:** Encode the user's natural-language description
    using the same SBERT model.
6.  **Similarity retrieval:** Search the selected FAISS index for the
    nearest plot embeddings.
7.  **Genre filtering:** If a genre is selected, retain only results
    matching that genre.
8.  **Presentation:** Display the top recommendations in the Streamlit
    application.

------------------------------------------------------------------------

## Conceptual ER Diagram

**Important:** The current implementation stores records in CSV files
and embeddings/indexes in local files. It does not use a relational
database, SQL tables, primary-key constraints, or foreign-key
constraints. The following is a **conceptual entity--relationship
model** of the project's data and recommendation domain; it documents
logical relationships rather than an implemented database schema.

``` mermaid
erDiagram
    MOVIE {
        int movie_id
        string title
        string description
        string genres
        int release_year
        float rating
        float popularity
    }

    BOOK {
        int book_id
        string title
        string author
        string description
        string genres
        int publication_year
        float rating
    }

    GENRE {
        string genre_name
    }

    MOVIE_EMBEDDING {
        int movie_id
        vector embedding_384
    }

    BOOK_EMBEDDING {
        int book_id
        vector embedding_384
    }

    MOVIE_FAISS_INDEX {
        string index_file
        int vector_count
        int dimension
    }

    BOOK_FAISS_INDEX {
        string index_file
        int vector_count
        int dimension
    }

    SEARCH_QUERY {
        string query_text
        string content_type
        string selected_genre
        int top_k
    }

    RECOMMENDATION_RESULT {
        int item_id
        float similarity_score
        int rank
    }

    MOVIE ||--o{ MOVIE_EMBEDDING : represented_by
    BOOK ||--o{ BOOK_EMBEDDING : represented_by
    MOVIE }o--o{ GENRE : classified_as
    BOOK }o--o{ GENRE : classified_as
    MOVIE_EMBEDDING }o--|| MOVIE_FAISS_INDEX : indexed_in
    BOOK_EMBEDDING }o--|| BOOK_FAISS_INDEX : indexed_in
    SEARCH_QUERY ||--o{ RECOMMENDATION_RESULT : produces
    MOVIE ||--o{ RECOMMENDATION_RESULT : may_be
    BOOK ||--o{ RECOMMENDATION_RESULT : may_be
```

### Entity descriptions

  -----------------------------------------------------------------------
  Entity                              Purpose
  ----------------------------------- -----------------------------------
  `MOVIE`                             Stores movie metadata and plot
                                      description from the cleaned movie
                                      dataset.

  `BOOK`                              Stores book metadata and plot
                                      description from the cleaned book
                                      dataset.

  `GENRE`                             Represents genre labels used for
                                      optional filtering.

  `MOVIE_EMBEDDING`                   Represents the SBERT vector
                                      generated from a movie description.

  `BOOK_EMBEDDING`                    Represents the SBERT vector
                                      generated from a book description.

  `MOVIE_FAISS_INDEX`                 Represents the saved FAISS index
                                      for movie vectors.

  `BOOK_FAISS_INDEX`                  Represents the saved FAISS index
                                      for book vectors.

  `SEARCH_QUERY`                      Represents a user's
                                      natural-language search and
                                      selected options.

  `RECOMMENDATION_RESULT`             Represents a retrieved item, its
                                      similarity score, and its result
                                      position.
  -----------------------------------------------------------------------

The movie and book embedding rows are aligned with their respective
cleaned CSV row order in the current implementation. The FAISS indexes
are stored separately as local files.

------------------------------------------------------------------------

## Technology Stack

  Technology              Usage
  ----------------------- -----------------------------------------
  Python                  Core programming language
  Pandas                  Dataset loading and preprocessing
  NumPy                   Embedding array handling
  Sentence-Transformers   SBERT model and semantic embeddings
  `all-MiniLM-L6-v2`      Text embedding model
  FAISS CPU               Vector similarity search
  Streamlit               Interactive web application
  Mermaid                 Architecture and conceptual ER diagrams

## Datasets

The project uses two datasets:

  ------------------------------------------------------------------------
  Dataset                Records after preprocessing Main content
  --------------------- ---------------------------- ---------------------
  TMDB 5000 Movie                       4,799 movies Movie titles, plot
  Dataset                                            descriptions, genres,
                                                     release years,
                                                     ratings, and
                                                     popularity

  Goodreads 10K                          9,943 books Book titles, authors,
  Extended Dataset                                   descriptions, genres,
                                                     publication years,
                                                     and ratings
  ------------------------------------------------------------------------

### Selected cleaned fields

**Movies** - `movie_id` - `title` - `description` - `genres` -
`release_year` - `rating` - `popularity`

**Books** - `book_id` - `title` - `author` - `description` - `genres` -
`publication_year` - `rating`

The cleaned datasets are saved as: - `datasets/cleaned_movies.csv` -
`datasets/cleaned_books.csv`

Use the datasets in accordance with their original source terms and
licenses.

## Project Structure

``` text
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
└── README.md
```

## How It Works

### 1. Data preprocessing

The raw datasets are loaded and reduced to the fields required for
recommendation. Descriptions are cleaned, genre values are parsed,
duplicate records are removed, and records without usable descriptions
are excluded.

### 2. SBERT embeddings

The model `all-MiniLM-L6-v2` converts each description into a
**384-dimensional vector**. Embeddings are generated with normalization
enabled and saved as NumPy `.npy` files.

### 3. FAISS indexing

Two separate FAISS indexes are created: - Movie index: **4,799
vectors**, dimension **384**. - Book index: **9,943 vectors**, dimension
**384**.

The implementation uses `IndexFlatIP`. Because the stored embeddings and
query embeddings are normalized, inner-product search corresponds to
cosine similarity.

### 4. Recommendation

The user's query is encoded with the same SBERT model. The selected
FAISS index searches for similar descriptions. Optional genre filtering
is applied, and the requested number of results is returned.

**Similarity scores are similarity measurements, not probabilities or
guaranteed measures of recommendation quality.**

------------------------------------------------------------------------

## Installation and Setup

### Prerequisites

-   Python 3.10 or a compatible Python version supported by the
    installed packages.
-   `pip`
-   The raw movie and book CSV datasets.

### 1. Clone the repository

``` bash
git clone https://github.com/Amar377/Plot-Based-Movie-Book-Semantic-Recommender.git
cd Plot-Based-Movie-Book-Recommender
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

``` powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

``` bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

``` bash
pip install pandas numpy sentence-transformers faiss-cpu streamlit
```

### 4. Add the datasets

Place the original CSV files in the `datasets/` directory using these
filenames:

``` text
tmdb_5000_movies.csv
books_enriched.csv
```

### 5. Generate the cleaned datasets

Run from the project root:

``` bash
python src/data_preprocessing.py
```

### 6. Generate embeddings

``` bash
python src/embedding_generator.py
```

This downloads/loads the SBERT model and saves the movie and book
embeddings under `models/`.

### 7. Build FAISS indexes

``` bash
python src/vector_search.py
```

This creates: - `models/movie_index.faiss` - `models/book_index.faiss`

### 8. Launch the application

``` bash
streamlit run app.py
```

Open the local URL printed by Streamlit, usually
`http://localhost:8501`.

> If the cleaned datasets, embeddings, and FAISS indexes are already
> present, you can skip the preprocessing, embedding-generation, and
> indexing steps and launch the application directly.

------------------------------------------------------------------------

## Example Search

**User query**

``` text
A mind-bending science fiction story involving time travel and alternate realities.
```

**Example movie results observed during project testing**

  Movie                     Similarity score
  ----------------------- ------------------
  Timecrimes                           0.530
  Mr. Peabody & Sherman                0.518
  Kate & Leopold                       0.502
  Hot Tub Time Machine                 0.497
  Dark City                            0.490

**Example book results observed during project testing**

  Book                               Similarity score
  -------------------------------- ------------------
  Time and Again (Time, #1)                     0.543
  The Time Machine                              0.528
  Einstein's Dreams                             0.525
  The Time Keeper                               0.497
  Black Holes and Baby Universes                0.491

These are example outputs from one test query, not fixed results or a
formal evaluation benchmark.

------------------------------------------------------------------------

## Evaluation and Testing

The implementation was tested through: - Running the preprocessing
script and checking the resulting dataset sizes. - Generating embeddings
and verifying their dimensions. - Creating FAISS indexes and verifying
vector counts and dimensions. - Running sample movie and book
recommendation queries. - Testing the Streamlit interface, content-type
selection, genre filtering, and result display. - Trying different
natural-language descriptions.

### Verified implementation outputs

  Component               Verified output
  ----------------------- ------------------------------
  Cleaned movie dataset   4,799 rows
  Cleaned book dataset    9,943 rows
  Movie embeddings        `(4799, 384)`
  Book embeddings         `(9943, 384)`
  Movie FAISS index       4,799 vectors, dimension 384
  Book FAISS index        9,943 vectors, dimension 384

This is functional testing; no formal ground-truth relevance benchmark
or ranking metric has been reported.

## Limitations

-   Recommendation quality depends on the quality and coverage of the
    source plot descriptions.
-   The system can only recommend items present in the supplied
    datasets.
-   Genre filtering depends on the genre labels available in those
    datasets.
-   Similarity scores indicate vector similarity and are not calibrated
    probabilities.
-   The current project uses local CSV, NumPy, and FAISS files rather
    than a database-backed storage layer.
-   No user accounts, personal recommendation history, or feedback-based
    learning are implemented.
-   Results have been functionally tested, but a formal offline
    evaluation against labelled relevance judgments has not been
    completed.

## Future Improvements

Possible future work, while keeping the current project scope intact: -
Evaluate ranking quality using a labelled test set and metrics such as
Precision@K or NDCG@K. - Improve metadata and description coverage. -
Compare SBERT retrieval with a TF-IDF baseline. - Explore scalable FAISS
indexing if the collection grows substantially.

## Acknowledgements

-   **Sentence-Transformers** for the `all-MiniLM-L6-v2` embedding
    model.
-   **FAISS** for efficient vector similarity search.
-   **TMDB 5000 Movie Dataset** and **Goodreads 10K Extended Dataset**
    as the project's movie and book data sources.
-   **Streamlit** for the interactive application framework.

------------------------------------------------------------------------

## Author

**Boyina Amar**

Add your GitHub profile and repository links here:

-   GitHub: `https://github.com/Amar377`
-   Project Repository: `https://github.com/Amar377/Plot-Based-Movie-Book-Semantic-Recommender.git`
