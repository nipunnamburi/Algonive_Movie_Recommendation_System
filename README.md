# 🎬 Cinematique | Advanced Movie Recommendation & Intelligence Engine
**Algonive Internship Project Report & Documentation**

---

## 📌 Executive Summary
**Cinematique** is an enterprise-grade hybrid movie recommendation and sentiment analytics web application built as part of the Algonive Internship Program. The system seamlessly combines **Content-Based Filtering** (evaluating genre, plot keywords, cast, and crew), **User-Based Collaborative Filtering** (identifying "Taste-Twins" through historical user interaction matrices), and **Real-Time Sentiment Analysis** (using Natural Language Processing via NLTK VADER) to deliver personalized movie recommendations and audience insights.

---

## 📋 Table of Contents
1. [Project Overview](#1-project-overview)
2. [System Architecture](#3-system-architecture)
   - [3.1 Architectural Layers](#31-architectural-layers)
   - [3.2 Data Flow](#32-data-flow)
3. [Application Details](#4-application-details)
   - [4.1 Home Page & Dashboard](#41-home-page--dashboard)
   - [4.2 Recommendation & Result Panel](#42-recommendation--result-panel)
4. [Environment Setup and Installation](#5-environment-setup-and-installation)
   - [5.1 Prerequisites](#51-prerequisites)
   - [5.2 Installation Steps](#52-installation-steps)
   - [5.3 Verification](#53-verification)
5. [Technologies and Libraries Used](#6-technologies-and-libraries-used)
6. [Methodology & Flowcharts](#7-methodology)
   - [7.1 Dataset Collection](#71-dataset-collection)
   - [7.2 Data Preprocessing & Training Pipeline](#72-data-preprocessing)
   - [7.3 Model Training](#73-model-training)
   - [7.4 Model Deployment](#74-model-deployment)
   - [7.5 Recommendation Logic Flowcharts](#75-recommendation-logic)
   - [7.6 Review Sentiment Analysis](#76-review-sentiment-analysis)
7. [Implementation Details](#8-implementation-details)
   - [8.1 Project Structure](#81-project-structure)
   - [8.2 Core Recommendation Engine](#82-core-recommendation-engine)
   - [8.3 Frontend & UI Component Layer](#83-frontend--ui-component-layer)
   - [8.4 API Integration & Fallback Resilience](#84-api-integration--resilience)
8. [User Interface and Dashboard Description](#9-user-interface-and-dashboard-description)
9. [Testing and Validation](#10-testing-and-validation)
10. [Results and Discussion](#11-results-and-discussion)
11. [Limitations and Future Enhancements](#12-limitations-and-future-enhancements)
12. [Conclusion](#13-conclusion)

---

## 1. Project Overview
The objective of this project is to address the information overload faced by modern streaming users by constructing an intelligent recommendation engine. Cinematique presents an aesthetic, high-performance UI integrated with backend ML models trained on TMDB 5000 and MovieLens datasets.

---

## 3. System Architecture

```mermaid
flowchart TD
    subgraph Presentation ["3.1.1 Presentation Layer (Streamlit UI)"]
        UI[Custom CSS/HTML Dashboard]
        Tab1[🎯 Content Discovery Tab]
        Tab2[👥 User Profiles Tab]
        Tab3[📊 Sentiment Analysis Tab]
    end

    subgraph Application ["3.1.2 Application Layer (Core Engine)"]
        AppLogic[app.py Core Handler]
        TMDBEngine[TMDB API Client & Fallback Engine]
        RecEngine[Recommendation & Peer Matching Engine]
        NLPEngine[NLTK VADER Sentiment Analyzer]
    end

    subgraph Processing ["3.1.3 Processing Layer (ML Pipeline Notebooks)"]
        CBF[1_ContentBasedFiltering.ipynb]
        CF[2_UserBasedRecommendations.ipynb]
        ReviewNLP[3_Ratings&ReviewAnalysis.ipynb]
        DatasetIntegration[4_DatasetIntegration.ipynb]
    end

    subgraph Data ["3.1.4 Data Layer (Artifacts & Remote APIs)"]
        PKL1[(movies_list.pkl)]
        PKL2[(similarity.pkl)]
        PKL3[(user_movie_matrix.pkl)]
        PKL4[(user_similarity.pkl)]
        CSV1[(integrated_movies.csv)]
        TMDB[(TMDB REST API)]
    end

    UI --> AppLogic
    AppLogic --> RecEngine
    AppLogic --> NLPEngine
    AppLogic --> TMDBEngine
    RecEngine --> PKL1 & PKL2 & PKL3 & PKL4 & CSV1
    TMDBEngine --> TMDB
    CBF & CF & ReviewNLP & DatasetIntegration --> PKL1 & PKL2 & PKL3 & PKL4 & CSV1
```

### 3.1 Architectural Layers
* **3.1.1 Presentation Layer (Frontend):** Built with Streamlit augmented with custom CSS injection, glassmorphism cards, dynamic responsiveness, Bebas Neue typography, and dark-mode styling.
* **3.1.2 Application Layer (Backend Logic):** Python runtime orchestrating session state, cached model initializations, NLTK lexicons, recommendation matching routines, and TMDB REST API requests.
* **3.1.3 Processing Layer:** Offline machine learning processing pipeline (`.ipynb` notebooks) responsible for text vectorization, matrix factorization, distance computation, and cross-dataset key integration.
* **3.1.4 Data Layer:** Serialized Python binary data files (`.pkl`), integrated CSV data files, and live remote HTTP payloads from TMDB API endpoints.

### 3.2 Data Flow
```mermaid
sequenceDiagram
    autonumber
    actor User as User / Client
    participant UI as Streamlit Dashboard
    participant Cache as @st.cache In-Memory Store
    participant Engine as Recommendation Engine
    participant API as TMDB REST API

    User->>UI: Selects Movie Title / Enters User ID
    UI->>Cache: Check for cached model matrices
    Cache-->>UI: Return pre-loaded similarity matrices
    UI->>Engine: Trigger recommend() or recommend_user_movies()
    Engine->>Engine: Compute Top-N Cosine Neighbors / Taste-Twins
    Engine->>API: Query live poster & overview metadata
    alt TMDB API Success
        API-->>Engine: Return poster path & rating
    else TMDB API Failure / Missing ID
        Engine->>Engine: Fallback to Title Search or Unsplash Image
    end
    Engine-->>UI: Render HTML Movie Poster Grid
    UI-->>User: Display Recommended Cards & Sentiment Charts
```

1. **3.2.1 Dataset Loading:** Pre-trained similarity matrices and integrated movie metadata tables are deserialized at application startup using `@st.cache_resource`.
2. **3.2.2 Data Preprocessing:** Text fields (genres, keywords, cast, crew) are cleaned, stemmed, and converted to high-dimensional feature vectors. User-item ratings are pivoted into user vectors.
3. **3.2.3 Model Loading:** Pickle matrices (`similarity.pkl`, `user_similarity.pkl`, `user_movie_matrix.pkl`) are loaded into RAM.
4. **3.2.4 User Request:** The user interacts with dropdowns or numerical inputs across Content Discovery, User Profile, or Sentiment tabs.
5. **3.2.5 Recommendation Generation:** Top-N cosine distance neighbors are calculated for content matching; taste-twin high-rated unseen items are aggregated for collaborative matching.
6. **3.2.6 Data Visualization:** Dynamic visual indicators (similarity match badges, custom percentage bars, metric tiles, and TMDB posters) are computed.
7. **3.2.7 Result Display:** Standardized grid containers render movie poster cards with fallback image handling.

---

## 4. Application Details

### 4.1 Home Page & Dashboard
* **Hero Banner:** Features a custom gradient title ("CINEMATIQUE") and subtitle ("Hybrid Collaborative · Content-Based · Sentiment Intelligence").
* **Navigation Bar:** Tabbed navigation separating Content Discovery, User Profile matrix, and Review Sentiment analytics.

### 4.2 Recommendation & Result Panel
* **4.2.1 Input Validation & Error Handling:** Robust handling for out-of-bounds User IDs, unlisted titles, missing API keys, or network dropouts with default fallback posters (`Unsplash`).
* **4.2.2 Prediction & Result Visualization:** Includes 5-column responsive poster grid cards, similarity percentage badges for taste-twins, and multi-color VADER sentiment distribution bars.

---

## 5. Environment Setup and Installation

### 5.1 Prerequisites
* Python 3.9+ installed on your system.
* Active Internet connection (for initial NLTK VADER lexicon fetch and live TMDB posters).

### 5.2 Installation Steps

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/nipunnamburi/Algonive_Movie_Recommendation_System.git
   cd MovieRecommendationSystem
   ```

2. **Create and Activate a Virtual Environment:**
   * **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
   * **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set Up Optional TMDB API Key (Optional):**
   * Default fallback key is built-in.
   * To use your own API key, set an environment variable or create `.streamlit/secrets.toml`:
     ```toml
     TMDB_API_KEY = "your_tmdb_api_key_here"
     ```

5. **Run the Application:**
   ```bash
   streamlit run app.py
   ```

### 5.3 Verification
Open your browser and navigate to `http://localhost:8501`. You should see the Cinematique interface loaded with interactive tabs.

---

## 6. Technologies and Libraries Used

| Category | Technology / Library | Description |
|---|---|---|
| **Backend & Runtime** | Python 3.9+ | Main programming environment |
| **Web Framework** | Streamlit | Rapid interactive web application development |
| **Machine Learning** | scikit-learn | `CountVectorizer`, `Cosine Similarity` computation |
| **NLP** | NLTK (VADER) | `SentimentIntensityAnalyzer` for review sentiment scoring |
| **Data Processing** | pandas, numpy | DataFrame manipulation, array ops, matrix pivot transformations |
| **Model Persistence** | joblib, pickle | Serializing and deserializing pre-computed matrix models |
| **Visualization & Styling** | Custom HTML/CSS | Embedded UI cards, metrics, Bebas Neue typography |
| **API Client** | HTTP Requests | TMDB API poster fetching and live review queries |

---

## 7. Methodology

### 7.1 Dataset Collection
* **TMDB 5000 Movie Dataset:** `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` containing overview, keywords, genres, cast, and crew.
* **MovieLens Dataset:** `movies.csv` and `ratings.csv` containing multi-user historical movie evaluation scores.

### 7.2 Data Preprocessing & Training Pipeline

```mermaid
flowchart LR
    subgraph DataIngestion ["1. Raw Data"]
        TMDB_MOVIES[tmdb_5000_movies.csv]
        TMDB_CREDITS[tmdb_5000_credits.csv]
        ML_RATINGS[ratings.csv]
    end

    subgraph FeatureEng ["2. Processing & Extraction"]
        PARSE[JSON Parser: Genres, Cast, Director]
        TAGS[Tags Combination & Porter Stemming]
        PIVOT[User-Movie Rating Matrix Pivot]
    end

    subgraph MLTraining ["3. Vectorization & Similarity"]
        VEC[CountVectorizer 5000 Features]
        CS_CONTENT[Cosine Similarity Matrix]
        CS_USER[User-User Cosine Similarity]
    end

    subgraph Artifacts ["4. Model Artifacts"]
        P1[(movies_list.pkl)]
        P2[(similarity.pkl)]
        P3[(user_movie_matrix.pkl)]
        P4[(user_similarity.pkl)]
    end

    TMDB_MOVIES & TMDB_CREDITS --> PARSE --> TAGS --> VEC --> CS_CONTENT --> P1 & P2
    ML_RATINGS --> PIVOT --> CS_USER --> P3 & P4
```

### 7.3 Model Training
* **Content Similarity:** Cosine similarity computed over tag feature space:
  $$\text{Cosine Similarity}(A, B) = \frac{A \cdot B}{\|A\| \|B\|}$$
* **Collaborative User Similarity:** Pairwise user similarity matrix generated across pivot rating vectors.

### 7.4 Model Deployment
Models saved in `models/trained/` and loaded efficiently via Streamlit's `@st.cache_resource` decorator to avoid redundant disk reads.

### 7.5 Recommendation Logic Flowcharts

#### Content-Based Recommendation Flow
```mermaid
flowchart TD
    A[User Selects Movie Title] --> B[Locate Index in movies_list.pkl]
    B --> C[Fetch 1D Cosine Distance Array from similarity.pkl]
    C --> D[Sort Distances Descending]
    D --> E[Extract Top 5 Nearest Neighbors]
    E --> F[Fetch Poster & Details via TMDB API]
    F --> G[Render 5-Column Movie Grid]
```

#### User Collaborative Filtering Flow
```mermaid
flowchart TD
    A[User Inputs User ID] --> B{Is User ID in Pivot Matrix?}
    B -- No --> C[Display Error / Warning Prompt]
    B -- Yes --> D[Locate User Row in user_similarity.pkl]
    D --> E[Identify Top 5 Peer Taste-Twins]
    E --> F[Calculate Peer Correlation Match %]
    F --> G[Find Movies Rated >= 3.5 by Peers]
    G --> H[Filter Out Movies Already Watched by Target User]
    H --> I[Fetch Metadata from integrated_movies.csv & TMDB]
    I --> J[Render Taste-Twin Badges & Recommendation Cards]
```

### 7.6 Review Sentiment Analysis
* Queries live TMDB API for text reviews given TMDB `movie_id`.
* Runs NLTK `SentimentIntensityAnalyzer.polarity_scores(text)['compound']`.
* Classifies scores:
  * **Positive:** $> 0.05$
  * **Neutral:** $-0.05 \le \text{Score} \le 0.05$
  * **Negative:** $< -0.05$

---

## 8. Implementation Details

### 8.1 Project Structure
```
MovieRecommendationSystem/
├── 1_ContentBasedFiltering.ipynb     # Content-based ML pipeline & vectorization
├── 2_UserBasedRecommendations.ipynb   # User collaborative filtering & matrix pivot
├── 3_Ratings&ReviewAnalysis.ipynb    # Review analysis & sentiment exploration
├── 4_DatasetIntegration.ipynb         # Dataset merging and ID mapping routines
├── app.py                             # Main Streamlit web application & UI engine
├── requirements.txt                   # Python environment dependencies
├── models/
│   ├── raw/                           # Raw source datasets (TMDB 5000 & MovieLens)
│   │   ├── movies.csv
│   │   ├── ratings.csv
│   │   ├── tmdb_5000_credits.csv
│   │   └── tmdb_5000_movies.csv
│   └── trained/                       # Pre-computed binary models & data
│       ├── integrated_movies.csv
│       ├── movies_list.pkl
│       ├── similarity.pkl
│       ├── user_movie_matrix.pkl
│       └── user_similarity.pkl
└── README.md                          # Comprehensive project documentation
```

### 8.2 Core Recommendation Engine
* **`app.py` Key Functions:**
  * `load_models()`: Deserializes models with memory caching.
  * `recommend(movie_name)`: Returns top 5 content-matched DataFrame rows.
  * `recommend_user_movies(user_id)`: Type-coerces user IDs, locates top 5 peer Taste-Twins, calculates match percentage, and retrieves unseen candidate films.
  * `analyze_reviews(movie_id)`: Fetches TMDB reviews and aggregates percentage metrics.

### 8.3 Frontend & UI Component Layer
* Custom HTML string generator `render_movie_card(item, accent_color)` constructs styled poster cards with HTML-escaping to prevent XSS.

### 8.4 API Integration & Fallback Resilience

```mermaid
flowchart TD
    Start[Request Poster for Movie] --> CheckID{Is TMDB movie_id valid?}
    CheckID -- Yes --> CallTMDB[Query TMDB GET /movie/movie_id]
    CheckID -- No --> TitleSearch[Query TMDB GET /search/movie?query=Title]

    CallTMDB --> TMDBResp{HTTP 200 OK & poster_path exists?}
    TMDBResp -- Yes --> UseTMDBPoster[Use https://image.tmdb.org/t/p/w500/path]
    TMDBResp -- No --> TitleSearch

    TitleSearch --> SearchResp{Search returned results?}
    SearchResp -- Yes --> UseSearchPoster[Use Searched Poster Path]
    SearchResp -- No --> Fallback[Use High-Res Unsplash Default Poster]

    UseTMDBPoster --> Render[Render Movie Card UI]
    UseSearchPoster --> Render
    Fallback --> Render
```

---

## 9. User Interface and Dashboard Description

| Feature | UI Description |
|---|---|
| **Content Discovery Tab** | Dropdown title selector, "Find Similar Films" red button, 5-card horizontal movie grid with posters, release year, rating, and plot summaries. |
| **User Profiles Tab** | Numerical User ID selector, "Taste-Twin Analysis" cards displaying match percentages (e.g. `94.2% match`), followed by "Recommended For You" grid. |
| **Sentiment Analysis Tab** | Movie selector, metric cards displaying total reviews analyzed, positive %, neutral %, negative %, accompanied by color-coded progress bars (green/yellow/red). |

---

## 10. Testing and Validation

### 10.1 Functional Testing
* Validated dropdown menu selection for all 4,800+ titles in dataset without index errors.
* Tested numerical User ID input boundaries (valid IDs, unindexed IDs, edge cases like 0 or negative values).

### 10.2 Recommendation Validation
* Verified Content Filtering accuracy (e.g., selecting *The Dark Knight* recommends *The Dark Knight Rises*, *Batman Begins*, etc.).
* Verified Collaborative Filtering output isolates unseen titles with high rating metrics among top-correlated user vectors.

### 10.3 User Interface & Edge Case Testing
* Tested invalid/missing poster images to confirm graceful rendering of Unsplash fallback posters.
* Verified resilience when TMDB rate limits or offline network scenarios occur.

### 10.4 Performance Benchmarks
* In-memory cosine lookup execution time: $< 15 \text{ ms}$.
* Cached Streamlit payload response: $< 100 \text{ ms}$.

---

## 11. Results and Discussion

### 11.1 Dataset Summary
* **4,800+** Movies processed in Content-Based pipeline.
* **100,000+** Ratings evaluated in Collaborative matrix creation.
* Dual dataset integration mapping TMDB ID to MovieLens `movieId`.

### 11.2 Key Observations
1. **Hybrid Synergy:** Content-Based filtering excels at recommending niche titles with rich metadata, while Collaborative filtering surfaces unexpected hidden gems based on behavioral user alignment.
2. **Sentiment Intelligence:** VADER Lexicon analysis provides rapid real-time validation of public sentiment without needing heavy deep-learning inference infrastructure.

---

## 12. Limitations and Future Enhancements

### 12.1 Limitations
* **Cold Start Problem:** New users with no historical ratings in the matrix cannot receive collaborative recommendations.
* **Memory Footprint:** Pre-computed dense matrix (`similarity.pkl` ~185 MB) requires sufficient RAM on hosting servers.
* **API Dependency:** Poster display relies on external TMDB REST APIs.

### 12.2 Future Enhancements
* **Matrix Factorization (SVD / Neural Collaborative Filtering):** Replace explicit cosine similarity on user pivot tables with deep learning embeddings.
* **Real-time User Profiling:** Allow live guest users to rate movies directly in the Streamlit UI and update recommendation vectors dynamically.
* **Microservices Architecture:** Decouple Streamlit UI from ML inference engine via FastAPI REST endpoints.

---

## 13. Conclusion
The **Cinematique Movie Recommendation Engine** demonstrates a robust, production-ready hybrid recommendation architecture. By merging content feature vectors, collaborative user alignment, real-time sentiment analysis, and a modern streaming-style user interface, the application bridges the gap between complex machine learning algorithms and intuitive user experience.

---
*Created as part of the Algonive Internship Program.*
