import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# 1. Page Configuration (Wide layout professional)
st.set_page_config(page_title="Netflix AI 2026", layout="wide")

# 2. Stylish Header
st.markdown("<h1 style='text-align: center; color: #E50914; font-family: Helvetica;'>🎬 NETFLIX AI RECOMMENDER</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Discover movies based on story similarity using NLP.</p>", unsafe_allow_html=True)

# 3. Data Loading (Aapka 30 movies wala dataset)
@st.cache_data 
def load_data():
    data = {
        'title': [
            'Stranger Things', 'The Night Agent', 'Wednesday', 'The Crown', 'Dark',
            '1899', 'Extraction', 'Red Notice', 'Squid Game', 'Money Heist',
            'Bridgerton', 'The Witcher', 'Black Mirror', 'Cobra Kai', 'The Sandman',
            'Emily in Paris', 'Ozark', 'The Umbrella Academy', 'Manifest', 'Lucifer',
            'Dhurandhar', 'The Rip', 'The Lincoln Lawyer', 'Jurassic World Rebirth', 
            'Heeramandi', 'IC 814', 'Amar Singh Chamkila', 'Do Patti', 'Sector 36', 'Kottai'
        ],
        'description': [
            'Supernatural mystery with kids and monsters in 80s Indiana.',
            'FBI agent in White House basement finds a deadly conspiracy.',
            'Wednesday Addams investigates a murder mystery at school.',
            'Political rivalries and romance of Queen Elizabeth II reign.',
            'Time travel saga set in a mysterious German town.',
            'Immigrants on a ship encounter a nightmare on the open sea.',
            'Mercenary rescues the kidnapped son of a crime lord.',
            'FBI profiler and art thief team up to catch a crook.',
            'People play deadly children games for a huge cash prize.',
            'Mastermind plans the biggest bank heist in history.',
            'Lust and betrayal in the Regency era of England.',
            'Solitary monster hunter Geralt finds his place in the world.',
            'Anthology series about twisted high-tech near future.',
            'Karate rivals face off decades after the big tournament.',
            'The King of Dreams journeys to find what was stolen.',
            'American marketing executive finds a dream job in Paris.',
            'Financial advisor moves family to Ozarks for money laundering.',
            'Estranged siblings with powers reunite to solve secrets.',
            'A plane reappears five years after taking off mysteriously.',
            'The devil moves to Los Angeles because he is bored of hell.',
            'High-stakes action thriller about a secret mission.',
            'Psychological thriller about a deep-sea mystery.',
            'Legal drama following a lawyer who works from his car.',
            'New era of dinosaurs and humans coexisting on earth.',
            'Epic series about the lives of courtesans in old India.',
            'Thriller based on a real-life flight hijacking incident.',
            'True story of the original rockstar of Punjab.',
            'Mystery thriller set in North India featuring twins.',
            'Gritty crime thriller inspired by true events in a town.',
            'Action drama about a gang war in a small city.'
        ]
    }
    df = pd.DataFrame(data)
    
    # Adding Poster Links
    default_poster = 'https://images.unsplash.com/photo-1574375927938-d5a98e8ffe85?q=80&w=500&auto=format&fit=crop'
    df['poster'] = default_poster
    
    # Specific Posters for better look
    df.loc[df['title'] == 'Stranger Things', 'poster'] = 'https://m.media-amazon.com/images/M/MV5BMWRiSGFlYjctYmI2ZC00MGVlLTlhMjctMjU4YmMyNWRhZmM2XkEyXkFqcGdeQXVyMTUyMTUzNjQ0._V1_.jpg'
    df.loc[df['title'] == 'Wednesday', 'poster'] = 'https://m.media-amazon.com/images/M/MV5BMjhkYzM1N2MtZGE1YS00NGU1LWEyN2ItMTYyZGRhYmI1ZTVmXkEyXkFqcGdeQXVyMTM1NjM2ODg1._V1_.jpg'
    df.loc[df['title'] == 'Dark', 'poster'] = 'https://m.media-amazon.com/images/M/MV5BMmIwZDMyYWUtNTU0AS00ZmEwLTg1NmEtZTk5MDdmY2UyYjMwXkEyXkFqcGdeQXVyMTEyMjM2NDc2._V1_.jpg'
    
    return df

df = load_data()

# 4. Machine Learning Logic (NLP)
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['description'])
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# 5. UI - Dropdown and Buttons
st.write("---")
selected_movie = st.selectbox("Search or select a movie you liked:", df['title'].values)

if st.button('Get AI Recommendations'):
    idx = df[df['title'] == selected_movie].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    st.write(f"### Because you watched **{selected_movie}**:")
    
    # Display in 3 Columns
    cols = st.columns(3)
    
    for i in range(1, 4):
        movie_idx = sim_scores[i][0]
        with cols[i-1]:
            st.image(df.iloc[movie_idx]['poster'], use_container_width=True)
            st.success(f"**{df.iloc[movie_idx]['title']}**")
            st.caption(df.iloc[movie_idx]['description'])

# Sidebar Info
st.sidebar.header("About this Project")
st.sidebar.info("This app uses TF-IDF Vectorization and Cosine Similarity to find movies with similar plot descriptions.")
st.sidebar.write("Created by a Self-Taught ML Engineer 🚀")