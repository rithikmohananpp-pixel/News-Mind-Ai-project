import streamlit as st
import requests

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# PAGE CONFIG

st.set_page_config(page_title="NewsMind", layout="wide")


# LIGHT THEME STYLE

st.markdown("""
<style>
body {
    background-color: #f5f7fb;
}

.header {
    text-align: center;
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(135deg, #4facfe, #00f2fe);
    color: white;
    box-shadow: 0 4px 20px rgba(0,0,0,0.1);
}

.card {
    border-radius: 15px;
    padding: 15px;
    margin-bottom: 20px;
    background-color: white;
    box-shadow: 0 4px 10px rgba(0,0,0,0.1);
}

.summary-box {
    padding: 20px;
    border-radius: 15px;
    background: linear-gradient(135deg, #e3f2fd, #ffffff);
    color: black;
    box-shadow: 0 4px 10px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)


# HEADER

st.markdown("""
<div class="header">
    <h1>NewsMind</h1>
    <p>Smart News. Simplified.</p>
</div>
""", unsafe_allow_html=True)

#  API KEY
API_KEY = "73e09f6e644c46d2bbbd434236b75fad"



# LOAD MODEL

@st.cache_resource
def load_model():
    model_name = "google/flan-t5-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model

tokenizer, model = load_model()



# FETCH NEWS

def fetch_news(query):
    url = f"https://newsapi.org/v2/everything?q={query}&language=en&sortBy=publishedAt&apiKey={API_KEY}"
    response = requests.get(url)
    data = response.json()

    news_list = []

    for article in data.get("articles", []):
        if article.get("title") and article["title"] != "[Removed]":
            news_list.append({
                "title": article["title"],
                "url": article["url"],
                "image": article["urlToImage"]
            })

    return news_list[:10]



# BUILD DB (RAG)

def build_db(news_list):
    texts = [news["title"] for news in news_list]

    splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    docs = splitter.create_documents(texts)

    embeddings = HuggingFaceEmbeddings()
    db = FAISS.from_documents(docs, embeddings)

    return db



# GENERATE ANSWER

def generate_answer(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

    outputs = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=True,
        temperature=0.7
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)



# FORMAT TITLE

def format_title(query):
    query = query.lower().replace("what is", "").replace("tell me", "")
    query = query.replace("?", "").strip()
    return query.title()



# CATEGORY BUTTONS

col1, col2, col3, col4 = st.columns(4)

query = ""

if col1.button("🤖 AI"):
    query = "AI news"
if col2.button("⚽ Sports"):
    query = "sports news"
if col3.button("💰 Business"):
    query = "business news"
if col4.button("🌍 World"):
    query = "world news"


# SEARCH INPUT

user_query = st.text_input(
    "🔍 Search News",
    placeholder="Try: latest AI news, sports, politics..."
)

if user_query:
    query = user_query



# MAIN OUTPUT

if query:

    title = format_title(query)

    with st.spinner("Fetching news..."):
        news_list = fetch_news(query)

    if len(news_list) == 0:
        st.error("❌ No news found.")
    else:
        st.markdown(f"## 📰 {title}")

        
        # NEWS CARDS
        
        for i, news in enumerate(news_list, 1):

            st.markdown(f"""
            <div class="card">
                <h4>{i}. {news['title']}</h4>
                <a href="{news['url']}" target="_blank">🔗 Read More</a>
            </div>
            """, unsafe_allow_html=True)

            if news["image"]:
                st.image(news["image"], use_container_width=True)

        
        # RAG
        
        db = build_db(news_list)
        docs = db.similarity_search(query, k=3)
        context = " ".join([d.page_content for d in docs])

        prompt = f"""
Summarize the following news into 3 key points.

News:
{context}

Question: {query}

Answer:
"""

        summary = generate_answer(prompt)

        
        # FOR SUMMARY
      
        st.markdown("""
        <div class="summary-box">
            <h3>🧠 AI Summary</h3>
        </div>
        """, unsafe_allow_html=True)

        st.write(summary)