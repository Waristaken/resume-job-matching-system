import streamlit as st
import pandas as pd
import string
import nltk
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ------------------------------
#  Setup
# ------------------------------
nltk.download('stopwords')
stop_words = set(nltk.corpus.stopwords.words('english'))

# Load jobs dataset
df = pd.read_csv("resume sorting dataset.csv")

# Clean text function
def clean_text(text):
    if pd.isnull(text):
        return ""
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# Clean job descriptions
df['cleaned_description'] = df['Skills/Description'].apply(clean_text)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1,2))
job_tfidf = vectorizer.fit_transform(df['cleaned_description'])

# ------------------------------
#  Streamlit App UI
# ------------------------------
st.title("Resume–Job Matching")
st.write("Upload one or more resumes (PDFs) to find the top job matches.")

uploaded_files = st.file_uploader(
    "Upload your resume PDFs",
    type="pdf",
    accept_multiple_files=True
)

# ------------------------------
#  Process Resumes
# ------------------------------
if uploaded_files:
    all_results_for_csv = []

    for uploaded_file in uploaded_files:
        # Extract text from PDF
        text = ""
        with pdfplumber.open(uploaded_file) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    text += extracted + " "

        # Clean and vectorize resume
        resume_cleaned = clean_text(text)
        resume_tfidf = vectorizer.transform([resume_cleaned])

        # Similarity calculation
        similarity_scores = cosine_similarity(resume_tfidf, job_tfidf)
        top_indices = similarity_scores[0].argsort()[::-1][:5]

        resume_results = []

        for rank, idx in enumerate(top_indices, 1):
            row = {
                "Rank": rank,
                "Job_Role": df.iloc[idx]['Job_Role'],
                "Company": df.iloc[idx]['Company'],
                "Location": df.iloc[idx]['Location'],
                "Similarity_Score": round(similarity_scores[0][idx], 4),
                "Job_Skills": df.iloc[idx]['Skills/Description'][:150] + "..."
            }

            resume_results.append(row)

            # For CSV
            all_results_for_csv.append({
                "Resume": uploaded_file.name,
                **row
            })

        # ------------------------------
        #  DISPLAY SEPARATE TABLE
        # ------------------------------
        st.markdown(f"## JOB MATCHING: {uploaded_file.name}")
        resume_df = pd.DataFrame(resume_results)
        st.dataframe(resume_df, use_container_width=True)
        st.divider()

    # ------------------------------
    #  DOWNLOAD CSV (ALL RESULTS)
    # ------------------------------
    final_df = pd.DataFrame(all_results_for_csv)
    csv = final_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download CSV of All Resume Matches",
        data=csv,
        file_name="resume_job_matches.csv",
        mime="text/csv"
    )
