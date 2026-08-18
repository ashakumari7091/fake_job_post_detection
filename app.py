import gradio as gr
import joblib
import pandas as pd
import spacy

# =========================
# Load model
# =========================
model = joblib.load("svm_model.pkl")

# =========================
# Load NLP model
# =========================
nlp = spacy.load("en_core_web_sm")

# =========================
# Preprocessing
# =========================
def lower_replace(series):
    output = series.str.lower()
    output = output.str.replace(r'\[.*?\]', '', regex=True)
    output = output.str.replace(r'[^\w\s]', '', regex=True)
    return output

def token_lemma_nonstop(text):
    doc = nlp(text)
    output = [token.lemma_ for token in doc if not token.is_stop]
    return " ".join(output)

def clean(series):
    output = lower_replace(series)
    output = output.apply(token_lemma_nonstop)
    return output

# =========================
# Prediction function
# =========================
def predict_job(description, requirements, company_profile, benefits):

    # Step 1: Create dataframe
    df = pd.DataFrame({
        "clean_description": [description],
        "clean_requirements": [requirements],
        "clean_company_profile": [company_profile],
        "clean_benefits": [benefits]
    })

    # Step 2: Clean each column
    for col in df.columns:
        df[col] = clean(df[col])

    # Step 3: Combine (IMPORTANT - must match training)
    df["combined_text"] = (
        df["clean_description"] + " " +
        df["clean_requirements"] + " " +
        df["clean_company_profile"] + " " +
        df["clean_benefits"]
    )

    # Step 4: Predict using combined text
    pred = model.predict(df["combined_text"])[0]

    # Optional probability (if model supports it)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(df["combined_text"])[0][1]
        if pred == 1:
            return f"🚨 Fake Job (confidence: {proba:.2f})"
        else:
            return f"✅ Real Job (confidence: {1-proba:.2f})"
    
    # fallback
    return "🚨 Fake Job" if pred == 1 else "✅ Real Job"

# =========================
# Gradio UI
# =========================
interface = gr.Interface(
    fn=predict_job,
    inputs=[
        gr.Textbox(label="Job Description", lines=4),
        gr.Textbox(label="Requirements", lines=3),
        gr.Textbox(label="Company Profile", lines=3),
        gr.Textbox(label="Benefits", lines=2)
    ],
    outputs="text",
    title="Fake Job Detection System",

    examples=[
        # 🔴 Fake Job Example
        [
            "Work from home opportunity! Earn ₹5000 daily by completing simple online tasks. Limited seats available.",
            "No experience required. Anyone can apply. Must start immediately.",
            "Global online earning platform helping people achieve financial freedom.",
            "High income potential, flexible hours, instant joining."
        ],

        # 🟢 Real Job Example
        [
            "We are hiring a Backend Software Engineer to build scalable APIs using Python and Django.",
            "2+ years experience in Python, REST APIs, SQL, and version control systems like Git.",
            "Established IT services company working with banking and healthcare clients.",
            "Health insurance, paid leave, flexible hours, performance bonuses."
        ]
    ]
)

# =========================
# Run app
# =========================
if __name__ == "__main__":
    interface.launch(inbrowser=True)