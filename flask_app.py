import os
import io
import time
import datetime
from flask import Flask, request, jsonify, render_template_string
from pdfminer3.layout import LAParams
from pdfminer3.pdfpage import PDFPage
from pdfminer3.pdfinterp import PDFResourceManager, PDFPageInterpreter
from pdfminer3.converter import TextConverter
import nltk

# Ensure pafy uses internal backend (yt-dlp)
os.environ.setdefault("PAFY_BACKEND", "internal")

# Configure NLTK to use a project-local data directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NLTK_DIR = os.path.join(BASE_DIR, "nltk_data")
os.makedirs(NLTK_DIR, exist_ok=True)
if NLTK_DIR not in nltk.data.path:
    nltk.data.path.append(NLTK_DIR)

# Download only missing NLTK resources
_RESOURCE_MAP = {
    'stopwords': 'corpora/stopwords',
    'punkt': 'tokenizers/punkt',
    'averaged_perceptron_tagger': 'taggers/averaged_perceptron_tagger',
    'maxent_ne_chunker': 'chunkers/maxent_ne_chunker',
    'words': 'corpora/words',
    'wordnet': 'corpora/wordnet',
    'omw-1.4': 'corpora/omw-1.4',
}
for pkg, res in _RESOURCE_MAP.items():
    try:
        nltk.data.find(res)
    except LookupError:
        nltk.download(pkg, download_dir=NLTK_DIR)

from pyresparser import ResumeParser  # noqa: E402 (import after nltk setup)


def pdf_reader(file_path: str) -> str:
    resource_manager = PDFResourceManager()
    fake_file_handle = io.StringIO()
    converter = TextConverter(resource_manager, fake_file_handle, laparams=LAParams())
    page_interpreter = PDFPageInterpreter(resource_manager, converter)
    with open(file_path, 'rb') as fh:
        for page in PDFPage.get_pages(fh, caching=True, check_extractable=True):
            page_interpreter.process_page(page)
        text = fake_file_handle.getvalue()
    converter.close()
    fake_file_handle.close()
    return text


# Keywords and courses are referenced in Streamlit app; here we define minimal sets
DS_KEYWORDS = ['tensorflow','keras','pytorch','machine learning','deep learning','flask','streamlit']
WEB_KEYWORDS = ['react','django','node js','react js','php','laravel','magento','wordpress','javascript','angular js','c#','flask']
ANDROID_KEYWORDS = ['android','android development','flutter','kotlin','xml','kivy']
IOS_KEYWORDS = ['ios','ios development','swift','cocoa','cocoa touch','xcode']
UIUX_KEYWORDS = ['ux','adobe xd','figma','zeplin','balsamiq','ui','prototyping','wireframes','storyframes','adobe photoshop','photoshop','editing','adobe illustrator','illustrator','adobe after effects','after effects','adobe premier pro','premier pro','adobe indesign','indesign','wireframe','solid','grasp','user research','user experience']

RECOMMENDED_BY_FIELD = {
    'Data Science': ['Data Visualization','Predictive Analysis','Statistical Modeling','Data Mining','Clustering & Classification','Data Analytics','Quantitative Analysis','Web Scraping','ML Algorithms','Keras','Pytorch','Probability','Scikit-learn','Tensorflow','Flask','Streamlit'],
    'Web Development': ['React','Django','Node JS','React JS','php','laravel','Magento','wordpress','Javascript','Angular JS','c#','Flask','SDK'],
    'Android Development': ['Android','Android development','Flutter','Kotlin','XML','Java','Kivy','GIT','SDK','SQLite'],
    'IOS Development': ['IOS','IOS Development','Swift','Cocoa','Cocoa Touch','Xcode','Objective-C','SQLite','Plist','StoreKit','UI-Kit','AV Foundation','Auto-Layout'],
    'UI-UX Development': ['UI','User Experience','Adobe XD','Figma','Zeplin','Balsamiq','Prototyping','Wireframes','Storyframes','Adobe Photoshop','Editing','Illustrator','After Effects','Premier Pro','Indesign','Wireframe','Solid','Grasp','User Research'],
}


def infer_field(skills):
    for s in skills:
        sl = s.lower()
        if sl in DS_KEYWORDS:
            return 'Data Science'
        if sl in WEB_KEYWORDS:
            return 'Web Development'
        if sl in ANDROID_KEYWORDS:
            return 'Android Development'
        if sl in IOS_KEYWORDS:
            return 'IOS Development'
        if sl in UIUX_KEYWORDS:
            return 'UI-UX Development'
    return ''


def score_resume(resume_text: str) -> int:
    score = 0
    if 'Objective' in resume_text:
        score += 20
    if 'Declaration' in resume_text:
        score += 20
    if ('Hobbies' in resume_text) or ('Interests' in resume_text):
        score += 20
    if 'Achievements' in resume_text:
        score += 20
    if 'Projects' in resume_text:
        score += 20
    return score


app = Flask(__name__)

INDEX_HTML = """
<!doctype html>
<title>AI Resume Analyzer (Flask)</title>
<h2>Upload Resume (PDF)</h2>
<form method="post" action="/analyze" enctype="multipart/form-data">
  <input type="file" name="file" accept="application/pdf" required>
  <button type="submit">Analyze</button>
</form>
"""


@app.get("/")
def index():
    return render_template_string(INDEX_HTML)


@app.post("/analyze")
def analyze():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    f = request.files['file']
    if not f.filename.lower().endswith('.pdf'):
        return jsonify({"error": "Only PDF files are supported"}), 400

    # Save to temp path in project
    uploads_dir = os.path.join(BASE_DIR, 'Uploaded_Resumes')
    os.makedirs(uploads_dir, exist_ok=True)
    save_path = os.path.join(uploads_dir, f.filename)
    f.save(save_path)

    # Parse
    parsed = ResumeParser(save_path).get_extracted_data() or {}
    resume_text = pdf_reader(save_path)

    # Compute derived info
    name = parsed.get('name')
    email = parsed.get('email')
    mobile_number = parsed.get('mobile_number')
    no_of_pages = parsed.get('no_of_pages')
    skills = parsed.get('skills') or []

    cand_level = 'Fresher' if no_of_pages == 1 else 'Intermediate' if no_of_pages == 2 else 'Experienced' if (no_of_pages or 0) >= 3 else ''
    reco_field = infer_field(skills)
    recommended_skills = RECOMMENDED_BY_FIELD.get(reco_field, [])
    resume_score = score_resume(resume_text)

    ts = time.time()
    cur_date = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
    cur_time = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
    timestamp = f"{cur_date}_{cur_time}"

    return jsonify({
        "name": name,
        "email": email,
        "mobile_number": mobile_number,
        "no_of_pages": no_of_pages,
        "skills": skills,
        "candidate_level": cand_level,
        "predicted_field": reco_field,
        "recommended_skills": recommended_skills,
        "resume_score": resume_score,
        "timestamp": timestamp,
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
