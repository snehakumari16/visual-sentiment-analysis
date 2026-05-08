 Visual Sentiment Analysis — Multimodal Fusion

Research Project by Sneha Kumari J
B.Tech Artificial Intelligence & Machine Learning | Presidency University, Bengaluru

---

Overview
A multimodal sentiment analysis system that combines NLP-based 
text emotion detection with vision language model image analysis 
to produce fused emotion predictions more accurate than either 
modality alone.

---

System Architecture
Text Input → DistilRoBERTa Emotion Classifier
                          ↓
Image Input → LLaMA 4 Vision Analysis
                          ↓
          Multimodal Fusion Engine (50/50 weighted)
                          ↓
              Final Emotion Classification

---

 Modules

Module 1 — Text Emotion Analysis
- DistilRoBERTa transformer model
- 7 emotion categories
- Confidence scoring

Module 2 — Image Emotion Analysis
- LLaMA 4 Scout Vision via Groq API
- Visual cue extraction
- Sentiment classification

Module 3 — Multimodal Fusion
- Weighted score combination
- Modality agreement detection
- Final emotion prediction

Module 4 — Visualization Dashboard
- Fusion scores per test case
- Modality comparison
- Agreement analysis

---

Emotion Categories
- Happy 😊
- Sad 😢
- Angry 😠
- Fearful 😨
- Surprised 😲
- Disgusted 🤢
- Neutral 😐

---

Tech Stack
- Python
- Groq API + LLaMA 4 Vision
- HuggingFace Transformers
- DistilRoBERTa
- Matplotlib
- NumPy

---

Key Findings
1. Text and image modalities frequently disagree on emotion
2. Multimodal fusion produces more balanced predictions
3. Visual cues provide context text alone cannot capture
4. Vision language models effectively interpret emotional imagery

---

Research Relevance
- Multimodal AI
- Affective Computing
- Vision Language Models
- Human Computer Interaction
- Emotion Recognition

---

Connection To Previous Research
Natural extension of:
- Multimodal Sentiment Analysis with AIoT Integration
- LLM Behavior & Prompt Engineering Study

Research progression:
Text Sentiment → Multimodal + IoT → Visual + Language Fusion

---

 Author
Sneha Kumari J
- LinkedIn: https://www.linkedin.com/in/sneha-kumari-computer-engineering
- Email: snehakumari1869@gmail.com
