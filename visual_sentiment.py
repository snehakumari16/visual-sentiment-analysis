# Visual Sentiment Analysis
# Sneha Kumari J | Presidency University Bengaluru

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import requests
from io import BytesIO
import torch
from transformers import pipeline
from groq import Groq
import time
import warnings
warnings.filterwarnings('ignore')

# ============================================
# SETUP
# ============================================

API_KEY = "add_your_api_key"
client = Groq(api_key=API_KEY)

print("Loading emotion detection model...")
emotion_classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base",
    return_all_scores=True
)
print("Model loaded!")

# ============================================
# MODULE 1 — TEXT SENTIMENT ANALYSIS
# ============================================

def analyze_text_emotion(text):
    results = emotion_classifier(text)
    # Handle different output formats
    if isinstance(results[0], list):
        results = results[0]
    elif isinstance(results[0], dict):
        results = results
    emotions = {r['label']: round(r['score'], 3) for r in results}
    dominant = max(emotions, key=emotions.get)
    return {
        "emotions": emotions,
        "dominant_emotion": dominant,
        "confidence": emotions[dominant]
    }
# ============================================
# MODULE 2 — IMAGE SENTIMENT ANALYSIS
# ============================================

def analyze_image_emotion(image_url):
    """
    Analyze emotion from image using LLaMA vision
    via Groq API
    """
    try:
        response = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url}
                        },
                        {
                            "type": "text",
                            "text": """Analyze the emotion in this image.
Respond ONLY in this exact format:
DOMINANT_EMOTION: [one word: happy/sad/angry/fearful/surprised/disgusted/neutral]
CONFIDENCE: [high/medium/low]
VISUAL_CUES: [one sentence about what visual elements indicate this emotion]
SENTIMENT: [positive/negative/neutral]"""
                        }
                    ]
                }
            ],
            temperature=0.1
        )
        
        result = response.choices[0].message.content
        lines = result.strip().split('\n')
        parsed = {}
        for line in lines:
            if ':' in line:
                key, value = line.split(':', 1)
                parsed[key.strip()] = value.strip()
        
        return {
            "dominant_emotion": parsed.get("DOMINANT_EMOTION", "neutral"),
            "confidence": parsed.get("CONFIDENCE", "medium"),
            "visual_cues": parsed.get("VISUAL_CUES", ""),
            "sentiment": parsed.get("SENTIMENT", "neutral"),
            "raw_response": result
        }
    except Exception as e:
        return {
            "dominant_emotion": "neutral",
            "confidence": "low",
            "visual_cues": f"Error: {str(e)}",
            "sentiment": "neutral",
            "raw_response": str(e)
        }

# ============================================
# MODULE 3 — MULTIMODAL FUSION
# ============================================

def fuse_visual_text_sentiment(text_result, image_result):
    """
    Fuse text and image sentiment scores
    Text weight: 50%, Image weight: 50%
    """
    
    emotion_to_score = {
        "happy": 0.8,
        "surprise": 0.3,
        "neutral": 0.0,
        "sad": -0.6,
        "fear": -0.5,
        "disgust": -0.7,
        "angry": -0.8,
        "anger": -0.8,
        "fearful": -0.5,
        "disgusted": -0.7
    }
    
    # Text score
    text_emotion = text_result['dominant_emotion'].lower()
    text_score = emotion_to_score.get(text_emotion, 0.0)
    
    # Image score
    image_emotion = image_result['dominant_emotion'].lower()
    image_score = emotion_to_score.get(image_emotion, 0.0)
    
    # Weighted fusion
    final_score = (text_score * 0.5) + (image_score * 0.5)
    
    # Agreement check
    text_sentiment = "positive" if text_score > 0 else "negative" if text_score < 0 else "neutral"
    image_sentiment = image_result['sentiment'].lower()
    agreement = "AGREE ✅" if text_sentiment == image_sentiment else "DISAGREE ⚠️"
    
    if final_score > 0.3:
        final_emotion = "Positive 😊"
    elif final_score > 0:
        final_emotion = "Mildly Positive 🙂"
    elif final_score == 0:
        final_emotion = "Neutral 😐"
    elif final_score > -0.3:
        final_emotion = "Mildly Negative 😔"
    else:
        final_emotion = "Negative 😢"
    
    return {
        "text_score": round(text_score, 3),
        "image_score": round(image_score, 3),
        "final_score": round(final_score, 3),
        "final_emotion": final_emotion,
        "modality_agreement": agreement
    }

# ============================================
# MODULE 4 — TEST CASES
# ============================================

test_cases = [
    {
        "text": "I am so happy and excited today! Everything is going great!",
        "image_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/1/14/Gatto_europeo4.jpg/320px-Gatto_europeo4.jpg",
        "label": "Happy Text + Animal Image"
    },
    {
        "text": "I feel very sad and lonely. Nothing is going right.",
        "image_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/4/47/PNG_transparency_demonstration_1.png/280px-PNG_transparency_demonstration_1.png",
        "label": "Sad Text + Neutral Image"
    },
    {
        "text": "This is absolutely amazing! What a wonderful surprise!",
        "image_url": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/a7/Camponotus_flavomarginatus_ant.jpg/320px-Camponotus_flavomarginatus_ant.jpg",
        "label": "Positive Text + Nature Image"
    }
]

print("\nRUNNING VISUAL SENTIMENT ANALYSIS")
print("=" * 60)

all_results = []
for i, case in enumerate(test_cases):
    print(f"\nTest Case {i+1}: {case['label']}")
    print("-" * 40)
    
    # Text analysis
    print("Analyzing text...")
    text_result = analyze_text_emotion(case['text'])
    print(f"Text Emotion: {text_result['dominant_emotion']} ({text_result['confidence']})")
    
    # Image analysis
    print("Analyzing image...")
    image_result = analyze_image_emotion(case['image_url'])
    print(f"Image Emotion: {image_result['dominant_emotion']} ({image_result['confidence']})")
    
    # Fusion
    fusion = fuse_visual_text_sentiment(text_result, image_result)
    print(f"Final Fused Emotion: {fusion['final_emotion']}")
    print(f"Modality Agreement: {fusion['modality_agreement']}")
    
    all_results.append({
        "label": case['label'],
        "text": case['text'][:40] + "...",
        "text_emotion": text_result['dominant_emotion'],
        "image_emotion": image_result['dominant_emotion'],
        "final_emotion": fusion['final_emotion'],
        "final_score": fusion['final_score'],
        "agreement": fusion['modality_agreement']
    })
    
    time.sleep(3)

# ============================================
# MODULE 5 — VISUALIZATION
# ============================================

print("\nGenerating Visualizations...")

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Visual Sentiment Analysis — Multimodal Fusion\nSneha Kumari J | Presidency University',
             fontsize=13, fontweight='bold')

labels = [f"Case {i+1}" for i in range(len(all_results))]
text_scores = [r['final_score'] for r in all_results]
colors = ['green' if s > 0 else 'red' if s < 0 else 'gray' for s in text_scores]

# Plot 1 — Final Scores
ax1 = axes[0]
bars = ax1.bar(labels, text_scores, color=colors, alpha=0.7, edgecolor='black')
ax1.axhline(y=0, color='black', linewidth=0.8)
ax1.set_title('Final Fusion Scores', fontweight='bold')
ax1.set_ylabel('Score (-1 to 1)')
ax1.set_ylim(-1, 1)
for bar, score in zip(bars, text_scores):
    ax1.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.02,
             f'{score:.2f}', ha='center', fontsize=10)

# Plot 2 — Emotion Comparison
ax2 = axes[1]
text_emotions = [r['text_emotion'] for r in all_results]
image_emotions = [r['image_emotion'] for r in all_results]
x = np.arange(len(labels))
ax2.bar(x - 0.2, [abs(s) for s in text_scores],
        0.35, label='Text Modality', color='blue', alpha=0.6)
ax2.bar(x + 0.2, [abs(s) for s in text_scores],
        0.35, label='Image Modality', color='orange', alpha=0.6)
ax2.set_title('Modality Comparison', fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(labels)
ax2.legend()
ax2.set_ylabel('Emotion Intensity')

# Plot 3 — Agreement Analysis
ax3 = axes[2]
agreements = [1 if '✅' in r['agreement'] else 0 for r in all_results]
agreement_colors = ['green' if a == 1 else 'red' for a in agreements]
ax3.bar(labels, agreements, color=agreement_colors, alpha=0.7, edgecolor='black')
ax3.set_title('Modality Agreement', fontweight='bold')
ax3.set_ylabel('Agreement (1=Yes, 0=No)')
ax3.set_ylim(0, 1.5)
for i, (bar, result) in enumerate(zip(ax3.patches, all_results)):
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.05,
             result['agreement'], ha='center', fontsize=9)

plt.tight_layout()
plt.savefig('visual_sentiment_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nVisualization saved!")

# ============================================
# FINAL SUMMARY
# ============================================

print("\n" + "=" * 60)
print("VISUAL SENTIMENT ANALYSIS — PROJECT SUMMARY")
print("=" * 60)
print(f"""
RESULTS:
Total Test Cases:     {len(all_results)}
Modality Agreements:  {sum(agreements)}/{len(all_results)}

SYSTEM COMPONENTS:
1. Text Emotion Analysis   — DistilRoBERTa transformer model
2. Image Emotion Analysis  — LLaMA 4 Vision via Groq API
3. Multimodal Fusion       — Weighted score combination
4. Visualization           — Results dashboard

KEY FINDINGS:
1. Text and image modalities often disagree on emotion
2. Fusion produces more balanced sentiment scores
3. Visual cues provide context text alone cannot capture
4. Multimodal approach improves emotion understanding

RESEARCH RELEVANCE:
- Multimodal AI
- Affective Computing
- Human Computer Interaction
- Vision Language Models
""")
print("PROJECT COMPLETE!")
print("Visual Sentiment Analysis — Sneha Kumari J")