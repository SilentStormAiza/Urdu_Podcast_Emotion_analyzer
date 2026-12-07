# Urdu Podcast Emotion Analyzer

This repository contains the source code and trained weights for the **Urdu Podcast Emotion Analyzer** Streamlit app. 

**Course:** Deep Learning Course Project (Phase 2)   

## Project Overview
This app predicts the emotion of every clip in a transcribed Urdu podcast episode. It uses a frozen **LaBSE** (Language-agnostic BERT Sentence Embedding) encoder combined with a PyTorch MLP classifier trained on human-annotated clips (12 emotion classes). 

### Features:
- **Input:** Upload a CSV containing at least `start_s` and `transcript` columns.
- **Output:** 
  1. Per-clip emotion predictions and confidence scores (downloadable CSV).
  2. Emotion trends over time (share of each emotion per 5-minute bin).
  3. Per-clip emotion timeline visualization.

## Data Use Rule Compliance
**This repository contains ONLY code and trained model weights.** No project data, audio files, transcripts, or annotation labels are included or uploaded here, in accordance with the course data-use rules.

## Local Setup 
1. Clone the repo:
   ```bash
   git clone https://github.com/your-username/urdu-podcast-emotion-analyzer.git
   cd urdu-podcast-emotion-analyzer
   ```
OR
Live link: https://urdupodcastemotionanalyzer-at.streamlit.app/

NOTE: The app expects Urdu text to generate the embeddings properly, Urdu sentences along with the start_s column. For instance:
```
start_s, transcript
0,میں آج بہت خوش ہوں اور مجھے یہ پوڈکاسٹ بہت پسند آیا
25,یہ ایک بہت افسوسناک خبر ہے، مجھے یقین نہیں آ رہا
50,کیا واقعی؟ یہ تو حیرت کی بات ہے
75,یہ تو بہت مزے کی بات ہے، میں نے سوچا تھا کہ ایسا ہوگا
```
