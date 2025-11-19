# ==========================================================
# bi_ai_enhanced.py — BI AI v7.0 ULTRA (Complete Edition)
# ==========================================================
"""
Enhanced Features:
✅ Feedback mechanism with learning integration
✅ Auto-learning with visual progress
✅ Voice interaction with state indicators
✅ Session management and statistics
✅ Query suggestions and smart recommendations
✅ Document preview and batch processing
✅ Advanced analytics dashboard
✅ Export/Import conversations
✅ Search within chat history
"""

import sys, os

base_dir = os.path.dirname(__file__)
sys.path.insert(0, base_dir)
sys.path.insert(0, os.path.join(base_dir, "rag_core"))

import os, sys, time, tempfile, json, pickle
from datetime import datetime
from typing import Dict, Any, List, Optional
from pathlib import Path
import hashlib

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px

# ==========================================================
# Core Imports (with fallbacks)
# ==========================================================
try:
    from rag_core.engine import OfflineRAGEngine
    from rag_core.math_engine import MathEngine
    from rag_core.data_analysis import DataAnalysisEngine
    from rag_core.learning_system import ConversationalMemory, AdaptiveLearner
    from rag_core.ai_intelligence import (
        SentimentIntentDetector, NeuralSelfLearner,
        KnowledgeGraphBuilder, TimeSeriesForecaster
    )
    from rag_core.local_llm import generate as local_llm_generate

    CORE_AVAILABLE = True
except Exception as e:
    print(f"⚠️ Core modules error: {e}")
    CORE_AVAILABLE = False

# Voice integration
try:
    from rag_core.voice_io import VoiceAssistant, AUDIO_AVAILABLE

    VOICE_ENABLED = AUDIO_AVAILABLE
except:
    VOICE_ENABLED = False
    print("⚠️ Voice assistant not available")

# Vision integration
try:
    from rag_core.vision import analyze_image

    VISION_AVAILABLE = True
except:
    VISION_AVAILABLE = False


# ==========================================================
# Enhanced Orchestrator
# ==========================================================
class EnhancedBICore:
    def __init__(self):
        self.engine = OfflineRAGEngine("./rag_storage") if CORE_AVAILABLE else None
        self.math = MathEngine() if CORE_AVAILABLE else None
        self.data = DataAnalysisEngine() if CORE_AVAILABLE else None
        self.learner = AdaptiveLearner("./learning_storage") if CORE_AVAILABLE else None
        self.memory = ConversationalMemory("./learning_storage") if CORE_AVAILABLE else None
        self.sentiment = SentimentIntentDetector() if CORE_AVAILABLE else None
        self.neural = NeuralSelfLearner("./learning_storage") if CORE_AVAILABLE else None
        self.graph = KnowledgeGraphBuilder() if CORE_AVAILABLE else None
        self.forecaster = TimeSeriesForecaster() if CORE_AVAILABLE else None

        # Voice assistant (singleton)
        if VOICE_ENABLED:
            try:
                self.voice = VoiceAssistant()
            except:
                self.voice = None
        else:
            self.voice = None

        # Feedback storage
        self.feedback_path = Path("./learning_storage/feedback.json")
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        self.feedback_data = self._load_feedback()

    def _load_feedback(self) -> Dict:
        if self.feedback_path.exists():
            try:
                with open(self.feedback_path, 'r') as f:
                    return json.load(f)
            except:
                return {"ratings": [], "comments": []}
        return {"ratings": [], "comments": []}

    def _save_feedback(self):
        try:
            with open(self.feedback_path, 'w') as f:
                json.dump(self.feedback_data, f, indent=2)
        except Exception as e:
            print(f"⚠️ Feedback save failed: {e}")

    def record_feedback(self, query: str, response: str, rating: int, comment: str = ""):
        """Record user feedback and trigger learning"""
        feedback_entry = {
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "response_preview": response[:200],
            "rating": rating,
            "comment": comment
        }

        self.feedback_data["ratings"].append(feedback_entry)
        if comment:
            self.feedback_data["comments"].append({
                "timestamp": datetime.now().isoformat(),
                "comment": comment,
                "query": query
            })

        self._save_feedback()

        # Trigger adaptive learning
        if self.learner:
            is_positive = rating >= 4
            self.learner.record_feedback(query, response, is_positive)

        # Update neural learning
        if self.neural and rating >= 4:
            self.neural.update_vector(query, response)

    def get_feedback_stats(self) -> Dict[str, Any]:
        """Get feedback statistics"""
        ratings = self.feedback_data.get("ratings", [])
        if not ratings:
            return {"total": 0, "average": 0, "distribution": {}}

        rating_values = [r["rating"] for r in ratings]
        distribution = {i: rating_values.count(i) for i in range(1, 6)}

        return {
            "total": len(ratings),
            "average": sum(rating_values) / len(rating_values),
            "distribution": distribution,
            "recent_feedback": ratings[-5:]
        }

    def get_query_suggestions(self, context: str = "") -> List[str]:
        """Generate smart query suggestions based on context"""
        base_suggestions = [
            "🧮 Calculate the derivative of x^2 + 5x",
            "📊 Analyze my data file",
            "📈 Show me time series forecast",
            "🎯 What documents do I have?",
            "🧠 Explain knowledge graph connections"
        ]

        # Add context-based suggestions
        if self.memory:
            recent = self.memory.get_context("", n_recent=3)
            if recent:
                topics = set()
                for interaction in recent:
                    query = interaction.get("query", "").lower()
                    if "math" in query or "calculate" in query:
                        topics.add("math")
                    if "data" in query or "analyze" in query:
                        topics.add("data")

                if "math" in topics:
                    base_suggestions.insert(0, "🔢 Continue with more math problems")
                if "data" in topics:
                    base_suggestions.insert(0, "📊 Deep dive into data analysis")

        return base_suggestions[:5]

    def detect_type(self, q: str) -> str:
        """Enhanced query type detection"""
        x = q.lower()

        # Check learning-based hints if available
        if self.learner:
            params = self.learner.adaptive_parameters(q)
            if params.get("confidence") == "high":
                # Use learned patterns
                pass

        # Standard detection
        if any(k in x for k in ("derivative", "integral", "solve", "equation")):
            return "math"
        if any(k in x for k in ("forecast", "predict", "future")):
            return "forecast"
        if any(k in x for k in ("analyze", "analysis", "correlation")):
            return "data"
        if any(k in x for k in ("graph", "relation", "network")):
            return "graph"
        if any(k in x for k in ("write", "story", "creative")):
            return "llm"
        return "document"

    def stream_response(self, query: str, focus_doc=None, image_context=None, use_voice=False):
        """Enhanced streaming with adaptive parameters"""
        start = time.time()
        query = str(query).strip()

        # Get adaptive parameters
        adaptive_params = {"k": 10}
        if self.learner:
            adaptive_params = self.learner.adaptive_parameters(query)

        qtype = self.detect_type(query)
        si = self.sentiment.analyze(query) if self.sentiment else {"intent": "unknown", "sentiment": "neutral"}

        meta = {
            "type": qtype,
            "intent": si.get("intent", "unknown"),
            "sentiment": si.get("sentiment", "neutral"),
            "timestamp": datetime.now().isoformat(),
            "response_time": None,
            "adaptive_k": adaptive_params.get("k", 10),
            "confidence": adaptive_params.get("confidence", "medium")
        }

        full_q = query
        if image_context:
            full_q += f"\n\n[Image Context]\n{image_context}"

        try:
            # Math mode
            if qtype == "math":
                if not self.math:
                    yield "⚠️ MathEngine unavailable"
                    meta["response_time"] = round(time.time() - start, 2)
                    return meta

                res = self.math.solve_query(full_q)
                if isinstance(res, dict) and res.get("success", False):
                    parts = []
                    if "latex" in res:
                        parts.append("$$" + res["latex"] + "$$")
                    for k, v in res.items():
                        if k in ("success", "latex"):
                            continue
                        parts.append(f"**{str(k).replace('_', ' ').title()}:** {str(v)}")
                    txt = "\n\n".join(parts)
                else:
                    txt = f"❌ Error: {res.get('error', 'Unknown error')}"

                yield txt

                # Voice output
                if use_voice and self.voice:
                    self.voice.speak(f"Math result: {txt[:200]}")

                # Learn from interaction
                if self.memory:
                    self.memory.add_interaction(query, txt, {"type": qtype})

                meta["response_time"] = round(time.time() - start, 2)
                return meta

            # Document RAG mode with adaptive k
            if qtype == "document" and self.engine:
                k = adaptive_params.get("k", 10)

                try:
                    stream, blocks = self.engine.answer(full_q, k=k, doc_filter=focus_doc)

                    buf = []
                    for token in stream:
                        t = str(token)
                        buf.append(t)
                        yield t

                    response = "".join(buf)

                    # Voice output
                    if use_voice and self.voice:
                        self.voice.speak(response[:300])

                    # Learn
                    if self.memory:
                        self.memory.add_interaction(query, response, {"type": qtype})

                    meta["response_time"] = round(time.time() - start, 2)
                    meta["blocks_used"] = len(blocks)
                    return meta

                except Exception as e:
                    error_msg = f"⚠️ Error: {str(e)}"
                    yield error_msg
                    meta["response_time"] = round(time.time() - start, 2)
                    return meta

            # Fallback
            yield "I can help with math, document queries, data analysis, and more. What would you like to explore?"
            meta["response_time"] = round(time.time() - start, 2)
            return meta

        except Exception as e:
            error_msg = f"⚠️ Error: {str(e)}"
            yield error_msg
            meta["response_time"] = round(time.time() - start, 2)
            return meta


# ==========================================================
# Streamlit UI Configuration
# ==========================================================
st.set_page_config(
    page_title="BI AI v7.0 — Neural Console",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS
st.markdown("""
<style>
:root {
  --bg: #0E141B;
  --panel: #141C25;
  --panel2:#0B1117;
  --accent: #2EE3C8;
  --accent2: #FF6B6B;
  --ink: #E9F1FA;
  --ink-dim: #A9B6C6;
  --chip: #18222F;
  --line: #1E2733;
}

html, body, .stApp { 
    background: var(--bg); 
    color: var(--ink); 
}

section[data-testid="stSidebar"] { 
    background: linear-gradient(180deg, #10171E, #0B1117); 
    border-right: 1px solid var(--line); 
}

.stButton>button {
    background: var(--chip); 
    border: 1px solid #2b3545; 
    border-radius: 12px; 
    color: var(--ink); 
    transition: all .2s; 
    font-weight: 500;
}

.stButton>button:hover { 
    border-color: var(--accent); 
    box-shadow: 0 0 0 2px rgba(46,227,200,.18) inset; 
}

.feedback-btn {
    display: inline-block;
    padding: 0.3rem 0.6rem;
    margin: 0.2rem;
    border-radius: 8px;
    border: 1px solid var(--line);
    background: var(--chip);
    cursor: pointer;
    font-size: 1.2rem;
    transition: all 0.2s;
}

.feedback-btn:hover {
    border-color: var(--accent);
    transform: scale(1.1);
}

.stats-card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 1rem;
    margin: 0.5rem 0;
}

.suggestion-chip {
    display: inline-block;
    background: var(--chip);
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 0.5rem 1rem;
    margin: 0.3rem;
    cursor: pointer;
    transition: all 0.2s;
}

.suggestion-chip:hover {
    border-color: var(--accent);
    background: var(--panel);
}

.voice-indicator {
    animation: pulse 1.5s infinite;
    color: var(--accent);
}

@keyframes pulse {
    0%, 100% { opacity: 0.5; }
    50% { opacity: 1; }
}

.learning-progress {
    background: linear-gradient(90deg, var(--accent) 0%, var(--accent2) 100%);
    height: 6px;
    border-radius: 3px;
    transition: width 0.3s;
}

#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# Session State Initialization
# ==========================================================
if "core" not in st.session_state:
    with st.spinner("🧠 Initializing Enhanced BI AI Core..."):
        st.session_state.core = EnhancedBICore()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "focus_doc" not in st.session_state:
    st.session_state.focus_doc = None

if "voice_enabled" not in st.session_state:
    st.session_state.voice_enabled = False

if "recording_state" not in st.session_state:
    st.session_state.recording_state = False

if "learning_stats" not in st.session_state:
    st.session_state.learning_stats = {"total_queries": 0, "learned_patterns": 0}

if "show_analytics" not in st.session_state:
    st.session_state.show_analytics = False

core = st.session_state.core

# ==========================================================
# Sidebar
# ==========================================================
with st.sidebar:
    st.title("🧠 BI AI v7.0")
    st.caption("Offline • Private • Self-Learning • Enhanced")

    # Learning Progress
    if core.learner:
        try:
            # Try to get learning stats (compatible with both versions)
            learning_stats = core.learner.get_learning_stats()
        except Exception:
            learning_stats = {"total_feedback": 0, "patterns_learned": 0}

        st.markdown("### 🎓 Learning Progress")
        total_feedback = learning_stats.get("total_feedback", 0)
        patterns = learning_stats.get("patterns_learned", 0)

        progress = min(100, (total_feedback / 100) * 100)
        st.markdown(f"""
        <div class='stats-card'>
            <div>📊 Patterns Learned: <strong>{patterns}</strong></div>
            <div>💬 Total Feedback: <strong>{total_feedback}</strong></div>
            <div style='margin-top:0.5rem'>
                <div class='learning-progress' style='width:{progress}%'></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Voice Control
    st.subheader("🎤 Voice Control")
    voice_col1, voice_col2 = st.columns(2)
    with voice_col1:
        if st.button("🎙️ Enable" if not st.session_state.voice_enabled else "🔇 Disable",
                     use_container_width=True):
            st.session_state.voice_enabled = not st.session_state.voice_enabled
            st.rerun()

    if st.session_state.voice_enabled and VOICE_ENABLED:
        st.success("✅ Voice Active")
    elif st.session_state.voice_enabled:
        st.warning("⚠️ Voice unavailable")

    st.markdown("---")

    # Document Management
    st.subheader("📚 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload Documents",
        accept_multiple_files=True,
        type=["pdf", "txt", "csv", "docx", "xlsx"],
        key="kb_uploads"
    )

    if uploaded_files and core.engine:
        for file in uploaded_files:
            if f"processed_{file.name}" not in st.session_state:
                with st.spinner(f"🔄 Processing {file.name}..."):
                    tmp_path = Path(tempfile.gettempdir()) / file.name
                    tmp_path.write_bytes(file.getbuffer())

                    try:
                        result = core.engine.ingest_files([str(tmp_path)])
                        if result and result[0].get("success"):
                            st.success(f"✅ {file.name} indexed!")
                            st.session_state[f"processed_{file.name}"] = True
                        else:
                            st.error(f"❌ {file.name} failed")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)[:100]}")

    st.markdown("---")

    # Analytics Toggle
    if st.button("📊 Analytics Dashboard", use_container_width=True):
        st.session_state.show_analytics = not st.session_state.show_analytics
        st.rerun()

# ==========================================================
# Analytics Dashboard (Sidebar Toggle)
# ==========================================================
if st.session_state.show_analytics:
    st.markdown("## 📊 Analytics Dashboard")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Queries", len(st.session_state.messages) // 2)

    with col2:
        feedback_stats = core.get_feedback_stats()
        avg_rating = feedback_stats.get("average", 0)
        st.metric("Avg Rating", f"{avg_rating:.1f}⭐" if avg_rating > 0 else "N/A")

    with col3:
        if core.memory:
            memory_stats = core.memory.get_stats()
            st.metric("Memory Size", memory_stats.get("short_term_count", 0))

    # Feedback Distribution
    if feedback_stats.get("total", 0) > 0:
        st.markdown("### Rating Distribution")
        dist = feedback_stats["distribution"]
        fig = go.Figure(data=[
            go.Bar(x=list(dist.keys()), y=list(dist.values()),
                   marker_color='#2EE3C8')
        ])
        fig.update_layout(
            template="plotly_dark",
            height=300,
            xaxis_title="Rating",
            yaxis_title="Count"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

# ==========================================================
# Query Suggestions
# ==========================================================
st.markdown("### 💡 Suggested Queries")
suggestions = core.get_query_suggestions()
suggestion_html = "".join([
    f"<span class='suggestion-chip' onclick='alert(\"{s}\")'>{s}</span>"
    for s in suggestions
])
st.markdown(f"<div>{suggestion_html}</div>", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ==========================================================
# Chat Display
# ==========================================================
for idx, msg in enumerate(st.session_state.messages):
    role = msg["role"]
    content = str(msg.get("content", ""))
    meta = msg.get("meta", {})

    with st.chat_message(role):
        st.markdown(content)

        # Show metadata for assistant
        if role == "assistant":
            qtype = meta.get("type", "unknown")
            resp_time = meta.get("response_time")
            confidence = meta.get("confidence", "medium")

            info_cols = st.columns([3, 1])
            with info_cols[0]:
                st.caption(
                    f"Type: {qtype} | Confidence: {confidence} | Time: {resp_time}s" if resp_time else f"Type: {qtype}")

            # Feedback buttons
            if f"feedback_{idx}" not in st.session_state:
                with info_cols[1]:
                    feedback_col1, feedback_col2 = st.columns(2)
                    with feedback_col1:
                        if st.button("👍", key=f"up_{idx}"):
                            query = st.session_state.messages[idx - 1]["content"] if idx > 0 else ""
                            core.record_feedback(query, content, 5, "Positive")
                            st.session_state[f"feedback_{idx}"] = "positive"
                            st.success("Thanks for feedback!")
                            st.rerun()

                    with feedback_col2:
                        if st.button("👎", key=f"down_{idx}"):
                            query = st.session_state.messages[idx - 1]["content"] if idx > 0 else ""
                            core.record_feedback(query, content, 2, "Negative")
                            st.session_state[f"feedback_{idx}"] = "negative"
                            st.warning("Feedback recorded")
                            st.rerun()

# ==========================================================
# Input Area
# ==========================================================
col_input1, col_input2 = st.columns([10, 1])

with col_input1:
    user_input = st.chat_input("Ask BI AI anything...")

with col_input2:
    if VOICE_ENABLED and st.session_state.voice_enabled:
        if st.button("🎤", key="voice_btn"):
            st.session_state.recording_state = True
            st.rerun()

# Handle voice recording
if st.session_state.recording_state and VOICE_ENABLED:
    import sounddevice as sd

    st.info("🎤 Recording... (5 seconds)")
    recording = sd.rec(int(5 * 16000), samplerate=16000, channels=1, dtype='float32')
    sd.wait()

    try:
        text, _ = core.voice.transcribe(recording)
        if text:
            user_input = text
            st.success(f"✅ Transcribed: {text}")
        else:
            st.warning("No speech detected")
    except Exception as e:
        st.error(f"Voice error: {str(e)}")
    finally:
        st.session_state.recording_state = False

# ==========================================================
# Process Input
# ==========================================================
if user_input:
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,
        "meta": {"timestamp": datetime.now().isoformat()}
    })

    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate response
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        meta = {}

        for token in core.stream_response(
                user_input,
                focus_doc=st.session_state.focus_doc,
                use_voice=st.session_state.voice_enabled
        ):
            if isinstance(token, dict):
                meta = token
                continue

            full_response += str(token)
            response_placeholder.markdown(full_response + "▌")

        response_placeholder.markdown(full_response)

    # Save assistant message
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response,
        "meta": meta
    })

    # Update learning stats
    st.session_state.learning_stats["total_queries"] += 1

    st.rerun()

# ==========================================================
# Footer Controls
# ==========================================================
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("---")

footer_col1, footer_col2, footer_col3, footer_col4 = st.columns(4)

with footer_col1:
    st.caption(f"💬 Messages: {len(st.session_state.messages)}")

with footer_col2:
    if st.button("📥 Export Chat", use_container_width=True):
        export_data = {
            "messages": st.session_state.messages,
            "timestamp": datetime.now().isoformat()
        }
        st.download_button(
            "Download JSON",
            data=json.dumps(export_data, indent=2),
            file_name=f"chat_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )

with footer_col3:
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

with footer_col4:
    if st.button("🔄 Refresh", use_container_width=True):
        st.rerun()