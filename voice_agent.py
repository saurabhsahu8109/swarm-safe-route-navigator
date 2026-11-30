# voice_agent.py - Voice & Text Route Extractor + Multilingual TTS
import os
import re
import speech_recognition as sr
from gtts import gTTS
import pyttsx3

os.makedirs("offline_cache", exist_ok=True)

def transcribe_citizen_audio(audio_file_path):
    """Converts Hindi/English/Hinglish voice into text."""
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(audio_file_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data, language="hi-IN")
            return text
    except sr.UnknownValueError:
        return ""
    except Exception:
        # Offline fallback simulation if internet is disconnected
        return "MP Nagar Bhopal se AIIMS Bhopal"

def extract_route_entities(query_text, default_city="Bhopal"):
    """
    Extracts Start Location, Target Location, and Hazard from Voice or Text.
    Supports patterns like 'X se Y', 'from X to Y', or 'X to Y'.
    """
    text = query_text.strip()
    text_lower = text.lower()
    
    start_loc = ""
    end_loc = ""
    
    # Pattern 1: Hindi/Hinglish "<start> se <end>"
    if " se " in text_lower:
        parts = re.split(r'\bse\b', text, maxsplit=1, flags=re.IGNORECASE)
        start_loc = parts[0].strip()
        end_part = parts[1].strip()
        # Clean trailing words like "ka rasta batao", "jaana hai"
        end_loc = re.sub(r'(ka safe rasta|ka rasta|jaana hai|batao|dikhao|tak).*$', '', end_part, flags=re.IGNORECASE).strip()
        
    # Pattern 2: English "from <start> to <end>" or "<start> to <end>"
    elif " to " in text_lower:
        cleaned = re.sub(r'^from\s+', '', text, flags=re.IGNORECASE)
        parts = re.split(r'\bto\b', cleaned, maxsplit=1, flags=re.IGNORECASE)
        start_loc = parts[0].strip()
        end_part = parts[1].strip()
        end_loc = re.sub(r'(safe route|route|please|show).*$', '', end_part, flags=re.IGNORECASE).strip()
        
    # Fallback if user only mentions destination
    else:
        start_loc = f"Current Location, {default_city}"
        end_loc = re.sub(r'(ka safe rasta|ka rasta|jaana hai|batao|dikhao).*$', '', text, flags=re.IGNORECASE).strip()

    # Append city context if not already present for accurate geocoding
    if start_loc and default_city.lower() not in start_loc.lower():
        start_loc = f"{start_loc}, {default_city}"
    if end_loc and default_city.lower() not in end_loc.lower():
        end_loc = f"{end_loc}, {default_city}"

    # Detect specific hazard mentions
    hazard = "Waterlogging / Traffic Bottleneck"
    if any(w in text_lower for w in ["paani", "flood", "water", "barish"]):
        hazard = "Severe Waterlogging"
    elif any(w in text_lower for w in ["fire", "aag", "gas"]):
        hazard = "Fire / Gas Hazard"

    return start_loc, end_loc, hazard

def generate_voice_response(response_text, offline_mode=False, output_path="offline_cache/citizen_reply.mp3"):
    """Generates spoken audio navigation instructions."""
    if not offline_mode:
        try:
            tts = gTTS(text=response_text, lang="hi", slow=False)
            tts.save(output_path)
            return output_path
        except Exception:
            pass
            
    wav_path = output_path.replace(".mp3", ".wav")
    try:
        engine = pyttsx3.init()
        engine.save_to_file(response_text, wav_path)
        engine.runAndWait()
        return wav_path
    except Exception:
        return None