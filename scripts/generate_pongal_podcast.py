"""VOICE GUY — Multilingual Pongal Festival Podcast Producer (17 Languages × 30s Single Track).

Produces a single broadcast-mastered (-16 LUFS) stereo podcast episode celebrating
the Tamil harvest festival of Pongal across 17 languages (Tamil, Tanglish, Indian English,
Hindi, Telugu, Kannada, Malayalam, Marathi, Bengali, Gujarati, Urdu, Spanish, French,
German, Japanese, Korean, and Arabic), with each language chapter precision-timed to ~30s,
authentic 2-host expressive dialogue, warm Carnatic dawn acoustic ambience, gentle chapter
chimes, EBU R128 Broadcast QC, and synchronized multilingual .SRT subtitles.
"""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal as sps
import soundfile as sf

from voice_guy.audio_utils import (
    _run_ffmpeg,
    convert_audio,
    extract_audio_wav,
    get_media_info,
)
from voice_guy.engines.mastering import analyze_audio_qc, mix_multitrack_pro
from voice_guy.engines.registry import synthesize_speech_async
from voice_guy.engines.stt_whisper import segments_to_srt

SAMPLES_DIR = Path("/home/antigravity/voice-guy/samples")
WORK_DIR = SAMPLES_DIR / "_pongal_work"

TARGET_CHAPTER_SEC = 30.0
MIN_CHAPTER_SEC = 28.8
MAX_CHAPTER_SEC = 31.2

# Each chapter has 4 expressive conversational 2-host turns (~30 seconds total).
# Format: (code, display_name, region, female_voice, male_voice, turns)
# Each turn: (speaker_role, voice_key, expression, style_intensity, text, pause_after_ms)
PONGAL_CHAPTERS: list[dict[str, Any]] = [
    {
        "code": "ta",
        "name": "Tamil (தமிழ்)",
        "badge": "Native Tamil",
        "female_voice": "ta-IN-PallaviNeural",
        "male_voice": "ta-IN-ValluvarNeural",
        "turns": [
            (
                "Host A (Pallavi)",
                "female",
                "cheerful",
                0.80,
                "அனைவருக்கும் இனிய பொங்கல் நல்வாழ்த்துக்கள்! இன்று தமிழர்களின் அறுவடைத் திருநாளான பொங்கலைக் கொண்டாடுகிறோம்.",
                200,
            ),
            (
                "Host B (Valluvar)",
                "male",
                "storyteller",
                0.75,
                "ஆமாம்! போகியில் புதிய தொடக்கம், தை முதல் நாளில் சூரிய பகவானுக்கும் உழவர்களுக்கும் நன்றி சொல்கிறோம்.",
                200,
            ),
            (
                "Host A (Pallavi)",
                "female",
                "excited",
                0.82,
                "புதிய மண் பானையில் பச்சரிசியும் வெல்லமும் பொங்கும்போது, குடும்பமே பொங்கலோ பொங்கல் என ஆர்ப்பரிப்பது மறக்க முடியாதது!",
                200,
            ),
            (
                "Host B (Valluvar)",
                "male",
                "cheerful",
                0.80,
                "மாட்டுப் பொங்கல், காணும் பொங்கல், இனிப்பு கரும்புடன் மகிழ்ச்சி பொங்கட்டும்! இனிய பொங்கல் வாழ்த்துக்கள்!",
                150,
            ),
        ],
    },
    {
        "code": "tanglish",
        "name": "Tanglish (தமிழ் + English)",
        "badge": "Chennai Tanglish",
        "female_voice": "ta-IN-PallaviNeural",
        "male_voice": "ta-IN-ValluvarNeural",
        "turns": [
            (
                "RJ Pallavi (Tanglish)",
                "female",
                "cheerful",
                0.85,
                "வணக்கம் மக்களே! Welcome to our Pongal special podcast! இன்னைக்கு festival vibe உண்மையிலேயே next level, இல்லையா?",
                190,
            ),
            (
                "RJ Valluvar (Tanglish)",
                "male",
                "excited",
                0.85,
                "ஆமாங்க, totally! வாசல்ல colorful கோலம், fresh கரும்பு, அப்புறம் மண் பானையில சர்க்கரைப் பொங்கல் பொங்கும்போது, பொங்கலோ பொங்கல்!",
                190,
            ),
            (
                "RJ Pallavi (Tanglish)",
                "female",
                "storyteller",
                0.78,
                "Bhogi-ல ஆரம்பிச்சு Thai Pongal, Mattu Pongal, Kaanum Pongal வரைக்கும், இது farmers-க்கும் nature-க்கும் நன்றி சொல்ற pure gratitude festival!",
                190,
            ),
            (
                "RJ Valluvar (Tanglish)",
                "male",
                "cheerful",
                0.85,
                "Hot சர்க்கரைப் பொங்கல், family time, non-stop happiness. எல்லாருக்கும் super joyful Happy Pongal!",
                150,
            ),
        ],
    },
    {
        "code": "en-IN",
        "name": "Indian English",
        "badge": "Indian English",
        "female_voice": "en-IN-NeerjaExpressiveNeural",
        "male_voice": "en-IN-PrabhatNeural",
        "turns": [
            (
                "Ananya (EN-IN)",
                "female",
                "cheerful",
                0.80,
                "Welcome to our festive podcast celebrating Pongal, Tamil Nadu's vibrant four-day harvest festival of gratitude!",
                200,
            ),
            (
                "Prabhat (EN-IN)",
                "male",
                "storyteller",
                0.75,
                "It begins with Bhogi bonfires, followed by Thai Pongal, honouring the Sun God, nature, and our hardworking farmers.",
                200,
            ),
            (
                "Ananya (EN-IN)",
                "female",
                "excited",
                0.82,
                "When sweet rice and jaggery boil over a terracotta pot, everyone cheers Pongalo Pongal! It symbolizes overflowing abundance.",
                200,
            ),
            (
                "Prabhat (EN-IN)",
                "male",
                "cheerful",
                0.78,
                "With Mattu Pongal, Kaanum Pongal, colorful kolams, and fresh sugarcane, we wish you a very Happy Pongal!",
                150,
            ),
        ],
    },
    {
        "code": "hi",
        "name": "Hindi (हिन्दी)",
        "badge": "Indian Native",
        "female_voice": "hi-IN-SwaraNeural",
        "male_voice": "hi-IN-MadhurNeural",
        "turns": [
            (
                "Swara (Hindi)",
                "female",
                "cheerful",
                0.80,
                "नमस्ते दोस्तों! आज के पॉडकास्ट में हम तमिलनाडु के प्यारे फसल उत्सव, पोंगल का जश्न मना रहे हैं!",
                200,
            ),
            (
                "Madhur (Hindi)",
                "male",
                "storyteller",
                0.75,
                "जी हाँ! भोगी से शुरू होने वाले इस त्योहार में सूर्य देव और किसानों का दिल से आभार माना जाता है।",
                200,
            ),
            (
                "Swara (Hindi)",
                "female",
                "excited",
                0.82,
                "मिट्टी के नए बर्तन में दूध, चावल और गुड़ उबलने पर पूरा परिवार खुशी से बोलता है, पोंगलो पोंगल!",
                200,
            ),
            (
                "Madhur (Hindi)",
                "male",
                "cheerful",
                0.78,
                "मीठे गन्ने, रंगोली और मट्टू व कानुम पोंगल के संग, आप सभी को पोंगल की ढेर सारी शुभकामनाएँ!",
                150,
            ),
        ],
    },
    {
        "code": "te",
        "name": "Telugu (తెలుగు)",
        "badge": "Indian Native",
        "female_voice": "te-IN-ShrutiNeural",
        "male_voice": "te-IN-MohanNeural",
        "turns": [
            (
                "Shruti (Telugu)",
                "female",
                "cheerful",
                0.80,
                "నమస్కారం! ఈ రోజు మన ప్రత్యేక పాడ్‌కాస్ట్‌లో తమిళ పంటల పండుగ పొంగల్ విశేషాలు తెలుసుకుందాం.",
                200,
            ),
            (
                "Mohan (Telugu)",
                "male",
                "storyteller",
                0.75,
                "అవును! భోగి మంటలతో మొదలై, థాయ్ పొంగల్ రోజున సూర్య భగవానుడికి మరియు రైతులకు కృతజ్ఞతలు తెలుపుతారు.",
                200,
            ),
            (
                "Shruti (Telugu)",
                "female",
                "excited",
                0.82,
                "కొత్త మట్టి కుండలో పాలు, బియ్యం, బెల్లం పొంగేటప్పుడు అందరూ పొంగలో పొంగల్ అని నినదించడం అద్భుతం!",
                200,
            ),
            (
                "Mohan (Telugu)",
                "male",
                "cheerful",
                0.78,
                "రంగురంగుల ముగ్గులు, తియ్యని చెరకుతో ప్రతి ఇల్లు కళకళలాడాలి. మీ అందరికీ పొంగల్ శుభాకాంక్షలు!",
                150,
            ),
        ],
    },
    {
        "code": "kn",
        "name": "Kannada (ಕನ್ನಡ)",
        "badge": "Indian Native",
        "female_voice": "kn-IN-SapnaNeural",
        "male_voice": "kn-IN-GaganNeural",
        "turns": [
            (
                "Sapna (Kannada)",
                "female",
                "cheerful",
                0.80,
                "ನಮಸ್ಕಾರ ಸ್ನೇಹಿತರೆ! ಇಂದಿನ ಪಾಡ್‌ಕಾస్ట్‌ನಲ್ಲಿ ತಮಿಳುನಾಡಿನ ಸುಗ್ಗಿ ಹಬ್ಬವಾದ ಪೊಂಗಲ್ ಬಗ್ಗೆ ಮಾತನಾಡೋಣ.",
                200,
            ),
            (
                "Gagan (Kannada)",
                "male",
                "storyteller",
                0.75,
                "ಹೌದು! ಭೋಗಿಯಿಂದ ಶುರುವಾಗುವ ಈ ಹಬ್ಬದಲ್ಲಿ ಸೂರ್ಯ ದೇವರಿಗೆ, ಪ್ರಕೃತಿಗೆ ಮತ್ತು ರೈತರಿಗೆ ಧನ್ಯವಾದ ಸಲ್ಲಿಸುತ್ತಾರೆ.",
                200,
            ),
            (
                "Sapna (Kannada)",
                "female",
                "excited",
                0.82,
                "ಹೊಸ ಮಣ್ಣಿನ ಮಡಕೆಯಲ್ಲಿ ಹಾಲು, ಅಕ್ಕಿ, ಬೆಲ್ಲ ಉಕ್ಕಿ ಬರುವಾಗ ಎಲ್ಲರೂ ಪೊಂಗಲೋ ಪೊಂಗಲ್ ಎಂದು ಕೂಗುವುದು ಎಷ್ಟು ಸೊಗಸು!",
                200,
            ),
            (
                "Gagan (Kannada)",
                "male",
                "cheerful",
                0.78,
                "ಸಿಹಿ ಕಬ್ಬು, ರಂಗೋಲಿ, ಮಟ್ಟು ಹಾಗೂ ಕಾಣುಮ್ ಪೊಂಗಲ್ ಸಂಭ್ರಮ ಸಮೃದ್ಧಿ ತರಲಿ. ಎಲ್ಲರಿಗೂ ಪೊಂಗಲ್ ಶುಭಾಶಯಗಳು!",
                150,
            ),
        ],
    },
    {
        "code": "ml",
        "name": "Malayalam (മലയാളം)",
        "badge": "Indian Native",
        "female_voice": "ml-IN-SobhanaNeural",
        "male_voice": "ml-IN-MidhunNeural",
        "turns": [
            (
                "Sobhana (Malayalam)",
                "female",
                "cheerful",
                0.80,
                "നമസ്കാരം കൂട്ടുകാരെ! ഇന്നത്തെ നമ്മുടെ പ്രത്യേക പോഡ്‌കാസ്റ്റിൽ തമിഴ്നാടിന്റെ പ്രിയപ്പെട്ട വിളവെടുപ്പ് ഉത്സവമായ പൊങ്കലിനെക്കുറിച്ചാണ് സംസാരിക്കുന്നത്.",
                220,
            ),
            (
                "Midhun (Malayalam)",
                "male",
                "storyteller",
                0.75,
                "അതെ! ഭോഗി ആഘോഷത്തോടെ തുടങ്ങുന്ന ഈ നാലു ദിവസത്തെ ഉത്സവത്തിൽ സൂര്യഭഗവാനും കർഷകർക്കും പ്രകൃതിക്കും നന്ദി അർപ്പിക്കുന്നു.",
                220,
            ),
            (
                "Sobhana (Malayalam)",
                "female",
                "excited",
                0.82,
                "പുതിയ മൺകലത്തിൽ പാലും പച്ചരിയും ശർക്കരയും തിളച്ചു തൂവുമ്പോൾ എല്ലാവരും ചേർന്ന് പൊങ്കലോ പൊങ്കൽ എന്ന് ആർത്തുവിളിക്കുന്നത് കാണാൻ എന്ത് ഭംഗിയാണ്!",
                220,
            ),
            (
                "Midhun (Malayalam)",
                "male",
                "cheerful",
                0.78,
                "മധുരമുള്ള കരിമ്പും വർണ്ണക്കോളങ്ങളും മാട്ടുപ്പൊങ്കലും കാണുംപൊങ്കലും എല്ലാവർക്കും ഐശ്വര്യം കൊണ്ടുവരട്ടെ. ഏവർക്കും ഹൃദയം നിറഞ്ഞ പൊങ്കൽ ആശംസകൾ!",
                160,
            ),
        ],
    },
    {
        "code": "mr",
        "name": "Marathi (मराठी)",
        "badge": "Indian Native",
        "female_voice": "mr-IN-AarohiNeural",
        "male_voice": "mr-IN-ManoharNeural",
        "turns": [
            (
                "Aarohi (Marathi)",
                "female",
                "cheerful",
                0.80,
                "नमस्कार! आजच्या खास पॉडकास्टमध्ये आपण तमिळनाडूतील सुगीच्या सणाबद्दल, पोंगलद्दल बोलणार आहोत.",
                200,
            ),
            (
                "Manohar (Marathi)",
                "male",
                "storyteller",
                0.75,
                "होय! भोगीपासून सुरू होणाऱ्या या सणात सूर्यदेव, निसर्ग आणि शेतकऱ्यांचे मनःपूर्वक आभार मानले जातात.",
                200,
            ),
            (
                "Aarohi (Marathi)",
                "female",
                "excited",
                0.82,
                "मातीच्या भांड्यात दूध, तांदूळ आणि गूळ उकळताना सगळे आनंदाने पोंगलो पोंगल असा जयघोष करतात!",
                200,
            ),
            (
                "Manohar (Marathi)",
                "male",
                "cheerful",
                0.78,
                "सुंदर रांगोळी, गोड ऊस आणि कौटुंबिक आनंदासह सर्वांना पोंगलच्या हार्दिक शुभेच्छा!",
                150,
            ),
        ],
    },
    {
        "code": "bn",
        "name": "Bengali (বাংলা)",
        "badge": "Indian Native",
        "female_voice": "bn-IN-TanishaaNeural",
        "male_voice": "bn-IN-BashkarNeural",
        "turns": [
            (
                "Tanishaa (Bengali)",
                "female",
                "cheerful",
                0.80,
                "নমস্কার বন্ধুরা! আজকের বিশেষ পডকাস্টে আমরা উদযাপন করছি তামিলনাড়ুর ফসল কাটার উৎসব, পোঙ্গল!",
                200,
            ),
            (
                "Bashkar (Bengali)",
                "male",
                "storyteller",
                0.75,
                "ঠিক বলেছেন! ভোগী দিয়ে শুরু হয়ে থাই পোঙ্গলে সূর্যদেব, প্রকৃতি আর কৃষকদের কৃতজ্ঞতা জানানো হয়।",
                200,
            ),
            (
                "Tanishaa (Bengali)",
                "female",
                "excited",
                0.82,
                "নতুন মাটির হাঁড়িতে দুধ, চাল আর গুড় উথলে উঠলে সবাই আনন্দে ধ্বনি তোলে, পোঙ্গলো পোঙ্গল!",
                200,
            ),
            (
                "Bashkar (Bengali)",
                "male",
                "cheerful",
                0.78,
                "রঙিন আলপনা, মিষ্টি আখ আর পরিবারের ভালোবাসায় জীবন ভরে উঠুক। সবাইকে জানাই শুভ পোঙ্গল!",
                150,
            ),
        ],
    },
    {
        "code": "gu",
        "name": "Gujarati (ગુજરાતી)",
        "badge": "Indian Native",
        "female_voice": "gu-IN-DhwaniNeural",
        "male_voice": "gu-IN-NiranjanNeural",
        "turns": [
            (
                "Dhwani (Gujarati)",
                "female",
                "cheerful",
                0.80,
                "નમસ્તે મિત્રો! આજના પોડકાસ્ટમાં આપણે તમિલનાડુના ભવ્ય લણણીના તહેવાર, પોંગલ વિશે વાત કરીશું.",
                200,
            ),
            (
                "Niranjan (Gujarati)",
                "male",
                "storyteller",
                0.75,
                "બિલકુલ! ભોગીથી શરૂ થતા આ ઉત્સવમાં સૂર્યદેવ, પ્રકૃતિ અને ખેડૂતોનો હૃદયપૂર્વક આભાર મનાય છે.",
                200,
            ),
            (
                "Dhwani (Gujarati)",
                "female",
                "excited",
                0.82,
                "માટીના ઘડામાં દૂધ, ચોખા અને ગોળ ઉભરાય ત્યારે સૌ ખુશીથી બોલી ઉઠે છે, પોંગલો પોંગલ!",
                200,
            ),
            (
                "Niranjan (Gujarati)",
                "male",
                "cheerful",
                0.78,
                "રંગોળી, મીઠી શેરડી અને પરિવારની ખુશીઓ સાથે સૌને પોંગલની હાર્દિક શુભેચ્છાઓ!",
                150,
            ),
        ],
    },
    {
        "code": "ur",
        "name": "Urdu (اردو)",
        "badge": "Indian Native",
        "female_voice": "ur-IN-GulNeural",
        "male_voice": "ur-IN-SalmanNeural",
        "turns": [
            (
                "Gul (Urdu)",
                "female",
                "cheerful",
                0.80,
                "السلام علیکم دوستو! آج کے پوڈکاسٹ میں ہم تمل ناڈو کے خوبصورت فصلی تہوار، پونگل کا ذکر کر رہے ہیں۔",
                200,
            ),
            (
                "Salman (Urdu)",
                "male",
                "storyteller",
                0.75,
                "جی ہاں! بھوگی سے شروع ہونے والے اس تہوار میں سورج، قدرت اور کسانوں کا شکریہ ادا کیا جاتا ہے۔",
                200,
            ),
            (
                "Gul (Urdu)",
                "female",
                "excited",
                0.82,
                "مٹی کی ہانڈی میں دودھ، چاول اور گڑ ابل کر باہر آئیں تو پورا خاندان پکارتا ہے، پونگلو پونگل!",
                200,
            ),
            (
                "Salman (Urdu)",
                "male",
                "cheerful",
                0.78,
                "میٹھے گنے، رنگین کولم اور اپنوں کی محبت سے بھرا یہ تہوار مبارک ہو۔ آپ سب کو پونگل مبارک!",
                150,
            ),
        ],
    },
    {
        "code": "es",
        "name": "Spanish (Español)",
        "badge": "Global",
        "female_voice": "es-MX-DaliaNeural",
        "male_voice": "es-ES-AlvaroNeural",
        "turns": [
            (
                "Dalia (Spanish)",
                "female",
                "cheerful",
                0.80,
                "¡Hola a todos! Bienvenidos a nuestro pódcast especial sobre Pongal, el vibrante festival tamil de la cosecha en el sur de la India.",
                220,
            ),
            (
                "Alvaro (Spanish)",
                "male",
                "storyteller",
                0.75,
                "Durante cuatro días maravillosos, desde Bhogi hasta Kaanum Pongal, las familias agradecen al sol, a la naturaleza y a los agricultores por una cosecha abundante.",
                220,
            ),
            (
                "Dalia (Spanish)",
                "female",
                "excited",
                0.82,
                "Cuando el arroz con leche y panela hierve y se desborda de la olla de barro, todos celebran gritando: ¡Pongalo Pongal! Es un símbolo hermoso de prosperidad.",
                220,
            ),
            (
                "Alvaro (Spanish)",
                "male",
                "cheerful",
                0.78,
                "Con caña de azúcar fresca, diseños coloridos de kolam y alegría en familia, les deseamos a todos un muy feliz Pongal!",
                160,
            ),
        ],
    },
    {
        "code": "fr",
        "name": "French (Français)",
        "badge": "Global",
        "female_voice": "fr-FR-DeniseNeural",
        "male_voice": "fr-FR-HenriNeural",
        "turns": [
            (
                "Denise (French)",
                "female",
                "cheerful",
                0.80,
                "Bonjour à tous ! Bienvenue dans notre podcast dédié à Pongal, la magnifique fête tamoule des moissons célébrée dans le sud de l'Inde.",
                220,
            ),
            (
                "Henri (French)",
                "male",
                "storyteller",
                0.75,
                "Pendant quatre jours lumineux, de Bhogi à Kaanum Pongal, les familles remercient le soleil, la terre nourricière et les agriculteurs pour leur récolte généreuse.",
                220,
            ),
            (
                "Denise (French)",
                "female",
                "excited",
                0.82,
                "Lorsque le riz au lait sucré déborde du pot en terre cuite, toute la maison s'écrie avec joie : Pongalo Pongal ! Un instant plein de chaleur et d'abondance.",
                220,
            ),
            (
                "Henri (French)",
                "male",
                "cheerful",
                0.78,
                "Entre canne à sucre fraîche, kolams colorés et retrouvailles familiales, nous vous souhaitons à toutes et à tous un merveilleux Pongal !",
                160,
            ),
        ],
    },
    {
        "code": "de",
        "name": "German (Deutsch)",
        "badge": "Global",
        "female_voice": "de-DE-KatjaNeural",
        "male_voice": "de-DE-ConradNeural",
        "turns": [
            (
                "Katja (German)",
                "female",
                "cheerful",
                0.80,
                "Hallo und herzlich willkommen zu unserem Podcast über Pongal, das strahlende tamilische Erntedankfest in Südindien!",
                220,
            ),
            (
                "Conrad (German)",
                "male",
                "storyteller",
                0.75,
                "Vier Tage lang feiern Familien von Bhogi bis Kaanum Pongal und danken der Sonne, der Natur und den Bauern für eine reiche Ernte.",
                220,
            ),
            (
                "Katja (German)",
                "female",
                "excited",
                0.82,
                "Wenn der süße Milchreis im traditionellen Tontopf überkocht, jubeln alle voller Freude: Pongalo Pongal! Das steht für Glück und Überfluss.",
                220,
            ),
            (
                "Conrad (German)",
                "male",
                "cheerful",
                0.78,
                "Mit frischem Zuckerrohr, farbenfrohen Kolam-Mustern und herzlicher Gemeinschaft wünschen wir euch allen ein wunderbares Pongal-Fest!",
                160,
            ),
        ],
    },
    {
        "code": "ja",
        "name": "Japanese (日本語)",
        "badge": "Global",
        "female_voice": "ja-JP-NanamiNeural",
        "male_voice": "ja-JP-KeitaNeural",
        "turns": [
            (
                "Nanami (Japanese)",
                "female",
                "cheerful",
                0.80,
                "みなさんこんにちは！今日は南インド・タミルの美しい収穫祭、ポンガルをご紹介します。",
                200,
            ),
            (
                "Keita (Japanese)",
                "male",
                "storyteller",
                0.75,
                "四日間のお祭りでは、太陽と自然の恵み、そして農家の方々へ心から感謝を捧げます。",
                200,
            ),
            (
                "Nanami (Japanese)",
                "female",
                "excited",
                0.82,
                "新しい土鍋でお米とミルク、黒糖がふきこぼれる瞬間、みんなで「ポンガロ・ポンガル！」と歓声を上げます！",
                200,
            ),
            (
                "Keita (Japanese)",
                "male",
                "cheerful",
                0.78,
                "甘いサトウキビと色鮮やかなコーラムに包まれるお祭り。みなさん、素敵なポンガルをお過ごしください！",
                150,
            ),
        ],
    },
    {
        "code": "ko",
        "name": "Korean (한국어)",
        "badge": "Global",
        "female_voice": "ko-KR-SunHiNeural",
        "male_voice": "ko-KR-InJoonNeural",
        "turns": [
            (
                "SunHi (Korean)",
                "female",
                "cheerful",
                0.80,
                "안녕하세요! 오늘은 남인도 타밀의 따뜻한 추수 감사 축제, 퐁갈을 소개해 드립니다.",
                200,
            ),
            (
                "InJoon (Korean)",
                "male",
                "storyteller",
                0.75,
                "나흘간 이어지는 이 축제는 태양과 자연, 그리고 농부들께 감사의 마음을 전하는 날이에요.",
                200,
            ),
            (
                "SunHi (Korean)",
                "female",
                "excited",
                0.82,
                "질그릇에서 우유와 쌀, 야자설탕이 끓어 넘칠 때 온 가족이 함께 퐁갈로 퐁갈을 외치는 순간이 감동적이에요!",
                200,
            ),
            (
                "InJoon (Korean)",
                "male",
                "cheerful",
                0.78,
                "달콤한 사탕수수와 알록달록한 콜람, 가족의 웃음이 가득한 축제! 모두 행복한 퐁갈 되세요!",
                150,
            ),
        ],
    },
    {
        "code": "ar",
        "name": "Arabic (العربية)",
        "badge": "Global",
        "female_voice": "ar-SA-ZariyahNeural",
        "male_voice": "ar-SA-HamedNeural",
        "turns": [
            (
                "Zariyah (Arabic)",
                "female",
                "cheerful",
                0.80,
                "مرحباً بكم! نحتفل اليوم في بودكاستنا بمهرجان بونغال، عيد الحصاد التاميلي المبهج في جنوب الهند.",
                200,
            ),
            (
                "Hamed (Arabic)",
                "male",
                "storyteller",
                0.75,
                "يمتد المهرجان لأربعة أيام تشكر فيها العائلات الشمس والطبيعة والمزارعين على موسم حصاد وفير.",
                200,
            ),
            (
                "Zariyah (Arabic)",
                "female",
                "excited",
                0.82,
                "وعندما يفيض الأرز بالحليب والسكر من القدر الفخاري، يهتف الجميع بفرح: بونغالو بونغال!",
                200,
            ),
            (
                "Hamed (Arabic)",
                "male",
                "cheerful",
                0.78,
                "مع قصب السكر الحلو ورسوم الكولام الملونة ودفء العائلة، نتمنى لكم جميعاً بونغال سعيداً ومباركاً!",
                150,
            ),
        ],
    },
]


def _make_chapter_chime(dst_wav: Path, sr: int = 24000, duration_sec: float = 0.72) -> Path:
    """Synthesize a gentle, warm festive South Indian harp/temple-bell transition sting."""
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)
    # Warm D-major pentatonic shimmer (Sa-Pa-Ga-Sa: D5, A5, F#5, D6)
    notes = [(587.33, 0.00, 0.42), (880.00, 0.09, 0.34), (739.99, 0.17, 0.28), (1174.66, 0.24, 0.22)]
    sig = np.zeros(n, dtype=np.float32)
    for freq, onset, amp in notes:
        dt = np.maximum(0.0, t - onset)
        active = (t >= onset).astype(np.float32)
        env = active * (1.0 - np.exp(-dt * 120.0)) * np.exp(-dt * 6.2)
        tone = (
            0.70 * np.sin(2.0 * np.pi * freq * dt)
            + 0.22 * np.sin(2.0 * np.pi * (freq * 2.0) * dt)
            + 0.08 * np.sin(2.0 * np.pi * (freq * 3.0) * dt)
        )
        sig += (tone * env * amp).astype(np.float32)

    fade_out = np.linspace(1.0, 0.0, int(0.14 * sr), dtype=np.float32)
    sig[-len(fade_out) :] *= fade_out
    peak = float(np.max(np.abs(sig)) + 1e-8)
    sig = sig * (0.28 / peak)
    sf.write(str(dst_wav), sig.astype(np.float32), sr, subtype="PCM_16")
    return dst_wav


def _make_festive_dawn_bed(dst_wav: Path, duration_sec: float, sr: int = 44100) -> Path:
    """Generate a subtle, warm Carnatic tanpura-inspired dawn podcast ambience bed (stereo)."""
    n = int(round(duration_sec * sr))
    t = np.linspace(0.0, duration_sec, n, dtype=np.float32)
    rng = np.random.default_rng(1401)  # Jan 14 Pongal seed!

    # Warm Tanpura drone (D2=73.42, A2=110.0, D3=146.83, F#3=185.0, A3=220.0) with gentle breathing LFO
    lfo1 = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.085 * t)
    lfo2 = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.062 * t + 1.3)
    drone_l = (
        0.22 * np.sin(2.0 * np.pi * 146.83 * t) * (0.75 + 0.25 * lfo1)
        + 0.16 * np.sin(2.0 * np.pi * 220.00 * t) * (0.70 + 0.30 * lfo2)
        + 0.10 * np.sin(2.0 * np.pi * 293.66 * t) * (0.65 + 0.35 * lfo1)
        + 0.06 * np.sin(2.0 * np.pi * 369.99 * t) * (0.60 + 0.40 * lfo2)
    )
    drone_r = (
        0.22 * np.sin(2.0 * np.pi * 146.83 * t + 0.25) * (0.75 + 0.25 * lfo2)
        + 0.16 * np.sin(2.0 * np.pi * 220.00 * t + 0.45) * (0.70 + 0.30 * lfo1)
        + 0.10 * np.sin(2.0 * np.pi * 293.66 * t + 0.30) * (0.65 + 0.35 * lfo2)
        + 0.06 * np.sin(2.0 * np.pi * 440.00 * t + 0.20) * (0.55 + 0.45 * lfo1)
    )

    # Gentle soft rhythmic tanpura pluck shimmer every ~4.5s (very mellow, never distracts from vocals)
    plucks_l = np.zeros(n, dtype=np.float32)
    plucks_r = np.zeros(n, dtype=np.float32)
    pluck_freqs = [293.66, 220.00, 185.00, 220.00, 293.66, 329.63]
    pos_s = 0.8
    idx = 0
    while pos_s < duration_sec - 2.0:
        f = pluck_freqs[idx % len(pluck_freqs)]
        start_i = int(pos_s * sr)
        plen = min(int(2.2 * sr), n - start_i)
        if plen > 256:
            tp = np.arange(plen, dtype=np.float32) / sr
            penv = (1.0 - np.exp(-tp * 45.0)) * np.exp(-tp * 2.1)
            ptone = (0.7 * np.sin(2.0 * np.pi * f * tp) + 0.3 * np.sin(2.0 * np.pi * f * 2.0 * tp)) * penv * 0.10
            if idx % 2 == 0:
                plucks_l[start_i : start_i + plen] += ptone * 1.1
                plucks_r[start_i : start_i + plen] += ptone * 0.85
            else:
                plucks_l[start_i : start_i + plen] += ptone * 0.85
                plucks_r[start_i : start_i + plen] += ptone * 1.1
        pos_s += 3.8 + float(rng.uniform(-0.3, 0.4))
        idx += 1

    # Ultra-soft warm pink morning breeze under 900Hz (zero high-frequency hiss)
    white = rng.standard_normal(n).astype(np.float32)
    sos_lp = sps.butter(3, 650.0 / (sr * 0.5), btype="low", output="sos")
    breeze = sps.sosfilt(sos_lp, white).astype(np.float32) * 0.015

    left = (drone_l + plucks_l + breeze).astype(np.float32)
    right = (drone_r + plucks_r + breeze * 0.95).astype(np.float32)

    # Low-pass keep bed warm & out of the vocal 2-5 kHz intelligibility band
    sos_warm = sps.butter(2, 1600.0 / (sr * 0.5), btype="low", output="sos")
    left = sps.sosfilt(sos_warm, left).astype(np.float32)
    right = sps.sosfilt(sos_warm, right).astype(np.float32)

    # Gentle fade in/out
    fi = min(int(1.2 * sr), n // 4)
    fo = min(int(2.0 * sr), n // 4)
    left[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    right[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)
    left[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
    right[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)

    stereo = np.stack([left, right], axis=1)
    peak = float(np.max(np.abs(stereo)) + 1e-8)
    stereo = stereo * (0.26 / peak)
    sf.write(str(dst_wav), stereo.astype(np.float32), sr, subtype="PCM_16")
    return dst_wav


def _time_fit_chapter_wav(src_wav: Path, dst_wav: Path, target_sec: float = TARGET_CHAPTER_SEC) -> tuple[float, float]:
    """Precision-fit a chapter WAV to ~30.0s with transparent pitch-preserving broadcast timing.

    - If duration is already in [28.8s, 31.2s]: pad/trim gently with room-tone tail to ~30.0s.
    - If slightly outside: apply subtle pitch-preserving FFmpeg `atempo` (clamped to 0.90–1.12)
      and pad any tiny remaining margin with quiet room tone so speech stays 100% natural.
    Returns (final_duration_sec, applied_tempo).
    """
    info = get_media_info(src_wav)
    dur = float(info.duration)
    tempo = 1.0

    work_wav = src_wav
    if dur > MAX_CHAPTER_SEC:
        tempo = min(1.18, dur / target_sec)
        tmp = dst_wav.with_suffix(".tempo.wav")
        _run_ffmpeg(
            [
                "-i",
                str(src_wav),
                "-af",
                f"atempo={tempo:.4f}",
                "-ar",
                "24000",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(tmp),
            ]
        )
        work_wav = tmp
        dur = float(get_media_info(work_wav).duration)
    elif dur < MIN_CHAPTER_SEC:
        # Gentle slow-down only up to 0.91x so voices never sound sluggish; fill any remainder with natural room-tone pause
        desired_tempo = max(0.91, dur / target_sec)
        if desired_tempo < 0.99:
            tempo = desired_tempo
            tmp = dst_wav.with_suffix(".tempo.wav")
            _run_ffmpeg(
                [
                    "-i",
                    str(src_wav),
                    "-af",
                    f"atempo={tempo:.4f}",
                    "-ar",
                    "24000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(tmp),
                ]
            )
            work_wav = tmp
            dur = float(get_media_info(work_wav).duration)

    data, sr = sf.read(str(work_wav), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)

    target_samples = int(round(target_sec * sr))
    if len(data) < target_samples:
        # Distribute subtle room tone breath cleanly (30% intro breath, 70% outro breath)
        pad_total = target_samples - len(data)
        pad_pre = min(int(0.28 * sr), int(pad_total * 0.25))
        pad_post = pad_total - pad_pre
        rng = np.random.default_rng(abs(hash(dst_wav.name)) % (2**32 - 1))
        pre = rng.standard_normal(pad_pre).astype(np.float32) * 0.0004
        post = rng.standard_normal(pad_post).astype(np.float32) * 0.0004
        data = np.concatenate([pre, data, post])

    # Normalize chapter speech RMS gently for consistent loudness across all 17 languages before mastering
    rms = float(np.sqrt(np.mean(data * data)) + 1e-8)
    gain = min(2.5, 0.14 / rms)
    data = np.clip(data * gain, -0.95, 0.95).astype(np.float32)

    sf.write(str(dst_wav), data, sr, subtype="PCM_16")
    if work_wav != src_wav:
        work_wav.unlink(missing_ok=True)
    return round(len(data) / sr, 2), round(tempo, 3)


async def _render_chapter(
    sem: asyncio.Semaphore,
    chap_idx: int,
    chap: dict[str, Any],
) -> dict[str, Any]:
    code = chap["code"]
    chap_dir = WORK_DIR / f"chap_{chap_idx:02d}_{code}"
    chap_dir.mkdir(parents=True, exist_ok=True)

    turn_wavs: list[tuple[Path, int, str, str, str]] = []
    for t_idx, (speaker, gender_key, expr, style, text, pause_ms) in enumerate(chap["turns"]):
        vid = chap["female_voice"] if gender_key == "female" else chap["male_voice"]
        async with sem:
            res = await synthesize_speech_async(
                text=text,
                voice_id=vid,
                output_format="wav",
                expression=expr,
                style=style,
                language=None if code == "tanglish" else code,
                save_history=False,
            )
        dst = chap_dir / f"turn_{t_idx+1}.wav"
        Path(res["audio_path"]).replace(dst)
        turn_wavs.append((dst, pause_ms, speaker, expr, text))

    # Concatenate chapter turns into one mono 24kHz WAV & track turn sub-timings
    sr = 24000
    pieces: list[np.ndarray] = []
    turn_rel_timings: list[dict[str, Any]] = []
    cursor = 0.0
    for idx, (wpath, pause_ms, speaker, expr, text) in enumerate(turn_wavs):
        tmp_24 = wpath.with_suffix(".24k.wav")
        extract_audio_wav(wpath, tmp_24, sample_rate=sr, mono=True)
        seg, _ = sf.read(str(tmp_24), dtype="float32", always_2d=False)
        tmp_24.unlink(missing_ok=True)
        if seg.ndim > 1:
            seg = seg.mean(axis=1)
        # Trim dead leading/trailing silence (< -46 dB) while keeping 35ms natural breath
        nz = np.where(np.abs(seg) > 0.005)[0]
        if len(nz) > 0:
            s0 = max(0, int(nz[0]) - int(0.035 * sr))
            s1 = min(len(seg), int(nz[-1]) + int(0.045 * sr))
            seg = seg[s0:s1]
        # Per-turn loudness balance between male & female co-hosts
        rms = float(np.sqrt(np.mean(seg * seg)) + 1e-8)
        seg = np.clip(seg * min(2.4, 0.14 / rms), -0.95, 0.95).astype(np.float32)

        seg_dur = len(seg) / sr
        turn_rel_timings.append(
            {
                "speaker": speaker,
                "expression": expr,
                "text": text,
                "rel_start": cursor,
                "rel_end": cursor + seg_dur,
            }
        )
        pieces.append(seg)
        cursor += seg_dur
        if idx < len(turn_wavs) - 1 and pause_ms > 0:
            gap = np.zeros(int(round(pause_ms / 1000.0 * sr)), dtype=np.float32)
            pieces.append(gap)
            cursor += pause_ms / 1000.0

    raw_chap_wav = chap_dir / f"{code}_raw.wav"
    sf.write(str(raw_chap_wav), np.concatenate(pieces), sr, subtype="PCM_16")
    raw_dur = round(cursor, 2)

    fitted_wav = chap_dir / f"{code}_30s.wav"
    final_dur, tempo = _time_fit_chapter_wav(raw_chap_wav, fitted_wav, target_sec=TARGET_CHAPTER_SEC)

    # Scale relative turn timestamps by tempo if tempo adjusted
    for tr in turn_rel_timings:
        tr["rel_start"] = round(tr["rel_start"] / tempo, 2)
        tr["rel_end"] = round(min(final_dur, tr["rel_end"] / tempo), 2)

    print(
        f"  [{chap_idx+1:02d}/{len(PONGAL_CHAPTERS)}] {chap['name']:<26} raw={raw_dur:>5.2f}s -> fitted={final_dur:>5.2f}s (tempo={tempo:.3f})",
        flush=True,
    )
    return {
        "index": chap_idx + 1,
        "code": code,
        "name": chap["name"],
        "badge": chap["badge"],
        "voices": [chap["female_voice"], chap["male_voice"]],
        "raw_duration_sec": raw_dur,
        "duration_sec": final_dur,
        "tempo_applied": tempo,
        "wav_path": str(fitted_wav),
        "turns": turn_rel_timings,
    }


async def generate_pongal_podcast() -> dict[str, Any]:
    t_total = time.perf_counter()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Starting Pongal 17-Language Podcast synthesis ({len(PONGAL_CHAPTERS)} chapters × ~30s)...", flush=True)
    sem = asyncio.Semaphore(3)
    tasks = [_render_chapter(sem, i, ch) for i, ch in enumerate(PONGAL_CHAPTERS)]
    chapters = await asyncio.gather(*tasks)

    # Create gentle transition chime between chapters
    chime_wav = WORK_DIR / "chapter_chime.wav"
    _make_chapter_chime(chime_wav, sr=24000, duration_sec=0.72)
    chime_data, sr = sf.read(str(chime_wav), dtype="float32", always_2d=False)
    chime_dur = len(chime_data) / sr
    short_breath = np.zeros(int(0.18 * sr), dtype=np.float32)

    # Stitch all 17 chapters into ONE single continuous track with exact chapter & SRT timestamps
    lead_in_sec = 0.80  # Matches mix_multitrack_pro intro_lead_sec
    cursor_sec = lead_in_sec
    all_audio: list[np.ndarray] = []
    srt_segments: list[dict[str, Any]] = []
    chapter_manifest: list[dict[str, Any]] = []

    for idx, ch in enumerate(chapters):
        if idx > 0:
            all_audio.append(short_breath)
            cursor_sec += len(short_breath) / sr
            all_audio.append(chime_data)
            cursor_sec += chime_dur
            all_audio.append(short_breath)
            cursor_sec += len(short_breath) / sr

        chap_start = round(cursor_sec, 2)
        seg, _ = sf.read(ch["wav_path"], dtype="float32", always_2d=False)
        all_audio.append(seg)
        chap_dur = len(seg) / sr
        chap_end = round(chap_start + chap_dur, 2)
        cursor_sec += chap_dur

        for tr in ch["turns"]:
            srt_segments.append(
                {
                    "start": round(chap_start + tr["rel_start"], 2),
                    "end": round(min(chap_end, chap_start + tr["rel_end"]), 2),
                    "speaker": f"[{ch['name']}] {tr['speaker']}",
                    "text": tr["text"],
                }
            )

        chapter_manifest.append(
            {
                "index": ch["index"],
                "code": ch["code"],
                "name": ch["name"],
                "badge": ch["badge"],
                "voices": ch["voices"],
                "start_sec": chap_start,
                "end_sec": chap_end,
                "duration_sec": round(chap_dur, 2),
                "raw_duration_sec": ch["raw_duration_sec"],
                "tempo_applied": ch["tempo_applied"],
                "turns": ch["turns"],
            }
        )

    dialogue_full_wav = WORK_DIR / "pongal_all_17_dialogue.wav"
    sf.write(str(dialogue_full_wav), np.concatenate(all_audio), sr, subtype="PCM_16")
    dlg_dur = float(get_media_info(dialogue_full_wav).duration)
    print(f"Stitched 17-language dialogue track: {dlg_dur:.2f}s", flush=True)

    # Save synchronized SRT subtitles
    srt_path = SAMPLES_DIR / "pongal_multilingual_podcast.srt"
    srt_path.write_text(segments_to_srt(srt_segments), encoding="utf-8")

    # Generate warm Carnatic dawn acoustic podcast ambience bed matching full track length
    bed_wav = WORK_DIR / "pongal_dawn_bed.wav"
    _make_festive_dawn_bed(bed_wav, duration_sec=dlg_dur + 4.0, sr=44100)

    # Save unmastered raw mix for transparency / comparison
    raw_mp3 = SAMPLES_DIR / "pongal_multilingual_podcast_raw.mp3"
    convert_audio(dialogue_full_wav, raw_mp3, output_format="mp3", bitrate="128k")
    raw_qc = analyze_audio_qc(raw_mp3)

    # Run Senior Sound Engineer frequency-carved multi-track mixing & Broadcast Mastering (-16 LUFS)
    # Using 'indian_cinema_dub' preset (-16 LUFS / -1 dBTP) which preserves Indian retroflex consonants
    # (2.6-4.8 kHz) while keeping Podcast Broadcast loudness & warm low-end!
    print("Mastering final single-track podcast with Sound Engineer frequency-carved mix & EBU R128...", flush=True)
    master_mp3 = SAMPLES_DIR / "pongal_multilingual_podcast_master.mp3"
    mix_res = mix_multitrack_pro(
        voice_path=dialogue_full_wav,
        bed_path=bed_wav,
        out_path=master_mp3,
        bed_volume=0.16,
        lead_in_sec=lead_in_sec,
        outro_tail_sec=2.0,
        preset="indian_cinema_dub",
    )
    master_qc = mix_res["after_qc"]

    total_elapsed = round(time.perf_counter() - t_total, 2)
    report = {
        "title": "Pongal: The Tamil Harvest Festival — 17-Language Special Podcast (Including Tanglish)",
        "subtitle": "Single Continuous Broadcast-Mastered Track • 17 Languages × ~30s Each • Authentic 2-Host Expressions",
        "filename": master_mp3.name,
        "raw_filename": raw_mp3.name,
        "srt_filename": srt_path.name,
        "language_count": len(chapter_manifest),
        "total_duration_sec": round(float(get_media_info(master_mp3).duration), 2),
        "file_size_mb": round(master_mp3.stat().st_size / (1024 * 1024), 2),
        "production_elapsed_sec": total_elapsed,
        "mastering_preset": "indian_cinema_dub (-16 LUFS Podcast & Native Consonant Clarity)",
        "qc_before": raw_qc,
        "qc_after": master_qc,
        "chapters": chapter_manifest,
    }
    report_path = SAMPLES_DIR / "pongal_podcast_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== PONGAL 17-LANGUAGE PODCAST COMPLETE ===", flush=True)
    print(f"Master MP3 : {master_mp3} ({report['total_duration_sec']}s, {report['file_size_mb']} MB)", flush=True)
    print(
        f"QC Before  : {raw_qc['integrated_lufs']} LUFS | Peak {raw_qc['true_peak_dbtp']} dBTP | Broadcast={raw_qc['broadcast_compliant']}",
        flush=True,
    )
    print(
        f"QC After   : {master_qc['integrated_lufs']} LUFS | Peak {master_qc['true_peak_dbtp']} dBTP | LRA {master_qc['lra_lu']} LU | SNR {master_qc['snr_db']} dB | Broadcast={master_qc['broadcast_compliant']}",
        flush=True,
    )
    print(f"Total Time : {total_elapsed}s", flush=True)
    return report


if __name__ == "__main__":
    asyncio.run(generate_pongal_podcast())
