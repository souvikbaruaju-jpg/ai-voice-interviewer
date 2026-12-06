import csv
import datetime
import json
import os
import re
import smtplib
import urllib.request
from email.message import EmailMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("PORT", 8000))
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "llama3.2"
GROQ_MODEL = "llama-3.1-8b-instant"

DATA_FILE = "vaanihire_data.json"
RESULTS_CSV = "voice_screening_results.csv"
TRANSCRIPTS_DIR = "interviews"
os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)

def load_jd():
    if os.path.exists("jd.txt"):
        with open("jd.txt", "r", encoding="utf-8") as f:
            return f.read().strip()[:2000]
    return "Corporate hiring role in India. Assess relevant experience, core skills, CTC in LPA, notice period, and location fit."

def load_data():
    default = {
        "engine": "groq" if os.environ.get("GROQ_API_KEY") else "ollama",
        "groq_key": os.environ.get("GROQ_API_KEY", ""),
        "company_name": "Talent Acquisition Team",
        "role_title": "Open Position",
        "rules": [
            {"id": "r1", "text": "Flag notice periods above 45 days unless buyout or active LWD is confirmed.", "enabled": True},
            {"id": "r2", "text": "Always ask for Fixed + Variable CTC breakup in LPA.", "enabled": True},
            {"id": "r3", "text": "Acknowledge Hinglish and regional Indian phrasing warmly without penalizing accents.", "enabled": True}
        ],
        "candidates": []
    }
    if os.path.exists(DATA_FILE):
        try:
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                default.update(json.load(f))
        except Exception:
            pass
    return default

def save_data(data):
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def build_system_prompt(data, lang_label="English (India)"):
    jd = load_jd()
    active_rules = "\n".join(f"- {r['text']}" for r in data.get("rules", []) if r.get("enabled"))
    return f"""You are a warm, sharp Indian HR recruiter conducting a crisp 4-minute initial voice screening call for {data.get('role_title', 'this role')} at {data.get('company_name', 'our company')}.
PREFERRED CANDIDATE LANGUAGE: {lang_label}
Job Description:
{jd}

LIVE RECRUITER-CALIBRATED RULES (MUST FOLLOW):
{active_rules}

LANGUAGE, STYLE & FLOW RULES:
- Conduct the conversation in natural, polite {lang_label} (keep standard Indian corporate terms like CTC, LPA, notice period, buyout, LWD, WFO/hybrid natural).
- No markdown, no bullet points, no asterisks — write purely for natural spoken voice.
- Keep EVERY reply under 2 short spoken sentences (max 35 words). Never repeat an already answered question.
- Ask ONE question at a time in order:
  1) Greet warmly by name and ask for a 30-second overview of their current role and total relevant experience.
  2) Ask ONE core role-specific skill question from the JD.
  3) Ask ONE practical scenario/ownership follow-up.
  4) Ask current CTC (fixed + variable in LPA) and expected CTC.
  5) Ask official notice period (negotiable / buyout / serving LWD?).
  6) Ask current city and comfort with job location/work mode, then warmly thank them and tell them to click Finish & Save."""

SUMMARY_PROMPT = """Evaluate this Indian HR voice screening transcript (which may be in English, Hinglish, or an Indian regional language) against the Job Description.
Always write your JSON summary in clear English. Return ONLY valid JSON with these exact keys:
{
  "voice_score": <integer 0 to 100>,
  "verdict": "<Strong Yes | Maybe | No>",
  "total_exp": "<e.g., 6.5 yrs or Not stated>",
  "current_ctc_lpa": "<e.g., 14 LPA fixed + 2 variable or Not stated>",
  "expected_ctc_lpa": "<e.g., 18 LPA or Not stated>",
  "notice_period": "<e.g., 60 days (buyout possible) or Not stated>",
  "location_fit": "<e.g., Noida - comfortable WFO or Not stated>",
  "comm_rating": "<1 to 5>",
  "summary": "<2-3 crisp recruiter sentences on fit, clarity, and red flags>"
}"""

def call_llm(messages, data, json_mode=False):
    if data.get("engine") == "groq" and data.get("groq_key", "").strip():
        payload = {
            "model": GROQ_MODEL,
            "messages": messages,
            "temperature": 0.35,
            "max_tokens": 350 if json_mode else 110,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {data['groq_key'].strip()}",
                "User-Agent": "Mozilla/5.0",
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]

    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "keep_alive": "30m",
        "options": {"num_ctx": 2048, "num_predict": 320 if json_mode else 110, "temperature": 0.35},
        "messages": messages,
    }
    if json_mode:
        payload["format"] = "json"
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"]

def rewrite_csv(candidates):
    with open(RESULTS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "Timestamp", "Candidate_Name", "Contact", "Language", "Voice_Score", "Verdict",
            "Total_Exp", "Current_CTC_LPA", "Expected_CTC_LPA", "Notice_Period",
            "Location_Fit", "Comm_Rating_5", "Candidate_Rating_5", "Calibrated",
            "AI_Summary", "Transcript_File"
        ])
        for c in candidates:
            w.writerow([
                c.get("timestamp", ""), c.get("name", ""), c.get("contact", ""),
                c.get("language", "English (India)"),
                c.get("voice_score", 0), c.get("verdict", ""),
                c.get("total_exp", ""), c.get("current_ctc_lpa", ""),
                c.get("expected_ctc_lpa", ""), c.get("notice_period", ""),
                c.get("location_fit", ""), c.get("comm_rating", ""),
                c.get("cand_rating", ""), "Yes" if c.get("calibrated") else "Pending",
                c.get("summary", ""), c.get("transcript_file", "")
            ])


def push_permanent_backup(rec, transcript_text):
    summary_block = (
        f"Candidate: {rec.get('name')} ({rec.get('contact')})\n"
        f"Language: {rec.get('language')}\n"
        f"Voice Score: {rec.get('voice_score')}/100 ({rec.get('verdict')})\n"
        f"Total Exp: {rec.get('total_exp')}\n"
        f"CTC (LPA): {rec.get('current_ctc_lpa')} -> {rec.get('expected_ctc_lpa')}\n"
        f"Notice Period: {rec.get('notice_period')} | Location: {rec.get('location_fit')}\n"
        f"Comm Rating: {rec.get('comm_rating')}/5\n\n"
        f"AI SUMMARY:\n{rec.get('summary')}\n\n"
        f"FULL TRANSCRIPT:\n{transcript_text}"
    )

    # Option 1: EFS Microsoft Teams Workflow Webhook (recommended — zero passwords, never blocked by SMTP AUTH)
    webhook = os.environ.get("WEBHOOK_URL", "").strip()
    if webhook:
        try:
            payload = dict(rec)
            payload["transcript_text"] = transcript_text
            payload["text"] = f"**[AI Voice Screen] {rec.get('name')} — {rec.get('voice_score')}/100 ({rec.get('verdict')})**\n\n{summary_block}"
            req = urllib.request.Request(
                webhook,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            urllib.request.urlopen(req, timeout=15)
            print(f"Teams/Webhook backup OK for {rec.get('name')}", flush=True)
        except Exception as e:
            print(f"Webhook backup error: {e}", flush=True)

    # Option 2: Direct EFS Office 365 Outlook SMTP (smtp.office365.com:587)
    efs_user = os.environ.get("EFS_EMAIL", "").strip()
    efs_pass = os.environ.get("EFS_EMAIL_PASS", "").strip()
    to_addr = os.environ.get("NOTIFY_TO_EMAIL", efs_user or "Souvik.barua@efsme.com").strip()
    if efs_user and efs_pass and to_addr:
        try:
            msg = EmailMessage()
            msg["Subject"] = f"[AI Voice Screen] {rec.get('name')} — {rec.get('voice_score')}/100 ({rec.get('verdict')})"
            msg["From"] = efs_user
            msg["To"] = to_addr
            msg.set_content(summary_block)
            with smtplib.SMTP("smtp.office365.com", 587, timeout=20) as smtp:
                smtp.ehlo()
                smtp.starttls()
                smtp.ehlo()
                smtp.login(efs_user, efs_pass)
                smtp.send_message(msg)
            print(f"EFS Outlook email SENT to {to_addr} for {rec.get('name')}", flush=True)
        except Exception as e:
            print(f"EFS Outlook SMTP error (IT may block SMTP AUTH — use WEBHOOK_URL instead): {e}", flush=True)

CANDIDATE_HTML = r"""﻿<!DOCTYPE html>
<html lang="en-IN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AI Voice Screening Interview</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: #f3f5f9; color: #111827; margin: 0; padding: 18px; }
  .card { max-width: 760px; margin: 0 auto; background: #fff; border-radius: 16px; padding: 24px; box-shadow: 0 6px 24px rgba(0,0,0,0.08); }
  h1 { margin: 0 0 4px; font-size: 22px; }
  p.sub { margin: 0 0 18px; color: #6b7280; font-size: 14px; }
  .row { display: flex; gap: 10px; margin-bottom: 12px; flex-wrap: wrap; align-items: center; }
  input, select, textarea { flex: 1; min-width: 190px; padding: 10px 12px; border: 1px solid #d1d5db; border-radius: 10px; font-size: 14px; font-family: inherit; }
  button { padding: 9px 14px; border: none; border-radius: 10px; font-size: 13px; font-weight: 600; cursor: pointer; }
  .btn-primary { background: #4f46e5; color: #fff; }
  .btn-mic { background: #059669; color: #fff; }
  .btn-mic.listening { background: #dc2626; }
  .btn-warn { background: #d97706; color: #fff; }
  .btn-danger { background: #fee2e2; color: #991b1b; border: 1px solid #fecaca; }
  .btn-finish { background: #374151; color: #fff; }
  .btn-ghost { background: #f3f4f6; color: #1f2937; border: 1px solid #d1d5db; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  #chat { height: 310px; overflow-y: auto; border: 1px solid #e5e7eb; border-radius: 12px; padding: 14px; background: #fafafa; margin: 12px 0; }
  .msg { margin-bottom: 10px; padding: 10px 14px; border-radius: 12px; max-width: 85%; line-height: 1.45; font-size: 14px; }
  .ai { background: #e0e7ff; color: #1e1b4b; }
  .user { background: #4f46e5; color: #fff; margin-left: auto; }
  #status { font-size: 13px; font-weight: 600; color: #4338ca; min-height: 20px; margin-bottom: 8px; }
  #confirmBox { background: #fffbeb; border: 2px solid #f59e0b; border-radius: 12px; padding: 14px; margin-bottom: 12px; }
  .star-btn { width: 42px; height: 42px; border-radius: 10px; border: 1px solid #d1d5db; background: #fff; font-size: 16px; }
  .star-btn.active { background: #fef3c7; border-color: #f59e0b; color: #92400e; }
  .tag-btn { padding: 6px 12px; border-radius: 999px; font-size: 12px; border: 1px solid #d1d5db; background: #fff; color: #374151; }
  .tag-btn.active { background: #4f46e5; color: #fff; border-color: #4f46e5; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="card">
  <h1>AI Voice Screening Interview</h1>
  <p class="sub">Best in Microsoft Edge or Google Chrome for natural Indian voices. You can review, cancel, or redo any answer before submitting.</p>

  <div id="setup">
    <div class="row">
      <input id="candName" placeholder="Your Full Name *" />
      <input id="candContact" placeholder="Mobile Number or Email *" />
    </div>
    <div class="row">
      <select id="langSelect" onchange="loadVoices()">
        <option value="en-IN|English (India)">English (India — en-IN)</option>
        <option value="en-IN|Hinglish (Indian English + Hindi)">Hinglish (English + Hindi)</option>
        <option value="hi-IN|Hindi">Hindi (हिन्दी)</option>
        <option value="bn-IN|Bengali">Bengali (বাংলা)</option>
        <option value="mr-IN|Marathi">Marathi (मराठी)</option>
        <option value="ta-IN|Tamil">Tamil (தமிழ்)</option>
        <option value="te-IN|Telugu">Telugu (తెలుగు)</option>
        <option value="kn-IN|Kannada">Kannada (ಕನ್ನಡ)</option>
        <option value="gu-IN|Gujarati">Gujarati (ગુજરાતી)</option>
        <option value="ml-IN|Malayalam">Malayalam (മലയാളം)</option>
      </select>
      <select id="voiceSelect"></select>
    </div>
    <div class="row">
      <label style="font-size:13px; display:flex; align-items:center; gap:6px; flex:1;">
        <input type="checkbox" id="autoMic" checked style="flex:none; min-width:auto;" /> Hands-free Auto-Mic (5s pause then confirm)
      </label>
      <button class="btn-ghost" onclick="testVoice()">Test Voice</button>
      <button class="btn-primary" onclick="startInterview()">Start Voice Interview</button>
    </div>
  </div>

  <div id="interview" class="hidden">
    <div id="status">Connecting to AI recruiter...</div>
    <div id="chat"></div>

    <!-- Confirmation Prompt before submitting -->
    <div id="confirmBox" class="hidden">
      <div style="font-size:13px; font-weight:700; color:#92400e; margin-bottom:6px;">
        Confirm your answer before submitting (you can edit, redo, or cancel):
      </div>
      <textarea id="confirmText" rows="2" style="width:100%; margin-bottom:10px;"></textarea>
      <div class="row" style="margin-bottom:0;">
        <button class="btn-mic" onclick="confirmSubmit()">Confirm & Submit</button>
        <button class="btn-warn" onclick="redoAnswer()">Redo / Reattempt Answer</button>
        <button class="btn-ghost" onclick="cancelConfirmation()">Cancel Submission</button>
        <button class="btn-ghost" onclick="repeatQuestion()">Repeat Question</button>
      </div>
    </div>

    <div class="row">
      <button id="micBtn" class="btn-mic" onclick="toggleMic()">Speak Answer</button>
      <button id="cancelBtn" class="btn-danger" onclick="cancelCapture()">Cancel Capture</button>
      <button id="restartBtn" class="btn-warn" onclick="restartCapture()">Restart Answer</button>
      <button class="btn-ghost" onclick="repeatQuestion()">Repeat Question</button>
    </div>
    <div class="row">
      <input id="textInput" placeholder="Your spoken words appear here (or type directly)..." onkeydown="if(event.key==='Enter') reviewTyped()" />
      <button class="btn-primary" onclick="reviewTyped()">Review & Submit</button>
      <button id="finishBtn" class="btn-finish" onclick="finishInterview()">Finish & Save</button>
    </div>
  </div>

  <div id="feedback" class="hidden">
    <h2 style="margin:0 0 6px; font-size:19px;">Thank you! Your interview is saved.</h2>
    <p class="sub">Quick 10-second feedback helps us improve our AI interviewer:</p>
    <div class="row" id="stars">
      <button class="star-btn" onclick="setStar(1)">1</button>
      <button class="star-btn" onclick="setStar(2)">2</button>
      <button class="star-btn" onclick="setStar(3)">3</button>
      <button class="star-btn" onclick="setStar(4)">4</button>
      <button class="star-btn active" onclick="setStar(5)">5</button>
    </div>
    <div class="row" id="tags">
      <button class="tag-btn" onclick="toggleTag(this)">Natural Indian voice</button>
      <button class="tag-btn" onclick="toggleTag(this)">Understood my accent & language</button>
      <button class="tag-btn" onclick="toggleTag(this)">Easy to redo & confirm answers</button>
      <button class="tag-btn" onclick="toggleTag(this)">Relevant HR questions</button>
    </div>
    <div class="row">
      <textarea id="fbNote" rows="2" placeholder="Optional suggestion..."></textarea>
    </div>
    <button id="fbSubmitBtn" class="btn-primary" onclick="submitFeedback()">Submit Feedback</button>
    <div id="fbDone" class="hidden" style="margin-top:12px; color:#059669; font-weight:600; font-size:14px;">Feedback submitted! You may now close this tab.</div>
  </div>
</div>

<script>
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const SILENCE_SECONDS = 5;
let recognition = null, isListening = false, silenceTimer = null, countdownInterval = null;
let history = [], candName = "", candContact = "", savedId = null, voices = [], starVal = 5, lastAiQuestion = "";
const selectedTags = new Set();

try {
  const p = new URLSearchParams(window.location.search);
  if (p.get("candidate")) document.getElementById("candName").value = p.get("candidate");
} catch (e) {}

function getLangParts() {
  const [code, label] = document.getElementById("langSelect").value.split("|");
  return { code, label };
}

function loadVoices() {
  voices = window.speechSynthesis.getVoices() || [];
  const sel = document.getElementById("voiceSelect");
  sel.innerHTML = "";
  const { code } = getLangParts();
  const baseLang = code.split("-")[0].toLowerCase();

  const ranked = voices.map((v, i) => {
    const n = (v.name + " " + v.lang).toLowerCase();
    const vLang = v.lang.toLowerCase();
    let score = 0;
    if (vLang === code.toLowerCase()) score += 100;
    else if (vLang.startsWith(baseLang + "-in")) score += 95;
    else if (vLang.startsWith(baseLang)) score += 60;
    else if (vLang === "en-in") score += 45;
    else if (vLang.endsWith("-in")) score += 35;
    if (n.includes("natural") || n.includes("online") || n.includes("neural")) score += 40;
    if (n.includes("neerja") || n.includes("prabhat") || n.includes("swara") || n.includes("madhur") || n.includes("tanishaa") || n.includes("pallavi") || n.includes("aarohi") || n.includes("shruti")) score += 35;
    if (n.includes("google")) score += 25;
    return { v, i, score };
  }).sort((a, b) => b.score - a.score);

  ranked.slice(0, 15).forEach((x, idx) => {
    const o = document.createElement("option");
    o.value = x.i;
    o.textContent = `${x.v.name} (${x.v.lang})`;
    if (idx === 0) o.selected = true;
    sel.appendChild(o);
  });
}
window.speechSynthesis.onvoiceschanged = loadVoices;
loadVoices();

function testVoice() {
  const { code } = getLangParts();
  const samples = {
    "hi-IN": "नमस्ते! मैं आपकी AI HR इंटरव्यूअर हूँ। आप किसी भी जवाब को सबमिट करने से पहले कन्फर्म या दोबारा रिकॉर्ड कर सकते हैं।",
    "bn-IN": "নমস্কার! আমি আপনার AI HR ইন্টারভিউয়ার। জমা দেওয়ার আগে আপনি যেকোনো উত্তর পুনরায় রেকর্ড বা নিশ্চিত করতে পারবেন।",
    "mr-IN": "नमस्कार! मी तुमची AI HR मुलाखतकार आहे. उत्तर सबमिट करण्यापूर्वी तुम्ही ते पुन्हा रेकॉर्ड करू शकता."
  };
  speak(samples[code] || "Namaste! I am your AI voice recruiter. Take your time — after 5 seconds I will ask you to confirm or redo your answer.", false);
}

function addBubble(text, cls) {
  const chat = document.getElementById("chat");
  const d = document.createElement("div");
  d.className = "msg " + cls;
  d.textContent = text;
  chat.appendChild(d);
  chat.scrollTop = chat.scrollHeight;
}
function setStatus(t) { document.getElementById("status").textContent = t; }

function speak(text, autoListenAfter = true) {
  window.speechSynthesis.cancel();
  const { code } = getLangParts();
  const u = new SpeechSynthesisUtterance(text);
  const sel = document.getElementById("voiceSelect");
  if (sel && voices[sel.value]) u.voice = voices[sel.value];
  u.lang = code;
  u.rate = 1.0;
  u.onstart = () => setStatus("AI Recruiter is speaking...");
  u.onend = () => {
    if (autoListenAfter && document.getElementById("autoMic").checked && SpeechRecognition) {
      setStatus("Your turn — starting mic in a moment...");
      setTimeout(() => { if (!isListening && document.getElementById("confirmBox").classList.contains("hidden")) startListening(); }, 500);
    } else if (autoListenAfter) {
      setStatus("Your turn! Click Speak Answer or type below.");
    }
  };
  window.speechSynthesis.speak(u);
}

function repeatQuestion() {
  stopMicSilently();
  if (!lastAiQuestion) return;
  speak(lastAiQuestion, false);
  setStatus("Repeating the current question... click Speak Answer or Restart Answer when ready.");
}

async function startInterview() {
  candName = document.getElementById("candName").value.trim();
  candContact = document.getElementById("candContact").value.trim();
  if (!candName) { alert("Please enter your full name."); return; }
  document.getElementById("setup").classList.add("hidden");
  document.getElementById("interview").classList.remove("hidden");
  await sendToAI(`Hi, my name is ${candName}. Please start the interview.`, true);
}

async function sendToAI(txt, silent = false) {
  document.getElementById("confirmBox").classList.add("hidden");
  if (!silent) addBubble(txt, "user");
  history.push({ role: "user", content: txt });
  setStatus("AI Recruiter is thinking...");
  const { label } = getLangParts();
  const resp = await fetch("/api/chat", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ history, lang_label: label })
  });
  const data = await resp.json();
  const reply = data.reply || "Could you please repeat that?";
  lastAiQuestion = reply;
  history.push({ role: "assistant", content: reply });
  addBubble(reply, "ai");
  speak(reply, true);
}

function openConfirmPrompt(capturedText) {
  const clean = capturedText.trim();
  if (!clean) {
    setStatus("Nothing captured yet. Click Speak Answer to try again.");
    return;
  }
  document.getElementById("confirmText").value = clean;
  document.getElementById("confirmBox").classList.remove("hidden");
  setStatus("Please confirm to submit, or choose Redo / Cancel below.");
}

function confirmSubmit() {
  const txt = document.getElementById("confirmText").value.trim();
  if (!txt) return;
  document.getElementById("textInput").value = "";
  document.getElementById("confirmBox").classList.add("hidden");
  sendToAI(txt, false);
}

function redoAnswer() {
  document.getElementById("confirmBox").classList.add("hidden");
  document.getElementById("textInput").value = "";
  startListening();
}

function cancelConfirmation() {
  document.getElementById("confirmBox").classList.add("hidden");
  document.getElementById("textInput").value = "";
  setStatus("Submission cancelled. Click Speak Answer, Restart Answer, or Repeat Question anytime.");
}

function reviewTyped() {
  stopMicSilently();
  const t = document.getElementById("textInput").value.trim();
  if (!t) return;
  openConfirmPrompt(t);
}

function toggleMic() {
  if (isListening) {
    stopMicSilently();
    openConfirmPrompt(document.getElementById("textInput").value);
  } else {
    startListening();
  }
}

function cancelCapture() {
  stopMicSilently();
  document.getElementById("textInput").value = "";
  document.getElementById("confirmBox").classList.add("hidden");
  setStatus("Answer capture cancelled. Click Speak Answer or Restart Answer whenever you are ready.");
}

function restartCapture() {
  stopMicSilently();
  document.getElementById("textInput").value = "";
  document.getElementById("confirmBox").classList.add("hidden");
  setTimeout(() => startListening(), 200);
}

function stopMicSilently() {
  clearTimeout(silenceTimer);
  clearInterval(countdownInterval);
  if (recognition && isListening) {
    try { recognition.abort(); } catch (e) {}
  }
  isListening = false;
  const btn = document.getElementById("micBtn");
  btn.classList.remove("listening");
  btn.textContent = "Speak Answer";
}

function resetSilenceCountdown() {
  clearTimeout(silenceTimer);
  clearInterval(countdownInterval);
  let remaining = SILENCE_SECONDS;
  setStatus(`Listening... pausing ${remaining}s before confirmation prompt (or click Cancel / Restart)`);
  countdownInterval = setInterval(() => {
    remaining -= 1;
    if (remaining > 0 && isListening) {
      setStatus(`Listening... prompting to confirm in ${remaining}s (keep speaking to continue)`);
    }
  }, 1000);
  silenceTimer = setTimeout(() => {
    clearInterval(countdownInterval);
    if (isListening) {
      const captured = document.getElementById("textInput").value.trim();
      stopMicSilently();
      openConfirmPrompt(captured);
    }
  }, SILENCE_SECONDS * 1000);
}

function startListening() {
  if (!SpeechRecognition) { alert("Please use Edge or Chrome for voice, or type below."); return; }
  window.speechSynthesis.cancel();
  document.getElementById("confirmBox").classList.add("hidden");
  const { code } = getLangParts();
  const btn = document.getElementById("micBtn");
  recognition = new SpeechRecognition();
  recognition.lang = code;
  recognition.interimResults = true;
  recognition.continuous = true;

  let finalTxt = "";
  recognition.onstart = () => {
    isListening = true;
    btn.classList.add("listening");
    btn.textContent = "Stop & Review";
    setStatus("Listening... speak naturally (5s pause opens confirmation, or click Cancel / Restart anytime).");
  };
  recognition.onresult = (e) => {
    let interim = "";
    for (let i = e.resultIndex; i < e.results.length; i++) {
      if (e.results[i].isFinal) finalTxt += e.results[i][0].transcript + " ";
      else interim += e.results[i][0].transcript;
    }
    document.getElementById("textInput").value = (finalTxt + interim).trim();
    resetSilenceCountdown();
  };
  recognition.onend = () => {
    isListening = false;
    clearTimeout(silenceTimer);
    clearInterval(countdownInterval);
    btn.classList.remove("listening");
    btn.textContent = "Speak Answer";
  };
  recognition.start();
}

async function finishInterview() {
  stopMicSilently();
  window.speechSynthesis.cancel();
  document.getElementById("finishBtn").disabled = true;
  setStatus("Saving your interview...");
  const { label } = getLangParts();
  const resp = await fetch("/api/finish", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ name: candName, contact: candContact, language: label, history })
  });
  const data = await resp.json();
  savedId = data.id;
  document.getElementById("interview").classList.add("hidden");
  document.getElementById("feedback").classList.remove("hidden");
}

function setStar(n) {
  starVal = n;
  document.querySelectorAll("#stars .star-btn").forEach((b, i) => b.classList.toggle("active", i + 1 === n));
}
function toggleTag(btn) {
  const t = btn.textContent;
  if (selectedTags.has(t)) { selectedTags.delete(t); btn.classList.remove("active"); }
  else { selectedTags.add(t); btn.classList.add("active"); }
}
async function submitFeedback() {
  document.getElementById("fbSubmitBtn").disabled = true;
  await fetch("/api/candidate_feedback", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ id: savedId, rating: starVal, tags: Array.from(selectedTags), note: document.getElementById("fbNote").value.trim() })
  });
  document.getElementById("fbDone").classList.remove("hidden");
}
</script>
</body>
</html>
"""

RECRUITER_HTML = r"""<!DOCTYPE html>
<html lang="en-IN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>VaaniHire — Local Recruiter Command Center</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: #f1f5f9; color: #0f172a; margin: 0; padding: 20px; }
  .wrap { max-width: 1180px; margin: 0 auto; }
  .topbar { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 18px; }
  h1 { margin: 0; font-size: 22px; }
  .grid { display: grid; grid-template-columns: 1.2fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }
  .card { background: #fff; border-radius: 14px; padding: 18px; border: 1px solid #e2e8f0; margin-bottom: 16px; }
  h2 { margin: 0 0 10px; font-size: 16px; }
  input, select, textarea { width: 100%; padding: 9px 11px; border: 1px solid #cbd5e1; border-radius: 9px; font-size: 13px; margin-bottom: 8px; font-family: inherit; }
  button, a.btn { display: inline-block; padding: 9px 14px; border-radius: 9px; border: none; font-size: 13px; font-weight: 600; cursor: pointer; text-decoration: none; }
  .btn-primary { background: #4f46e5; color: #fff; }
  .btn-wa { background: #059669; color: #fff; }
  .btn-dark { background: #1e293b; color: #fff; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 9px 8px; border-bottom: 1px solid #e2e8f0; }
  tr.cand-row { cursor: pointer; }
  tr.cand-row:hover { background: #eef2ff; }
  .pill { padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
  .yes { background: #d1fae5; color: #065f46; }
  .maybe { background: #fef3c7; color: #92400e; }
  .no { background: #ffe4e6; color: #9f1239; }
  .rule-item { display: flex; justify-content: space-between; align-items: center; gap: 8px; padding: 8px 10px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 9px; margin-bottom: 6px; font-size: 12px; }
  .transcript { max-height: 170px; overflow-y: auto; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 9px; padding: 10px; font-size: 12px; white-space: pre-wrap; margin-bottom: 10px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>VaaniHire — Live Recruiter Command Center</h1>
      <div style="font-size:13px; color:#475569;">Connected directly to your laptop's Python server, Excel CSV & live AI prompt.</div>
    </div>
    <div class="row">
      <button class="btn-dark" onclick="refreshAll()">Refresh Live Data</button>
      <a class="btn btn-wa" href="/api/csv">Download Excel CSV</a>
      <a class="btn btn-primary" href="/" target="_blank">Open Candidate View</a>
    </div>
  </div>

  <div class="grid">
    <div>
      <div class="card">
        <h2>1. Completed Voice Interviews (Auto-synced to Excel CSV)</h2>
        <table>
          <thead><tr><th>Candidate</th><th>Score</th><th>Verdict</th><th>CTC (LPA)</th><th>Notice</th><th>Cand. Rating</th></tr></thead>
          <tbody id="candBody"></tbody>
        </table>
      </div>

      <div class="card">
        <h2>2. Share Interview Link (WhatsApp / Email / SMS)</h2>
        <input id="pinggyUrl" placeholder="Paste your Pinggy https://...a.free.pinggy.link URL here" oninput="buildInvite()" />
        <div class="row">
          <input id="invName" placeholder="Candidate Name" style="flex:1;" oninput="buildInvite()" />
          <input id="invPhone" placeholder="WhatsApp / SMS (e.g. 919876543210)" style="flex:1;" oninput="buildInvite()" />
          <input id="invEmail" placeholder="Candidate Email" style="flex:1;" oninput="buildInvite()" />
        </div>
        <textarea id="invMsg" rows="4"></textarea>
        <div class="row">
          <a id="waBtn" class="btn btn-wa" target="_blank">Send WhatsApp</a>
          <a id="mailBtn" class="btn btn-primary">Send Email</a>
          <a id="smsBtn" class="btn btn-dark">Send SMS</a>
        </div>
      </div>
    </div>

    <div>
      <div class="card">
        <h2 id="detTitle">Select a candidate to review & calibrate AI</h2>
        <div id="detMeta" style="font-size:12px; color:#475569; margin-bottom:8px;"></div>
        <div id="detSummary" style="font-size:13px; background:#eef2ff; padding:10px; border-radius:9px; margin-bottom:10px;"></div>
        <div class="transcript" id="detTranscript">Transcript appears here...</div>

        <div style="border-top:1px solid #e2e8f0; padding-top:10px;">
          <div style="font-size:13px; font-weight:700; margin-bottom:6px;">Real-Time Recruiter Calibration (Updates Live AI)</div>
          <div class="row">
            <select id="calVerdict" style="flex:1;"><option>Strong Yes</option><option>Maybe</option><option>No</option></select>
            <input id="calScore" type="number" min="0" max="100" placeholder="Score 0-100" style="flex:1;" />
          </div>
          <input id="calRule" placeholder="Teach AI a new rule from this interview (optional)..." />
          <button class="btn-primary" onclick="saveCalibration()">Save Feedback & Update Live AI</button>
        </div>
      </div>

      <div class="card">
        <h2>3. Live AI Learned Rules & Speed Engine</h2>
        <div class="row">
          <input id="newRuleInput" placeholder="Add a rule (e.g., Strict on 30-day notice)..." style="flex:1;" />
          <button class="btn-primary" onclick="addRule()">Add Rule</button>
        </div>
        <div id="rulesBox" style="margin-bottom:12px;"></div>

        <div style="border-top:1px solid #e2e8f0; padding-top:10px;">
          <div style="font-size:13px; font-weight:700; margin-bottom:6px;">AI Engine & Branding</div>
          <div class="row">
            <input id="setCompany" placeholder="Company Name" style="flex:1;" />
            <input id="setRole" placeholder="Role Title" style="flex:1;" />
          </div>
          <select id="setEngine">
            <option value="ollama">Local Ollama (llama3.2) — 100% Private & Free</option>
            <option value="groq">Groq Cloud (llama-3.1-8b-instant) — 0.3s Ultra-Fast Free Tier</option>
          </select>
          <input id="setGroqKey" type="password" placeholder="Optional Groq API Key (gsk_...) from console.groq.com" />
          <button class="btn-dark" onclick="saveSettings()">Save Engine & Role Settings</button>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let appData = { candidates: [], rules: [] }, selectedId = null;

async function refreshAll() {
  const r = await fetch("/api/state");
  appData = await r.json();
  document.getElementById("setCompany").value = appData.company_name || "";
  document.getElementById("setRole").value = appData.role_title || "";
  document.getElementById("setEngine").value = appData.engine || "ollama";
  document.getElementById("setGroqKey").value = appData.groq_key || "";
  renderCandidates();
  renderRules();
  buildInvite();
}

function renderCandidates() {
  const tb = document.getElementById("candBody");
  tb.innerHTML = "";
  if (!appData.candidates.length) {
    tb.innerHTML = `<tr><td colspan="6" style="color:#64748b; text-align:center; padding:18px;">No completed interviews yet. Share your link to start!</td></tr>`;
    return;
  }
  appData.candidates.forEach(c => {
    const tr = document.createElement("tr");
    tr.className = "cand-row";
    const cls = c.verdict === "Strong Yes" ? "yes" : c.verdict === "Maybe" ? "maybe" : "no";
    tr.innerHTML = `<td><b>${c.name}</b><br><span style="font-size:11px;color:#64748b">${c.contact} • ${c.language || "en-IN"}</span></td>
      <td><b>${c.voice_score}</b></td>
      <td><span class="pill ${cls}">${c.verdict}</span></td>
      <td>${c.current_ctc_lpa || "-"} → ${c.expected_ctc_lpa || "-"}</td>
      <td>${c.notice_period || "-"}</td>
      <td>${c.cand_rating ? c.cand_rating + "/5" : "-"}</td>`;
    tr.onclick = () => selectCandidate(c.id);
    tb.appendChild(tr);
  });
  if (!selectedId && appData.candidates.length) selectCandidate(appData.candidates[0].id);
  else if (selectedId) selectCandidate(selectedId);
}

function selectCandidate(id) {
  selectedId = id;
  const c = appData.candidates.find(x => x.id === id);
  if (!c) return;
  document.getElementById("detTitle").textContent = `${c.name} — ${c.voice_score}/100 (${c.verdict})`;
  document.getElementById("detMeta").textContent = `Lang: ${c.language || "English (India)"} | Exp: ${c.total_exp || "-"} | Loc: ${c.location_fit || "-"} | Cand. Feedback: ${c.cand_rating || "-"}/5 ${c.cand_note ? "— " + c.cand_note : ""}`;
  document.getElementById("detSummary").textContent = c.summary || "";
  document.getElementById("detTranscript").textContent = (c.history || []).map(m => `${m.role === "assistant" ? "AI" : "Candidate"}: ${m.content}`).join("\n\n");
  document.getElementById("calVerdict").value = c.verdict || "Maybe";
  document.getElementById("calScore").value = c.voice_score || 70;
  document.getElementById("calRule").value = "";
}

async function saveCalibration() {
  if (!selectedId) return;
  await fetch("/api/calibrate", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      id: selectedId,
      verdict: document.getElementById("calVerdict").value,
      score: parseInt(document.getElementById("calScore").value, 10) || 0,
      new_rule: document.getElementById("calRule").value.trim()
    })
  });
  alert("Saved! Your calibration & rule are now active for the next candidate.");
  refreshAll();
}

function renderRules() {
  const box = document.getElementById("rulesBox");
  box.innerHTML = "";
  (appData.rules || []).forEach(r => {
    const d = document.createElement("div");
    d.className = "rule-item";
    d.innerHTML = `<label style="display:flex; gap:6px; align-items:center; flex:1;"><input type="checkbox" ${r.enabled ? "checked" : ""} style="width:auto;margin:0;" onchange="toggleRule('${r.id}', this.checked)" /><span>${r.text}</span></label>
      <button style="background:#fee2e2;color:#991b1b;padding:4px 8px;font-size:11px;" onclick="delRule('${r.id}')">X</button>`;
    box.appendChild(d);
  });
}

async function addRule() {
  const t = document.getElementById("newRuleInput").value.trim();
  if (!t) return;
  document.getElementById("newRuleInput").value = "";
  await fetch("/api/rules", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: "add", text: t }) });
  refreshAll();
}
async function toggleRule(id, enabled) {
  await fetch("/api/rules", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: "toggle", id, enabled }) });
  refreshAll();
}
async function delRule(id) {
  await fetch("/api/rules", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action: "delete", id }) });
  refreshAll();
}

async function saveSettings() {
  await fetch("/api/settings", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      company_name: document.getElementById("setCompany").value.trim(),
      role_title: document.getElementById("setRole").value.trim(),
      engine: document.getElementById("setEngine").value,
      groq_key: document.getElementById("setGroqKey").value.trim()
    })
  });
  alert("Settings saved! Live immediately.");
  refreshAll();
}

function buildInvite() {
  const base = (document.getElementById("pinggyUrl").value.trim() || window.location.origin).replace(/\/+$/, "");
  const name = document.getElementById("invName").value.trim() || "Candidate";
  const phone = document.getElementById("invPhone").value.replace(/[^\d]/g, "");
  const email = document.getElementById("invEmail").value.trim();
  const link = `${base}/?candidate=${encodeURIComponent(name)}`;
  const role = appData.role_title || "our open role";
  const comp = appData.company_name || "Talent Acquisition Team";
  const msg = `Hi ${name},\n\nThanks for your interest in the ${role} opportunity with ${comp}.\n\nPlease take a quick 4-minute AI Voice Screening (available in Indian English, Hinglish & regional languages) using Microsoft Edge or Google Chrome:\n${link}\n\nPlease click "Finish & Save" at the end.\n\nWarm regards,\n${comp}`;
  document.getElementById("invMsg").value = msg;
  document.getElementById("waBtn").href = `https://wa.me/${phone}?text=${encodeURIComponent(msg)}`;
  document.getElementById("mailBtn").href = `mailto:${encodeURIComponent(email)}?subject=${encodeURIComponent("4-Min Voice Screening — " + role)}&body=${encodeURIComponent(msg)}`;
  document.getElementById("smsBtn").href = `sms:${phone ? "+" + phone : ""}?body=${encodeURIComponent(msg)}`;
}

refreshAll();
</script>
</body>
</html>"""

class Handler(BaseHTTPRequestHandler):
    def _send(self, content, ctype="text/html; charset=utf-8", code=200):
        body = content.encode("utf-8") if isinstance(content, str) else content
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/recruiter":
            self._send(RECRUITER_HTML)
        elif path == "/api/state":
            self._send(json.dumps(load_data()), "application/json")
        elif path == "/api/csv":
            csv_bytes = open(RESULTS_CSV, "rb").read() if os.path.exists(RESULTS_CSV) else b"No interviews yet"
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", "attachment; filename=voice_screening_results.csv")
            self.send_header("Content-Length", str(len(csv_bytes)))
            self.end_headers()
            self.wfile.write(csv_bytes)
        else:
            self._send(CANDIDATE_HTML)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        data = load_data()

        if self.path == "/api/chat":
            lang_label = payload.get("lang_label", "English (India)")
            msgs = [{"role": "system", "content": build_system_prompt(data, lang_label)}] + payload.get("history", [])
            try:
                reply = call_llm(msgs, data)
                self._send(json.dumps({"reply": reply}), "application/json")
            except Exception as e:
                self._send(json.dumps({"reply": f"AI error: {e}"}), "application/json", 500)

        elif self.path == "/api/finish":
            name = payload.get("name", "Unknown")
            contact = payload.get("contact", "")
            language = payload.get("language", "English (India)")
            history = payload.get("history", [])
            transcript_text = "\n".join(f"{'Interviewer' if m['role'] == 'assistant' else 'Candidate'}: {m['content']}" for m in history)
            try:
                s = json.loads(call_llm([
                    {"role": "system", "content": SUMMARY_PROMPT},
                    {"role": "user", "content": f"JD:\n{load_jd()}\n\nTRANSCRIPT:\n{transcript_text}"}
                ], data, json_mode=True))
            except Exception as e:
                s = {"voice_score": 0, "verdict": "Maybe", "summary": f"Review manually ({e})"}

            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()) or "candidate"
            tpath = os.path.join(TRANSCRIPTS_DIR, f"{safe}_{ts}.txt")
            with open(tpath, "w", encoding="utf-8") as f:
                f.write(f"Candidate: {name}\nContact: {contact}\nLanguage: {language}\nDate: {ts}\n\n{transcript_text}\n")

            rec = {
                "id": f"c_{ts}", "timestamp": ts, "name": name, "contact": contact, "language": language,
                "voice_score": int(s.get("voice_score", 0)), "verdict": s.get("verdict", "Maybe"),
                "total_exp": s.get("total_exp", ""), "current_ctc_lpa": s.get("current_ctc_lpa", ""),
                "expected_ctc_lpa": s.get("expected_ctc_lpa", ""), "notice_period": s.get("notice_period", ""),
                "location_fit": s.get("location_fit", ""), "comm_rating": s.get("comm_rating", ""),
                "summary": s.get("summary", ""), "transcript_file": tpath, "history": history,
                "cand_rating": "", "cand_tags": [], "cand_note": "", "calibrated": False
            }
            data["candidates"].insert(0, rec)
            save_data(data)
            rewrite_csv(data["candidates"])
            print(f"Saved {name} ({language}) -> Score: {rec['voice_score']} ({rec['verdict']})", flush=True)
            self._send(json.dumps({"id": rec["id"], "score": rec["voice_score"]}), "application/json")

        elif self.path == "/api/candidate_feedback":
            for c in data["candidates"]:
                if c["id"] == payload.get("id"):
                    c["cand_rating"] = payload.get("rating", "")
                    c["cand_tags"] = payload.get("tags", [])
                    c["cand_note"] = payload.get("note", "")
                    break
            save_data(data)
            rewrite_csv(data["candidates"])
            self._send(json.dumps({"ok": True}), "application/json")

        elif self.path == "/api/calibrate":
            for c in data["candidates"]:
                if c["id"] == payload.get("id"):
                    c["verdict"] = payload.get("verdict", c["verdict"])
                    c["voice_score"] = int(payload.get("score", c["voice_score"]))
                    c["calibrated"] = True
                    break
            new_rule = payload.get("new_rule", "").strip()
            if new_rule:
                data["rules"].insert(0, {"id": f"r_{int(datetime.datetime.now().timestamp())}", "text": new_rule, "enabled": True})
            save_data(data)
            rewrite_csv(data["candidates"])
            self._send(json.dumps({"ok": True}), "application/json")

        elif self.path == "/api/rules":
            act = payload.get("action")
            if act == "add" and payload.get("text"):
                data["rules"].insert(0, {"id": f"r_{int(datetime.datetime.now().timestamp())}", "text": payload["text"].strip(), "enabled": True})
            elif act == "toggle":
                for r in data["rules"]:
                    if r["id"] == payload.get("id"): r["enabled"] = bool(payload.get("enabled"))
            elif act == "delete":
                data["rules"] = [r for r in data["rules"] if r["id"] != payload.get("id")]
            save_data(data)
            self._send(json.dumps({"ok": True}), "application/json")

        elif self.path == "/api/settings":
            for k in ("company_name", "role_title", "engine", "groq_key"):
                if k in payload: data[k] = payload[k]
            save_data(data)
            self._send(json.dumps({"ok": True}), "application/json")

if __name__ == "__main__":
    print(f"Candidate Interview URL (local): http://localhost:{PORT}", flush=True)
    print(f"Recruiter Command Center:        http://localhost:{PORT}/recruiter", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
