import asyncio
import base64
import io
import json
import logging
import math
import os
import re
import sqlite3
import tempfile
import time
from datetime import datetime, timedelta, timezone

import aiohttp
from aiohttp import web
from fpdf import FPDF
from google import genai
from google.genai import types
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from telethon import TelegramClient, events
from telethon.sessions import StringSession

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("sat_support")


def _clean_repo_slug(raw_repo: str) -> str:
    s = (raw_repo or "").strip()
    s = re.sub(r"\[[^\]]*\]\([^)]*\)", "", s)
    s = s.replace("https://github.com/", "").replace("http://github.com/", "").strip("/")
    return s or "isaqjonovabdulloh2-stack/satlanguage"


# ================= ENVIRONMENT VARIABLES =================
API_ID = int(os.getenv("API_ID", "0"))
API_HASH = os.getenv("API_HASH", "")
SESSION_STRING = os.getenv("SESSION_STRING", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash")

# GitHub Integration (for modifying isaqjonovabdulloh2-stack/satlanguage directly)
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GITHUB_REPO = _clean_repo_slug(os.getenv("GITHUB_REPO", "isaqjonovabdulloh2-stack/satlanguage"))
GITHUB_BRANCH = os.getenv("GITHUB_BRANCH", "main").strip() or "main"

# Main SAT Bot username (e.g. @sat800league_bot) to forward /add and /post_now
MAIN_BOT_USERNAME = os.getenv("MAIN_BOT_USERNAME", "").strip()

# Admin IDs (comma-separated Telegram user IDs)
ADMIN_IDS = {int(x.strip()) for x in os.getenv("ADMIN_IDS", "").split(",") if x.strip().isdigit()}

DB_PATH = os.getenv("DB_PATH", "support_data.db")

# ================= DATABASE SETUP =================
conn = sqlite3.connect(DB_PATH, isolation_level=None)
conn.row_factory = sqlite3.Row
conn.execute("""
CREATE TABLE IF NOT EXISTS students (
    user_id INTEGER PRIMARY KEY,
    full_name TEXT,
    username TEXT,
    msg_count INTEGER DEFAULT 0,
    photo_count INTEGER DEFAULT 0,
    first_seen REAL,
    last_seen REAL
);
""")
conn.execute("""
CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    role TEXT,
    content TEXT,
    ts REAL
);
""")

ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None
tg_client = TelegramClient(StringSession(SESSION_STRING), API_ID, API_HASH)

# Stores last photo per admin so "send photo first, then command next" works seamlessly
_last_admin_photo: dict[int, tuple[bytes, float]] = {}


# ================= TEXT SANITIZER & SAFE JSON PARSER =================
def clean_math_text(text: str) -> str:
    if not text:
        return ""
    s = text
    s = s.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", " ")
    s = s.replace("$$", "").replace("$", "")
    s = s.replace("\\pm", "±").replace("\\mp", "∓")
    s = s.replace("\\pi", "π")
    s = s.replace("\\theta", "θ").replace("\\alpha", "α").replace("\\beta", "β")
    s = s.replace("\\sqrt", "√")
    s = s.replace("\\times", "×").replace("\\cdot", "·").replace("\\div", "/")
    s = s.replace("\\le", "≤").replace("\\ge", "≥").replace("\\neq", "≠").replace("\\ne", "≠")
    s = s.replace("\\approx", "≈").replace("\\rightarrow", "→").replace("\\Rightarrow", "⇒")
    s = re.sub(r"\\(cos|sin|tan|cot|sec|csc|log|ln)\b", r"\1", s)
    s = re.sub(r"\^\s*\\circ", "°", s)
    s = s.replace("\\circ", "°")
    s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\text\s*\{([^{}]+)\}", r"\1", s)
    s = s.replace("{", "").replace("}", "")
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _extract_reply_if_raw_json(text: str) -> str:
    """If a model returned raw JSON text accidentally, unwrap its 'reply' field cleanly."""
    parsed = parse_json_safely(text)
    if isinstance(parsed, dict) and isinstance(parsed.get("reply"), str) and parsed["reply"].strip():
        return clean_math_text(parsed["reply"])
    return clean_math_text(text)


def _pdf_ascii_safe(text: str) -> str:
    replacements = {
        "±": "+/-",
        "∓": "-/+",
        "π": "pi",
        "θ": "theta",
        "α": "alpha",
        "β": "beta",
        "√": "sqrt",
        "×": "x",
        "·": "*",
        "≤": "<=",
        "≥": ">=",
        "≠": "!=",
        "≈": "~=",
        "→": "->",
        "⇒": "=>",
        "°": " deg",
        "²": "^2",
        "³": "^3",
        "₁": "_1",
        "₂": "_2",
        "—": "-",
        "–": "-",
        "“": '"',
        "”": '"',
        "’": "'",
    }
    s = clean_math_text(text)
    for k, v in replacements.items():
        s = s.replace(k, v)
    return s.encode("latin-1", errors="replace").decode("latin-1")


def parse_json_safely(raw_text: str) -> dict | None:
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
        return None


def _parse_time_limit_seconds(text: str, default_sec: int = 180) -> int:
    low = (text or "").lower()
    m_sec = re.search(r"(\d+)\s*(?:sec|secs|second|seconds|s)\b", low)
    if m_sec:
        return max(10, int(m_sec.group(1)))
    m_min = re.search(r"(\d+)\s*(?:min|mins|minute|minutes|m)\b", low)
    if m_min:
        return max(10, int(m_min.group(1)) * 60)
    return default_sec


def _parse_publish_clock(text: str) -> str:
    m = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", text or "")
    if not m:
        return ""
    return f"{int(m.group(1)):02d}:{int(m.group(2)):02d}"


def _parse_target_date(text: str) -> str:
    low = (text or "").lower()
    m_iso = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", low)
    if m_iso:
        return m_iso.group(1)
    now_utc = datetime.now(timezone.utc)
    if "tomorrow" in low or "ertaga" in low:
        return (now_utc + timedelta(days=1)).strftime("%Y-%m-%d")
    if "today" in low or "bugun" in low:
        return now_utc.strftime("%Y-%m-%d")
    return "next"


# ================= GEMINI RETRY + FALLBACK HELPER =================
def _is_transient_overload(err: Exception) -> bool:
    s = str(err).upper()
    return any(k in s for k in ("503", "429", "500", "502", "504", "UNAVAILABLE", "OVERLOADED", "RESOURCE_EXHAUSTED"))


async def generate_with_retry(contents, config, retries: int = 6):
    if not ai_client:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    models_to_try = [MODEL_NAME]
    if FALLBACK_MODEL and FALLBACK_MODEL != MODEL_NAME:
        models_to_try.append(FALLBACK_MODEL)

    delays = [1.5, 3.0, 5.0, 8.0, 12.0, 15.0]
    last_err = None

    for model_idx, mdl in enumerate(models_to_try):
        max_attempts = retries if model_idx == 0 else 3
        for attempt in range(max_attempts):
            try:
                return await ai_client.aio.models.generate_content(
                    model=mdl,
                    contents=contents,
                    config=config,
                )
            except Exception as e:
                last_err = e
                if _is_transient_overload(e) and attempt < max_attempts - 1:
                    wait_s = delays[min(attempt, len(delays) - 1)]
                    log.warning("Transient Gemini error on %s (attempt %d/%d): %s. Retrying in %.1fs...",
                                mdl, attempt + 1, max_attempts, e, wait_s)
                    await asyncio.sleep(wait_s)
                    continue
                if _is_transient_overload(e) and model_idx < len(models_to_try) - 1:
                    log.warning("Switching from %s to fallback model %s due to overload.", mdl, models_to_try[model_idx + 1])
                    break
                raise

    raise last_err


# ================= PDF SOLUTION GENERATOR =================
def _render_unit_circle_plot_path() -> str | None:
    try:
        fig, ax = plt.subplots(figsize=(4.6, 4.6), dpi=130)
        ax.set_aspect("equal")

        angles = [i * 2 * math.pi / 360 for i in range(361)]
        ax.plot([math.cos(a) for a in angles], [math.sin(a) for a in angles], color="#2563EB", linewidth=2.0)

        ax.axhline(0, color="#64748B", linewidth=1)
        ax.axvline(0, color="#64748B", linewidth=1)

        y_val = math.sqrt(3) / 2
        ax.scatter([0, 1, 0.5, 0.5], [0, 0, y_val, -y_val], color="#DC2626", zorder=5)
        ax.plot([0, 1], [0, 0], linestyle="--", color="#0F172A", linewidth=1.2)
        ax.plot([0, 0.5], [0, y_val], color="#059669", linewidth=1.5)
        ax.plot([0, 0.5], [0, -y_val], color="#D97706", linewidth=1.5)
        ax.plot([0.5, 0.5], [-y_val, y_val], linestyle=":", color="#475569", linewidth=1.2)

        ax.text(0.04, -0.15, "Q(0,0)", fontsize=9, fontweight="bold", color="#0F172A")
        ax.text(1.04, 0.04, "P(1,0)", fontsize=9, fontweight="bold", color="#0F172A")
        ax.text(0.55, y_val + 0.05, "R1(1/2, +sqrt(3)/2)\ntheta = +pi/3", fontsize=8, color="#059669")
        ax.text(0.55, -y_val - 0.21, "R2(1/2, -sqrt(3)/2)\ntheta = -pi/3", fontsize=8, color="#D97706")

        ax.set_xlim(-1.35, 1.58)
        ax.set_ylim(-1.35, 1.35)
        ax.set_title("Unit Circle: cos(theta) = 1/2  =>  theta = +/- pi/3 + 2*pi*k", fontsize=9.5, pad=8)
        ax.grid(True, linestyle="--", alpha=0.3)

        tmp_img = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
        tmp_img_path = tmp_img.name
        tmp_img.close()
        plt.tight_layout()
        plt.savefig(tmp_img_path, format="png")
        plt.close(fig)
        return tmp_img_path
    except Exception:
        log.exception("Failed to render unit circle diagram for PDF")
        return None


def build_solution_pdf(solution_text: str, problem_context: str) -> bytes | None:
    """Generates a clean PDF file containing step-by-step SAT solution and diagram when applicable."""
    diag_path = None
    try:
        pdf = FPDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        pdf.set_fill_color(15, 23, 42)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 12, _pdf_ascii_safe("SAT 800 LEAGUE - STEP-BY-STEP SOLUTION"), ln=True, align="C", fill=True)
        pdf.ln(4)

        combined_ctx = f"{problem_context}\n{solution_text}".lower()
        if any(k in combined_ctx for k in ("unit circle", "radians", "pqr", "cos", "sin", "angle", "circle")):
            diag_path = _render_unit_circle_plot_path()
            if diag_path and os.path.exists(diag_path):
                x_pos = (210 - 95) / 2
                pdf.image(diag_path, x=x_pos, w=95)
                pdf.ln(4)

        pdf.set_text_color(15, 23, 42)
        for raw_line in _extract_reply_if_raw_json(solution_text).splitlines():
            line = raw_line.replace("**", "").replace("*", "").replace("`", "").strip()
            if not line:
                pdf.ln(2)
                continue
            safe_line = _pdf_ascii_safe(line)
            is_heading = (
                line.endswith(":")
                or any(k in line.lower() for k in ("solution steps", "checking choices", "final answer", "sat tip", "problem overview"))
            )
            if is_heading:
                pdf.set_font("Helvetica", "B", 11.5)
                pdf.set_text_color(3, 105, 161)
                pdf.multi_cell(0, 6.5, safe_line)
                pdf.set_text_color(15, 23, 42)
            else:
                pdf.set_font("Helvetica", "", 10.5)
                pdf.multi_cell(0, 6, safe_line)

        pdf_out = pdf.output(dest="S")
        if isinstance(pdf_out, (bytes, bytearray)):
            return bytes(pdf_out)
        return pdf_out.encode("latin-1")
    except Exception:
        log.exception("Failed to build solution PDF")
        return None
    finally:
        if diag_path and os.path.exists(diag_path):
            try:
                os.remove(diag_path)
            except Exception:
                pass


# ================= GITHUB API HELPERS =================
async def github_get_file(file_path: str) -> tuple[str, str]:
    clean_path = file_path.strip().lstrip("/")
    url = "[https://api.github.com/repos/](https://api.github.com/repos/)" + GITHUB_REPO + "/contents/" + clean_path + "?ref=" + GITHUB_BRANCH
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
    }
    async with aiohttp.ClientSession() as session:
        async with session.get(url, headers=headers) as resp:
            if resp.status != 200:
                err = await resp.text()
                raise RuntimeError(f"GitHub GET {clean_path} failed ({resp.status}): {err}")
            data = await resp.json()
            content = base64.b64decode(data["content"]).decode("utf-8")
            return content, data["sha"]


async def github_update_file(file_path: str, new_content: str, sha: str, commit_msg: str) -> str:
    clean_path = file_path.strip().lstrip("/")
    url = "[https://api.github.com/repos/](https://api.github.com/repos/)" + GITHUB_REPO + "/contents/" + clean_path
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
    }
    payload = {
        "message": commit_msg,
        "content": base64.b64encode(new_content.encode("utf-8")).decode("utf-8"),
        "sha": sha,
        "branch": GITHUB_BRANCH,
    }
    async with aiohttp.ClientSession() as session:
        async with session.put(url, headers=headers, json=payload) as resp:
            if resp.status not in (200, 201):
                err = await resp.text()
                raise RuntimeError(f"GitHub PUT {clean_path} failed ({resp.status}): {err}")
            data = await resp.json()
            return data["commit"]["html_url"]


async def github_list_files() -> list[str]:
    default_files = ["bot.py", "db.py", "config.py", "scoring.py", "card.py", "requirements.txt"]
    if not GITHUB_TOKEN:
        return default_files
    url = "[https://api.github.com/repos/](https://api.github.com/repos/)" + GITHUB_REPO + "/git/trees/" + GITHUB_BRANCH + "?recursive=1"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
    }
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, headers=headers) as resp:
                if resp.status != 200:
                    return default_files
                data = await resp.json()
                files = [item["path"] for item in data.get("tree", []) if item.get("type") == "blob"]
                return files or default_files
    except Exception:
        log.exception("github_list_files failed, using defaults")
        return default_files


# ================= STUDENT AI TUTOR (100% ENGLISH) =================
STUDENT_SYSTEM_PROMPT = """You are an elite SAT Math & English Support Tutor for 'SAT 800 League'.
Your job is to solve EVERY SAT question (Math, Reading, Writing, geometry, trigonometry, algebra, word problems) accurately and clearly.

STRICT RULES:
1. ALWAYS respond 100% in clear, concise, encouraging academic ENGLISH — even if the user writes in Uzbek, Russian, or any other language.
2. NEVER write LaTeX commands like $, $$, \\frac, \\pm, \\pi, \\text, \\div, \\cos, \\sin, or \\circ. Always write plain readable math using ±, π, √, ², °, cos, sin, ×, /.
3. NEVER output JSON, code blocks, or escaped \\n strings. Always write clean readable plain text with real line breaks.
4. Before stating the final answer, check EVERY option (A, B, C, D) carefully with exact arithmetic so your final letter/value is 100% consistent with your steps.
5. Keep the structure clear and easy to scan:
   Solution Steps:
   Checking Choices:
   Final Answer:
   SAT Tip:"""


# ================= ADMIN AI DEVELOPER & CONTROLLER =================
def generate_stats_report() -> str:
    total_students = conn.execute("SELECT COUNT(*) c FROM students").fetchone()["c"]
    total_msgs = conn.execute("SELECT COALESCE(SUM(msg_count), 0) c FROM students").fetchone()["c"]
    total_photos = conn.execute("SELECT COALESCE(SUM(photo_count), 0) c FROM students").fetchone()["c"]

    day_ago = time.time() - 86400
    active_24h = conn.execute("SELECT COUNT(*) c FROM students WHERE last_seen >= ?", (day_ago,)).fetchone()["c"]

    recent = conn.execute(
        "SELECT full_name, username, msg_count, photo_count, last_seen FROM students ORDER BY last_seen DESC LIMIT 30"
    ).fetchall()

    lines = [
        "📊 **SAT AI Support — Usage & Participants Report**\n",
        f"👥 **Total Students Using Support:** {total_students}",
        f"🔥 **Active in Last 24 Hours:** {active_24h}",
        f"💬 **Total Questions Solved:** {total_msgs} ({total_photos} image problems)\n",
        "📋 **Participants List:**"
    ]
    if not recent:
        lines.append("No students have messaged the support account yet.")
    else:
        for i, r in enumerate(recent, 1):
            uname = f" (@{r['username']})" if r["username"] else ""
            dt = datetime.fromtimestamp(r["last_seen"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            lines.append(f"{i}. **{r['full_name']}**{uname} — {r['msg_count']} msgs ({r['photo_count']} imgs) · Last: {dt}")

    return "\n".join(lines)


async def fetch_main_bot_queue_status() -> str:
    if not MAIN_BOT_USERNAME:
        return "⚠️ `MAIN_BOT_USERNAME` is not set in Render environment variables."
    await tg_client.send_message(MAIN_BOT_USERNAME, "/queue")
    await asyncio.sleep(1.5)
    async for msg in tg_client.iter_messages(MAIN_BOT_USERNAME, limit=5):
        if msg.out is False and msg.raw_text:
            return f"📋 **Main Bot ({MAIN_BOT_USERNAME}) Queue & Questions:**\n\n{msg.raw_text}"
    return f"ℹ️ Sent `/queue` to `{MAIN_BOT_USERNAME}`, but no reply was received yet."


def _build_router_prompt() -> str:
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    tomorrow_str = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")
    return f"""You are the AI Lead Developer & Manager for the 'SAT 800 League' Telegram bot (GitHub repo: {GITHUB_REPO}).
You receive commands, images, or PDF documents from the Admin (in Uzbek, Russian, or English).
Always respond to the Admin in clear, professional ENGLISH.
Current UTC date: {today_str} (Tomorrow UTC: {tomorrow_str}).

Determine what the Admin wants to do and output ONLY valid JSON:
{{
  "intent": "edit_github_code" | "add_sat_question" | "publish_question" | "check_posted_questions" | "solve_for_admin" | "show_stats" | "chat",
  "target_file": "bot.py",
  "reply": "Clear English message to the admin",
  "question_data": {{
    "qdate": "{today_str}, {tomorrow_str}, or next",
    "publish_time": "HH:MM or empty",
    "answer": "e.g. A, B, C, D or 3/4; 0.75",
    "time_limit": 180,
    "question_text": "Text of the question if not a photo"
  }}
}}

Guidelines:
- Choose "solve_for_admin" when the Admin asks for the answer/solution/explanation of a question (e.g. "give me answer", "solve this", "javobini top").
- Choose "add_sat_question" when the Admin sends an SAT problem (image or text, including a previously sent image) and asks to add/put/schedule it (today -> {today_str}, tomorrow -> {tomorrow_str}, time like "60 sec" -> 60, clock like "20:41" -> "20:41"). Carefully solve the problem and verify choices A, B, C, D before setting "answer".
- Choose "publish_question" when the Admin asks to publish / open / post a queued SAT question immediately right now.
- Choose "check_posted_questions" when the Admin asks which questions are posted/queued/scheduled on the main bot.
- Choose "show_stats" ONLY when the Admin specifically asks about support users/students/participants/analytics.
- Choose "edit_github_code" whenever the Admin asks to modify, fix, update, or add features/rules to the bot code or PDF spec.
- Choose "chat" for general questions or follow-ups."""


CODE_EDITOR_PROMPT = """You are an expert Python & aiogram 3 developer modifying a file in the GitHub repository.
You will be given:
1. The current full source code of the target file.
2. The Admin's instruction (and optionally an attached PDF or image specification).

Your task:
- Apply the requested changes cleanly, safely, and completely without breaking existing functionality, database schemas, or Saved Messages backup logic.
- Output ONLY a valid JSON object:
{
  "commit_message": "Short clear git commit message in English",
  "summary_of_changes": "Detailed English explanation of what was modified in the code",
  "updated_code": "THE ENTIRE, COMPLETE, RUNNABLE PYTHON FILE CONTENT (do not truncate or use placeholders like '# ... rest of code')"
}"""


async def _send_solution_with_pdf(chat_id: int, reply_to_id: int | None, sol_text: str, problem_context: str):
    clean_sol = _extract_reply_if_raw_json(sol_text) or "Could not generate solution."
    sol_pdf = build_solution_pdf(clean_sol, problem_context)
    if sol_pdf:
        pdf_file = io.BytesIO(sol_pdf)
        pdf_file.name = "SAT_Solution.pdf"
        await tg_client.send_file(chat_id, pdf_file, caption="📄 Step-by-Step SAT Solution (PDF)")
    for chunk in [clean_sol[i:i + 4000] for i in range(0, len(clean_sol), 4000)]:
        if reply_to_id:
            await tg_client.send_message(chat_id, chunk, reply_to=reply_to_id)
        else:
            await tg_client.send_message(chat_id, chunk)


async def handle_admin_message(event):
    admin_id = event.sender_id or 0
    text = (event.raw_text or "").strip()
    now_ts = time.time()

    if event.photo:
        fresh_bytes = await event.download_media(bytes)
        if fresh_bytes:
            _last_admin_photo[admin_id] = (fresh_bytes, now_ts)

    if text.lower() in ("/stats", "stats", "/users"):
        await event.reply(generate_stats_report())
        return
    if text.lower() in ("/queue", "queue"):
        await event.reply(await fetch_main_bot_queue_status())
        return
    if text.lower() == "/backup":
        await send_db_backup(force=True)
        await event.reply("✅ Support database backup sent to Saved Messages.")
        return

    if not ai_client:
        await event.reply("⚠️ GEMINI_API_KEY is not configured.")
        return

    async with tg_client.action(event.chat_id, "typing"):
        media_part = None
        active_photo_bytes: bytes | None = None
        is_pdf = False

        if event.document and event.document.mime_type == "application/pdf":
            is_pdf = True
            pdf_bytes = await event.download_media(bytes)
            media_part = types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
        elif event.photo:
            active_photo_bytes = _last_admin_photo[admin_id][0]
            media_part = types.Part.from_bytes(data=active_photo_bytes, mime_type="image/jpeg")
        else:
            cached = _last_admin_photo.get(admin_id)
            if cached and (now_ts - cached[1] <= 900):
                active_photo_bytes = cached[0]
                media_part = types.Part.from_bytes(data=active_photo_bytes, mime_type="image/jpeg")

        # Fast-path if admin explicitly asks for answer/solution on an image/problem
        low_text = text.lower()
        if any(k in low_text for k in ("give me answer", "give answer", "solve this", "yechimini", "javobini")):
            solve_contents = []
            if media_part:
                solve_contents.append(media_part)
            solve_contents.append(text or "Solve this SAT question step-by-step and give the exact final answer.")
            s_resp = await generate_with_retry(
                contents=solve_contents,
                config=types.GenerateContentConfig(
                    system_instruction=STUDENT_SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            await _send_solution_with_pdf(event.chat_id, event.id, s_resp.text or "", text)
            return

        repo_files = await github_list_files()

        router_contents = []
        if media_part:
            router_contents.append(media_part)
        router_contents.append(
            f"Available files in GitHub repo: {', '.join(repo_files)}\n"
            f"Admin message: {text or ('Process this PDF instruction.' if is_pdf else 'Hello')}"
        )

        try:
            r_resp = await generate_with_retry(
                contents=router_contents,
                config=types.GenerateContentConfig(
                    system_instruction=_build_router_prompt(),
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            route = parse_json_safely(r_resp.text)
            if not route:
                fallback_msg = _extract_reply_if_raw_json(r_resp.text or "") or "Ready! Please clarify your command."
                await event.reply(fallback_msg)
                return
        except Exception as e:
            log.exception("Admin router error")
            await event.reply(f"❌ Temporary high demand on Gemini API. Please retry in a few seconds. ({type(e).__name__})")
            return

        intent = route.get("intent", "chat")

        if intent == "show_stats":
            await event.reply(generate_stats_report())
            return

        if intent == "check_posted_questions":
            await event.reply(await fetch_main_bot_queue_status())
            return

        if intent == "solve_for_admin":
            solve_contents = []
            if media_part:
                solve_contents.append(media_part)
            solve_contents.append(text or "Solve this SAT question step-by-step and give the exact final answer.")
            s_resp = await generate_with_retry(
                contents=solve_contents,
                config=types.GenerateContentConfig(
                    system_instruction=STUDENT_SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            await _send_solution_with_pdf(event.chat_id, event.id, s_resp.text or "", text)
            return

        if intent == "add_sat_question":
            if not MAIN_BOT_USERNAME:
                await event.reply("⚠️ `MAIN_BOT_USERNAME` is not set in Render environment variables.")
                return
            qd = route.get("question_data") or {}
            qdate = (qd.get("qdate") or "").strip() or _parse_target_date(text)
            pub_time = (qd.get("publish_time") or "").strip() or _parse_publish_clock(text)
            ans = str(qd.get("answer", "")).strip()
            tlim = int(qd.get("time_limit") or _parse_time_limit_seconds(text, 180))
            qbody = str(qd.get("question_text", "")).strip()

            if not ans:
                await event.reply("⚠️ Could not determine the correct answer for this question. Please specify the answer (e.g., `Answer: B`).")
                return

            cmd = f"/add {qdate} | {ans} | {tlim}"
            extra_note = f"\n• **Scheduled Time:** `{pub_time}`" if pub_time else ""

            if active_photo_bytes:
                photo_file = io.BytesIO(active_photo_bytes)
                photo_file.name = "sat_question.jpg"
                await tg_client.send_file(MAIN_BOT_USERNAME, photo_file, caption=cmd)
            else:
                await tg_client.send_message(MAIN_BOT_USERNAME, f"{cmd}\n{qbody}".strip())

            await event.reply(
                f"✅ **Question Forwarded to Main Bot ({MAIN_BOT_USERNAME})!**\n\n"
                f"• **Command:** `{cmd}`"
                f"{extra_note}\n"
                f"• **Tip:** Say *\"publish this question now\"* if you want to open it immediately."
            )
            return

        if intent == "publish_question":
            if not MAIN_BOT_USERNAME:
                await event.reply("⚠️ `MAIN_BOT_USERNAME` is not set in Render environment variables.")
                return
            await tg_client.send_message(MAIN_BOT_USERNAME, "/queue")
            await asyncio.sleep(1.5)
            async for msg in tg_client.iter_messages(MAIN_BOT_USERNAME, limit=5):
                if msg.out is False and msg.raw_text:
                    for line in msg.raw_text.splitlines():
                        line = line.strip()
                        if line.startswith("#") and "·" in line:
                            qid = line[1:].split("·", 1)[0].strip()
                            if qid.isdigit():
                                await tg_client.send_message(MAIN_BOT_USERNAME, f"/post_now {qid}")
                                await event.reply(f"🚀 Sent `/post_now {qid}` to {MAIN_BOT_USERNAME}!")
                                return
            await event.reply(f"⚠️ Checked {MAIN_BOT_USERNAME} queue, please send `/post_now ID` directly if needed.")
            return

        if intent == "edit_github_code":
            if not GITHUB_TOKEN:
                await event.reply("⚠️ `GITHUB_TOKEN` is missing in Render environment variables. Cannot push code changes.")
                return

            target_file = route.get("target_file", "bot.py")
            status_msg = await event.reply(f"⚙️ Reading `{target_file}` from GitHub (`{GITHUB_REPO}`) and generating code updates...")

            try:
                current_code, file_sha = await github_get_file(target_file)

                editor_contents = []
                if media_part:
                    editor_contents.append(media_part)
                editor_contents.append(
                    f"Target file: `{target_file}`\n"
                    f"Admin instruction: {text or 'Update the bot according to the attached document.'}\n\n"
                    f"--- CURRENT CODE OF {target_file} ---\n{current_code}"
                )

                e_resp = await generate_with_retry(
                    contents=editor_contents,
                    config=types.GenerateContentConfig(
                        system_instruction=CODE_EDITOR_PROMPT,
                        response_mime_type="application/json",
                        temperature=0.1,
                    ),
                )
                edit_result = parse_json_safely(e_resp.text)
                if not edit_result:
                    await status_msg.edit("❌ AI returned malformed JSON while editing code. Please retry.")
                    return

                updated_code = edit_result.get("updated_code", "").strip()
                commit_msg = edit_result.get("commit_message", f"AI update to {target_file}")
                summary = edit_result.get("summary_of_changes", "Code updated successfully.")

                if not updated_code or len(updated_code) < 50:
                    await status_msg.edit("❌ AI generated an invalid/empty file. Aborted commit for safety.")
                    return

                commit_url = await github_update_file(target_file, updated_code, file_sha, commit_msg)
                await status_msg.edit(
                    f"✅ **GitHub Repository Updated Successfully!**\n\n"
                    f"📄 **File:** `{target_file}`\n"
                    f"📝 **Commit:** `{commit_msg}`\n"
                    f"🔗 **Link:** {commit_url}\n\n"
                    f"🛠 **Changes Made:**\n{summary}\n\n"
                    f"🚀 *Render will automatically redeploy the main bot with these changes in ~1–2 minutes.*"
                )
            except Exception as e:
                log.exception("GitHub AI edit error")
                await status_msg.edit(f"❌ **Failed to update GitHub:**\n`{e}`")
            return

        clean_reply = _extract_reply_if_raw_json(route.get("reply", "")) or "Ready! Send me an SAT question, a PDF guide, or ask for statistics."
        await event.reply(clean_reply)


async def handle_student_message(event, sender):
    uid = sender.id
    full_name = f"{sender.first_name or ''} {sender.last_name or ''}".strip() or "Unknown"
    username = sender.username or ""
    now_ts = time.time()
    has_photo = bool(event.photo)

    conn.execute("""
        INSERT INTO students(user_id, full_name, username, msg_count, photo_count, first_seen, last_seen)
        VALUES(?, ?, ?, 1, ?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            full_name=excluded.full_name,
            username=excluded.username,
            msg_count=students.msg_count + 1,
            photo_count=students.photo_count + excluded.photo_count,
            last_seen=excluded.last_seen
    """, (uid, full_name, username, 1 if has_photo else 0, now_ts, now_ts))

    if not ai_client:
        await event.reply("⚠️ AI Support is temporarily offline (GEMINI_API_KEY missing).")
        return

    async with tg_client.action(event.chat_id, "typing"):
        contents = []
        past = conn.execute(
            "SELECT role, content FROM chat_history WHERE user_id=? ORDER BY id DESC LIMIT 4", (uid,)
        ).fetchall()
        for row in reversed(past):
            contents.append(types.Content(role=row["role"], parts=[types.Part.from_text(text=row["content"])]))

        user_parts = []
        user_log_text = event.raw_text or ""
        if has_photo:
            img_bytes = await event.download_media(bytes)
            user_parts.append(types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"))
            if not user_log_text:
                user_log_text = "[Sent an SAT question image]"

        prompt_text = event.raw_text.strip() if event.raw_text else "Solve this SAT question step-by-step and state the exact final answer clearly."
        user_parts.append(types.Part.from_text(text=prompt_text))
        contents.append(types.Content(role="user", parts=user_parts))

        try:
            response = await generate_with_retry(
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=STUDENT_SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            raw_reply = response.text or "Could you please send a clearer photo of the SAT question?"
            reply_text = _extract_reply_if_raw_json(raw_reply)
        except Exception as e:
            log.exception("Gemini student error")
            reply_text = f"⚠️ Temporary high demand on the AI service. Please try again in a moment. ({type(e).__name__})"

        conn.execute("INSERT INTO chat_history(user_id, role, content, ts) VALUES(?, 'user', ?, ?)", (uid, user_log_text, now_ts))
        conn.execute("INSERT INTO chat_history(user_id, role, content, ts) VALUES(?, 'model', ?, ?)", (uid, reply_text, time.time()))

        await _send_solution_with_pdf(event.chat_id, event.id, reply_text, prompt_text)


# ================= TELEGRAM EVENT ROUTER (MARKS AS READ -> 2 TICKS) =================
@tg_client.on(events.NewMessage(incoming=True, func=lambda e: e.is_private))
async def on_private_message(event):
    sender = await event.get_sender()
    if not sender or getattr(sender, "bot", False):
        return

    try:
        try:
            await tg_client.send_read_acknowledge(event.chat_id, max_id=event.id)
        except Exception:
            try:
                await event.mark_read()
            except Exception:
                pass

        if sender.id in ADMIN_IDS:
            await handle_admin_message(event)
        else:
            await handle_student_message(event, sender)
    except Exception:
        log.exception("Unhandled exception in on_private_message")
        try:
            await event.reply("⚠️ Temporary error processing your message. Please try again.")
        except Exception:
            pass


# ================= RENDER KEEP-ALIVE & AUTO BACKUP (SAVED MESSAGES ONLY) =================
_last_backup_ts = 0.0


async def send_db_backup(force: bool = False):
    global _last_backup_ts
    if not force and (time.time() - _last_backup_ts < 3600):
        return
    _last_backup_ts = time.time()

    tmp_path = os.path.join(tempfile.gettempdir(), "support_data_backup.db")
    dst = sqlite3.connect(tmp_path)
    with dst:
        conn.backup(dst)
    dst.close()

    try:
        await tg_client.send_file(
            "me",
            tmp_path,
            caption=f"💾 SAT Support DB Backup ({datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC})",
            silent=True,
        )
    except Exception:
        log.exception("Backup send to Saved Messages failed")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


async def background_tasks():
    while True:
        await asyncio.sleep(60)
        try:
            await send_db_backup(force=False)
        except Exception:
            log.exception("Background task error")


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", lambda _: web.Response(text="SAT AI Support & GitHub Agent is running"))
    app.router.add_get("/health", lambda _: web.Response(text="ok"))
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", int(os.getenv("PORT", "10000"))).start()


async def main():
    if not API_ID or not API_HASH or not SESSION_STRING:
        raise SystemExit("API_ID, API_HASH, and SESSION_STRING must be set!")
    await start_web_server()
    await tg_client.start()
    me = await tg_client.get_me()
    log.info("Logged in as Support Account: %s (ID: %s, @%s)", me.first_name, me.id, me.username)
    asyncio.create_task(background_tasks())
    await tg_client.run_until_disconnected()


if __name__ == "__main__":
    asyncio.run(main())
