import asyncio
import base64
import io
import json
import logging
import math
import os
import sqlite3
import tempfile
import textwrap
import time
from datetime import datetime, timedelta, timezone

import aiohttp
from aiohttp import web
from google import genai
from google.genai import types
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from telethon import TelegramClient, events
from telethon.sessions import StringSession

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("sat_support")

# ================= ENVIRONMENT VARIABLES =================
API_ID = int(os.getenv("API_ID", "0"))
API_HASH = os.getenv("API_HASH", "")
SESSION_STRING = os.getenv("SESSION_STRING", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash")

# GitHub Integration (for modifying isaqjonovabdulloh2-stack/satlanguage directly)
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
GITHUB_REPO = os.getenv("GITHUB_REPO", "isaqjonovabdulloh2-stack/satlanguage")
GITHUB_BRANCH = os.getenv("GITHUB_BRANCH", "main")

# Main SAT Bot username (e.g. @sat800league_bot) to forward /add and /post_now
MAIN_BOT_USERNAME = os.getenv("MAIN_BOT_USERNAME", "")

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


# ================= VISUAL SOLUTION IMAGE GENERATOR =================
def _load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _render_unit_circle_plot_bytes() -> bytes:
    fig, ax = plt.subplots(figsize=(5.4, 5.4), dpi=160)
    ax.set_aspect("equal")

    angles = [i * 2 * math.pi / 360 for i in range(361)]
    ax.plot([math.cos(a) for a in angles], [math.sin(a) for a in angles], color="#2563EB", linewidth=2.2)

    ax.axhline(0, color="#64748B", linewidth=1)
    ax.axvline(0, color="#64748B", linewidth=1)

    y_val = math.sqrt(3) / 2
    ax.scatter([0, 1, 0.5, 0.5], [0, 0, y_val, -y_val], color="#DC2626", zorder=5)
    ax.plot([0, 1], [0, 0], linestyle="--", color="#0F172A", linewidth=1.3)
    ax.plot([0, 0.5], [0, y_val], color="#059669", linewidth=1.6)
    ax.plot([0, 0.5], [0, -y_val], color="#D97706", linewidth=1.6)
    ax.plot([0.5, 0.5], [-y_val, y_val], linestyle=":", color="#475569", linewidth=1.3)

    ax.text(0.04, -0.14, "Q(0, 0)", fontsize=10, fontweight="bold", color="#0F172A")
    ax.text(1.04, 0.04, "P(1, 0)", fontsize=10, fontweight="bold", color="#0F172A")
    ax.text(0.55, y_val + 0.05, "R₁(1/2, +√3/2)\nθ = +π/3", fontsize=9, color="#059669")
    ax.text(0.55, -y_val - 0.20, "R₂(1/2, -√3/2)\nθ = -π/3", fontsize=9, color="#D97706")

    ax.set_xlim(-1.35, 1.52)
    ax.set_ylim(-1.35, 1.35)
    ax.set_title("Unit Circle: x = cos(θ) = 1/2  ⇒  θ = ±π/3 + 2πk", fontsize=10.5, pad=10)
    ax.grid(True, linestyle="--", alpha=0.35)

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def build_solution_image(solution_text: str, problem_context: str) -> bytes | None:
    """Creates a clean visual solution sheet image (with diagram if applicable + step-by-step summary)."""
    try:
        width = 1000
        bg_color = (15, 23, 42)
        card_color = (30, 41, 59)
        accent_color = (56, 189, 248)
        text_color = (241, 245, 249)
        muted_color = (148, 163, 184)

        font_title = _load_font(28, bold=True)
        font_sub = _load_font(18, bold=True)
        font_body = _load_font(18, bold=False)

        cleaned_lines = []
        for raw_line in (solution_text or "").splitlines():
            line = raw_line.replace("**", "").replace("*", "").replace("`", "").strip()
            if not line:
                continue
            wrapped = textwrap.wrap(line, width=82)
            cleaned_lines.extend(wrapped)

        display_lines = cleaned_lines[:24]

        combined_ctx = f"{problem_context}\n{solution_text}".lower()
        has_diagram = any(k in combined_ctx for k in ("unit circle", "radians", "pqr", "cos", "sin", "angle", "circle"))

        diagram_img = None
        if has_diagram:
            diag_bytes = _render_unit_circle_plot_bytes()
            diagram_img = Image.open(io.BytesIO(diag_bytes)).convert("RGBA")
            diagram_img = diagram_img.resize((440, 440), Image.Resampling.LANCZOS)

        text_block_h = len(display_lines) * 26 + 40
        diag_block_h = (diagram_img.height + 36) if diagram_img else 0
        total_h = 115 + diag_block_h + text_block_h + 40

        img = Image.new("RGBA", (width, total_h), bg_color)
        draw = ImageDraw.Draw(img)

        draw.rounded_rectangle([24, 20, width - 24, 86], radius=14, fill=card_color, outline=accent_color, width=2)
        draw.text((44, 36), "SAT 800 LEAGUE — VISUAL SOLUTION & STEPS", font=font_title, fill=accent_color)

        y_cursor = 104

        if diagram_img:
            draw.rounded_rectangle([24, y_cursor, width - 24, y_cursor + diag_block_h], radius=14, fill=card_color)
            x_center = (width - diagram_img.width) // 2
            img.paste(diagram_img, (x_center, y_cursor + 18), diagram_img)
            y_cursor += diag_block_h + 18

        draw.rounded_rectangle([24, y_cursor, width - 24, y_cursor + text_block_h], radius=14, fill=card_color)
        draw.text((44, y_cursor + 14), "Step-by-Step Breakdown:", font=font_sub, fill=accent_color)

        ty = y_cursor + 44
        for line in display_lines:
            color = accent_color if ("final answer" in line.lower() or "choice" in line.lower() or line.startswith(("1.", "2.", "3.", "4."))) else text_color
            draw.text((44, ty), line, font=font_body, fill=color)
            ty += 26

        draw.text((44, total_h - 30), "SAT 800 AI Support • Step-by-Step Visual Guide", font=_load_font(15), fill=muted_color)

        out_buf = io.BytesIO()
        img.convert("RGB").save(out_buf, format="PNG", optimize=True)
        out_buf.seek(0)
        return out_buf.read()
    except Exception:
        log.exception("Failed to build visual solution image")
        return None


# ================= GITHUB API HELPERS =================
async def github_get_file(file_path: str) -> tuple[str, str]:
    url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{file_path}?ref={GITHUB_BRANCH}"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
    }
    async with aiohttp.ClientSession() as session:
        async with session.get(url, headers=headers) as resp:
            if resp.status != 200:
                err = await resp.text()
                raise RuntimeError(f"GitHub GET {file_path} failed ({resp.status}): {err}")
            data = await resp.json()
            content = base64.b64decode(data["content"]).decode("utf-8")
            return content, data["sha"]


async def github_update_file(file_path: str, new_content: str, sha: str, commit_msg: str) -> str:
    url = f"https://api.github.com/repos/{GITHUB_REPO}/contents/{file_path}"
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
                raise RuntimeError(f"GitHub PUT {file_path} failed ({resp.status}): {err}")
            data = await resp.json()
            return data["commit"]["html_url"]


async def github_list_files() -> list[str]:
    url = f"https://api.github.com/repos/{GITHUB_REPO}/git/trees/{GITHUB_BRANCH}?recursive=1"
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json",
    }
    async with aiohttp.ClientSession() as session:
        async with session.get(url, headers=headers) as resp:
            if resp.status != 200:
                return ["bot.py", "db.py", "config.py", "scoring.py", "card.py", "requirements.txt"]
            data = await resp.json()
            return [item["path"] for item in data.get("tree", []) if item["type"] == "blob"]


# ================= STUDENT AI TUTOR (100% ENGLISH) =================
STUDENT_SYSTEM_PROMPT = """You are an elite SAT Math & English Support Tutor for 'SAT 800 League'.
Your job is to help students understand SAT problems they send as images or text.

STRICT RULES:
1. ALWAYS respond 100% in clear, encouraging, academic ENGLISH — even if the student writes in Uzbek, Russian, or any other language.
2. NEVER output raw LaTeX like $...$, $$...$$, \\frac{...}{...}, \\text{...}, or \\div. Write clean, readable plain math using Unicode symbols (², ³, √, π, ±, ≠, ≤, ≥, ×, /) so Telegram renders every character cleanly.
3. Carefully check every arithmetic step and every answer choice (A, B, C, D) before choosing the final answer. Never guess or contradict your own algebra.
4. Structure every solution cleanly:
   - **Problem Overview**
   - **Step-by-Step Solution**
   - **Choice Check (A, B, C, D)**
   - **Final Answer**
   - **SAT Tip**
5. If a message is unrelated to SAT or studying, politely decline in English and offer help with SAT prep."""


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
            "SELECT role, content FROM chat_history WHERE user_id=? ORDER BY id DESC LIMIT 6", (uid,)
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

        prompt_text = event.raw_text.strip() if event.raw_text else "Please solve this SAT problem step-by-step in full detail in English."
        user_parts.append(types.Part.from_text(text=prompt_text))
        contents.append(types.Content(role="user", parts=user_parts))

        try:
            response = await generate_with_retry(
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=STUDENT_SYSTEM_PROMPT,
                    temperature=0.2,
                ),
            )
            reply_text = response.text or "Could you please send a clearer photo of the SAT question?"
        except Exception as e:
            log.exception("Gemini student error")
            reply_text = f"⚠️ Temporary high demand on the AI service. Please try again in a moment. ({type(e).__name__})"

        conn.execute("INSERT INTO chat_history(user_id, role, content, ts) VALUES(?, 'user', ?, ?)", (uid, user_log_text, now_ts))
        conn.execute("INSERT INTO chat_history(user_id, role, content, ts) VALUES(?, 'model', ?, ?)", (uid, reply_text, time.time()))

        solution_img = build_solution_image(reply_text, prompt_text)
        if solution_img:
            await tg_client.send_file(
                event.chat_id,
                solution_img,
                caption="📐 Step-by-Step Visual Solution",
            )

        for chunk in [reply_text[i:i + 4000] for i in range(0, len(reply_text), 4000)]:
            await event.reply(chunk)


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


def _build_router_prompt() -> str:
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    tomorrow_str = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")
    return f"""You are the AI Lead Developer & Manager for the 'SAT 800 League' Telegram bot (GitHub repo: isaqjonovabdulloh2-stack/satlanguage).
You receive commands, images, or PDF documents from the Admin (in Uzbek, Russian, or English).
Always respond to the Admin in clear, professional ENGLISH.
Current UTC date: {today_str} (Tomorrow UTC: {tomorrow_str}).

Determine what the Admin wants to do and output ONLY valid JSON:
{{
  "intent": "edit_github_code" | "add_sat_question" | "publish_question" | "show_stats" | "chat",
  "target_file": "bot.py",
  "reply": "Clear English message to the admin",
  "question_data": {{
    "qdate": "{today_str}, {tomorrow_str}, or next",
    "answer": "e.g. A, B, C, D or 3/4; 0.75",
    "time_limit": 180,
    "question_text": "Text of the question if not a photo"
  }}
}}

Guidelines:
- Choose "add_sat_question" when the Admin sends an SAT math problem (image or text) and asks to add it (for today -> {today_str}, for tomorrow -> {tomorrow_str}, or if time limit is given like "60 sec is given" -> 60). Always compute the exact correct SAT answer if not explicitly written!
- Choose "publish_question" when the Admin asks to publish / open / post a queued SAT question immediately right now.
- Choose "edit_github_code" whenever the Admin asks to modify, fix, update, or add features/rules to the bot code or PDF spec.
- Choose "show_stats" when the Admin asks for user statistics or participants.
- Choose "chat" for general questions or follow-ups."""


CODE_EDITOR_PROMPT = """You are an expert Python & aiogram 3 developer modifying a file in the GitHub repository `isaqjonovabdulloh2-stack/satlanguage`.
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


async def handle_admin_message(event):
    text = (event.raw_text or "").strip()

    if text.lower() in ("/stats", "stats", "/users"):
        await event.reply(generate_stats_report())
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
        is_pdf = False
        if event.document and event.document.mime_type == "application/pdf":
            is_pdf = True
            pdf_bytes = await event.download_media(bytes)
            media_part = types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
        elif event.photo:
            img_bytes = await event.download_media(bytes)
            media_part = types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")

        repo_files = await github_list_files() if GITHUB_TOKEN else ["bot.py", "db.py", "config.py"]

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
            route = json.loads(r_resp.text)
        except Exception as e:
            log.exception("Admin router error")
            await event.reply(f"❌ Temporary high demand on Gemini API. Please retry in a few seconds. ({type(e).__name__})")
            return

        intent = route.get("intent", "chat")

        # 1. SHOW STATS
        if intent == "show_stats":
            await event.reply(generate_stats_report())
            return

        # 2. ADD SAT QUESTION TO MAIN BOT
        if intent == "add_sat_question":
            if not MAIN_BOT_USERNAME:
                await event.reply("⚠️ `MAIN_BOT_USERNAME` is not set in Render environment variables.")
                return
            qd = route.get("question_data") or {}
            qdate = qd.get("qdate", "next")
            ans = str(qd.get("answer", "")).strip()
            tlim = int(qd.get("time_limit") or 180)
            qbody = str(qd.get("question_text", "")).strip()

            if not ans:
                await event.reply("⚠️ Could not determine the correct answer for this question. Please specify the answer (e.g., `Answer: B`).")
                return

            cmd = f"/add {qdate} | {ans} | {tlim}"
            if event.photo:
                await tg_client.send_file(MAIN_BOT_USERNAME, event.photo, caption=cmd)
            else:
                await tg_client.send_message(MAIN_BOT_USERNAME, f"{cmd}\n{qbody}".strip())

            await event.reply(
                f"✅ **Question Forwarded to Main Bot ({MAIN_BOT_USERNAME})!**\n\n"
                f"• **Command:** `{cmd}`\n"
                f"• **Tip:** Say *\"publish this question now\"* if you want to open it immediately."
            )
            return

        # 3. PUBLISH / OPEN QUEUED QUESTION IMMEDIATELY ON MAIN BOT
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

        # 4. EDIT GITHUB CODE DIRECTLY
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
                edit_result = json.loads(e_resp.text)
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

        # 5. GENERAL CHAT
        await event.reply(route.get("reply", "Ready! Send me an SAT question, a PDF guide, or ask for statistics."))


# ================= TELEGRAM EVENT ROUTER =================
@tg_client.on(events.NewMessage(incoming=True, func=lambda e: e.is_private))
async def on_private_message(event):
    sender = await event.get_sender()
    if not sender or getattr(sender, "bot", False):
        return

    if sender.id in ADMIN_IDS:
        await handle_admin_message(event)
    else:
        await handle_student_message(event, sender)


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
