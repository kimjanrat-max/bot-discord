import asyncio
import io
import json
import os
import re
import time
import aiohttp
from aiohttp import web
import discord
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel

# โหลดค่าจากไฟล์ .env (กรณีรันบนคอมส่วนตัว)
load_dotenv()

DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GOOGLE_DOC_WEBHOOK_URL = os.getenv("GOOGLE_DOC_WEBHOOK_URL")
OUTPUT_JSON_FILE = os.getenv("OUTPUT_JSON_FILE", "history_output.json")

# 1. กำหนดชื่อยศที่อนุญาตให้ใช้คำสั่งบอท (!scan, !rename, !clear, !timer)
ALLOWED_ROLES = ["แอดมิน", "Admin", "หัวกิลด์", "รองหัวกิลด์"]

# 2. กำหนดกลุ่มห้องแปลภาษาอัตโนมัติข้ามห้อง (แยกได้หลายกลุ่ม ไม่ปนกัน)
# วิธีใช้: "ชื่อกลุ่ม": { Channel_ID: "ชื่อภาษา", ... }
TRANSLATE_GROUPS: dict[str, dict[int, str]] = {
        "1586041066145185837": {
            1586046719353946264: "Thai",        # ID ห้องแชททั่วไป (ไทย)
            1583224559824412732: "Chinese",     # ID ห้องแชททั่วไป (จีน)
            1578335300613046302: "Indonesian",  # ID ห้องแชททั่วไป (อินโด)
            1578335014259785828: "English",     # ID ห้องแชททั่วไป (อังกฤษ)
            1567938780873105519: "Vietnamese",  # ID ห้องแชททั่วไป (เวียดนาม)

        },
        "1586314320931856435": {
            1567936264278245512: "Thai",        # ID ห้องวางแผนวอร์ (ไทย)
            1586038278673535026: "Chinese",     # ID ห้องวางแผนวอร์ (จีน)
            1578335300613046302: "Indonesian",  # ID ห้องวางแผนวอร์ (อินโด)
            1586038406050353344: "Indonesian",  # ID ห้องแชททั่วไป (อินโด)
            1586038201913446400: "English",     # ID ห้องแชททั่วไป (อังกฤษ)
            1586038339247677490: "Vietnamese",  # ID ห้องแชททั่วไป (เวียดนาม)
        },
        "1567874922141712497": {
            1586039325802631259: "Thai",        # ID ห้องวางแผนวอร์ (ไทย)
            1586039444417552455: "Chinese",     # ID ห้องวางแผนวอร์ (จีน)
            1586039612948746301: "Indonesian",  # ID ห้องวางแผนวอร์ (อินโด)
            1586039612948746301: "Indonesian",  # ID ห้องแชททั่วไป (อินโด)
            1586044270488461517: "English",     # ID ห้องแชททั่วไป (อังกฤษ)
            1586039531893821450: "Vietnamese",  # ID ห้องแชททั่วไป (เวียดนาม)
    },
    
}

if not DISCORD_TOKEN or not GEMINI_API_KEY:
    raise ValueError("กรุณากรอก DISCORD_TOKEN และ GEMINI_API_KEY ให้เรียบร้อยก่อนรัน")

ai_client = genai.Client(api_key=GEMINI_API_KEY)


# โครงสร้าง JSON ที่ให้ AI แกะจากรูปภาพ
class ScannedResult(BaseModel):
    name: str | None = None              # ชื่อในเกม
    merit_points: int | None = None      # แต้มบุญ
    current_server: str | None = None    # Server ปัจจุบัน


def can_use_bot(member: discord.Member | discord.User) -> bool:
    """เช็กว่าผู้ใช้มีสิทธิ์สั่งงานคำสั่งของบอทหรือไม่"""
    if not isinstance(member, discord.Member):
        return False
    if member.guild_permissions.administrator or member == member.guild.owner:
        return True
    return any(role.name in ALLOWED_ROLES for role in member.roles)


async def scan_image_with_gemini(session: aiohttp.ClientSession, image_url: str, max_retries: int = 3) -> dict | None:
    """โหลดรูปภาพจาก Discord และส่งให้ Gemini AI แกะข้อมูลเป็น JSON (มีระบบลองใหม่ถ้าเจอ 503/429)"""
    try:
        async with session.get(image_url) as resp:
            if resp.status != 200:
                print(f"[WARN] โหลดรูปไม่สำเร็จ ({resp.status}): {image_url}")
                return None
            image_bytes = await resp.read()
        image = Image.open(io.BytesIO(image_bytes))
    except Exception as e:
        print(f"[ERROR] โหลดรูปภาพล้มเหลว ({image_url}): {e}")
        return None

    for attempt in range(1, max_retries + 1):
        try:
            response = await asyncio.to_thread(
                ai_client.models.generate_content,
                model="gemini-3.5-flash-lite",
                contents=[
                    image,
                    (
                        "อ่านข้อมูลจากภาพหน้าจอเกมนี้ แล้วดึงมาเฉพาะ 3 อย่างเท่านั้นคือ:\n"
                        "1. ชื่อ (name)\n"
                        "2. แต้มบุญ (merit_points) — เอาเฉพาะตัวเลขจำนวนเต็ม\n"
                        "3. Server ปัจจุบัน (current_server)\n"
                        "กรอกลงในโครงสร้าง JSON หากข้อมูลส่วนใดไม่ปรากฏในรูปให้ใส่ null"
                    ),
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ScannedResult,
                ),
            )
            return json.loads(response.text)

        except Exception as e:
            err_text = str(e)
            if ("503" in err_text or "429" in err_text or "UNAVAILABLE" in err_text) and attempt < max_retries:
                wait_time = attempt * 3
                print(f"[RETRY] เซิร์ฟเวอร์ AI แน่น (รอบที่ {attempt}/{max_retries}) รอ {wait_time} วินาทีแล้วลองสแกนรูปเดิมใหม่...")
                await asyncio.sleep(wait_time)
            else:
                print(f"[ERROR] สแกนรูปล้มเหลว ({image_url}): {e}")
                return None


def find_translate_group(channel_id: int) -> dict[int, str] | None:
    """หาว่าห้องนี้อยู่ในกลุ่มแปลภาษาไหน"""
    for group in TRANSLATE_GROUPS.values():
        if channel_id in group:
            return group
    return None


async def translate_text_multi(text: str, source_lang: str, target_langs: list[str], max_retries: int = 2) -> dict[str, str]:
    """ให้ Gemini AI แปลข้อความครั้งเดียวเป็นครบทุกภาษาเป้าหมาย ออกมาเป็น JSON"""
    langs_str = ", ".join(target_langs)
    prompt = (
        f"You are a natural, gaming-savvy Discord chat translator.\n"
        f"Translate the following message from {source_lang} into these languages: {langs_str}.\n"
        f"Keep gaming slang, names, numbers, mentions, emojis, and tone natural.\n"
        f"Return ONLY a valid JSON object where each key is the exact language name from [{langs_str}] "
        f"and the value is the translated string.\n\n"
        f"Message: {text}"
    )

    for attempt in range(1, max_retries + 1):
        try:
            response = await asyncio.to_thread(
                ai_client.models.generate_content,
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(response.text)
            if isinstance(data, dict):
                return data
            return {}
        except Exception as e:
            err_text = str(e)
            if ("503" in err_text or "429" in err_text or "UNAVAILABLE" in err_text) and attempt < max_retries:
                await asyncio.sleep(2)
            else:
                print(f"[ERROR] แปลภาษาล้มเหลว: {e}")
                return {}
    return {}


async def get_or_create_webhook(channel: discord.TextChannel) -> discord.Webhook | None:
    """ดึง Webhook เดิมของบอทในห้องนั้น หรือสร้างใหม่ถ้ายังไม่มี"""
    try:
        webhooks = await channel.webhooks()
        for wh in webhooks:
            if wh.name == "KimzaTranslator":
                return wh
        return await channel.create_webhook(name="KimzaTranslator")
    except discord.Forbidden:
        print(f"[WARN] บอทไม่มีสิทธิ์ Manage Webhooks ในห้อง #{channel.name}")
        return None
    except Exception as e:
        print(f"[ERROR] สร้าง/ดึง Webhook ในห้อง #{channel.name} ไม่สำเร็จ: {e}")
        return None


async def handle_multi_channel_translate(message: discord.Message):
    """จัดการแปลข้อความข้ามห้องอัตโนมัติเฉพาะภายในกลุ่มเดียวกัน"""
    if message.webhook_id is not None or message.author.bot:
        return

    group = find_translate_group(message.channel.id)
    if not group:
        return

    # ข้ามคำสั่งบอท
    if message.content.startswith("!"):
        return

    has_text = bool(message.content and message.content.strip())
    attachment_urls = [att.url for att in message.attachments]
    if not has_text and not attachment_urls:
        return

    src_channel_id = message.channel.id
    source_lang = group[src_channel_id]
    # ดึงเฉพาะห้องอื่นที่อยู่ในกลุ่มเดียวกันเท่านั้น
    target_items = [(cid, lang) for cid, lang in group.items() if cid != src_channel_id]
    if not target_items:
        return

    target_langs = list({lang for _, lang in target_items})

    # แปลข้อความครั้งเดียวเป็นครบทุกภาษาในกลุ่ม
    translations = {}
    if has_text:
        translations = await translate_text_multi(message.content.strip(), source_lang, target_langs)

    author_name = message.author.display_name
    avatar_url = message.author.display_avatar.url if message.author.display_avatar else None
    att_text = "\n" + "\n".join(attachment_urls) if attachment_urls else ""

    for target_cid, target_lang in target_items:
        target_channel = client.get_channel(target_cid)
        if not isinstance(target_channel, discord.TextChannel):
            continue

        translated_content = translations.get(target_lang, message.content.strip() if has_text else "")
        final_text = f"{translated_content}{att_text}".strip()
        if not final_text:
            continue

        webhook = await get_or_create_webhook(target_channel)
        if webhook:
            try:
                await webhook.send(
                    content=final_text,
                    username=f"{author_name} [{source_lang}]",
                    avatar_url=avatar_url,
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            except Exception as e:
                print(f"[ERROR] ส่ง Webhook ไปห้อง #{target_channel.name} ไม่สำเร็จ: {e}")
        else:
            # สำรองกรณีไม่มีสิทธิ์ Manage Webhooks
            try:
                await target_channel.send(
                    f"**{author_name} [{source_lang}]:** {final_text}",
                    allowed_mentions=discord.AllowedMentions.none(),
                )
            except Exception as e:
                print(f"[ERROR] ส่งข้อความแปลไปห้อง #{target_channel.name} ไม่สำเร็จ: {e}")


async def update_discord_nickname(
    guild: discord.Guild | None,
    member: discord.Member | discord.User,
    game_name: str | None
) -> bool:
    """เปลี่ยนชื่อเล่น (Nickname) ใน Discord ให้ตรงกับชื่อในเกม"""
    if not game_name:
        return False

    if not isinstance(member, discord.Member):
        if guild is not None:
            found_member = guild.get_member(member.id)
            if found_member is None:
                try:
                    found_member = await guild.fetch_member(member.id)
                except discord.NotFound:
                    print(f"[WARN] ไม่พบสมาชิก {member.display_name} (ID: {member.id}) ในเซิร์ฟเวอร์ (อาจออกไปแล้ว)")
                    return False
                except Exception as e:
                    print(f"[ERROR] ดึงข้อมูลสมาชิก {member.display_name} ไม่สำเร็จ: {e}")
                    return False
            member = found_member
        else:
            print("[WARN] ไม่สามารถเปลี่ยนชื่อได้เพราะข้อความนี้ไม่ได้อยู่ในเซิร์ฟเวอร์")
            return False

    new_nick = str(game_name).strip()[:32]
    if not new_nick:
        return False

    if member.display_name == new_nick:
        print(f"[SKIP] ชื่อของ {member.display_name} ตรงกับชื่อในเกมอยู่แล้ว")
        return True

    try:
        old_name = member.display_name
        await member.edit(nick=new_nick)
        print(f"[NICK] เปลี่ยนชื่อ {old_name} -> {new_nick} สำเร็จ")
        return True
    except discord.Forbidden:
        print(f"[WARN] ไม่มีสิทธิ์เปลี่ยนชื่อให้ {member.display_name} (ยศบอทอาจอยู่ต่ำกว่า หรือเป็นเจ้าของเซิร์ฟเวอร์)")
        return False
    except Exception as e:
        print(f"[ERROR] เปลี่ยนชื่อ {member.display_name} ไม่สำเร็จ: {e}")
        return False


async def send_to_google_doc(session: aiohttp.ClientSession, data: dict) -> bool:
    """ส่งข้อมูล JSON ไปยัง Google Apps Script เพื่อเขียนลง Google Docs"""
    if not GOOGLE_DOC_WEBHOOK_URL or "ใส่_" in GOOGLE_DOC_WEBHOOK_URL:
        return False

    try:
        async with session.post(GOOGLE_DOC_WEBHOOK_URL, json=data) as resp:
            if resp.status == 200:
                return True
            print(f"[WARN] Google Docs ตอบกลับสถานะ: {resp.status}")
            return False
    except Exception as e:
        print(f"[ERROR] ส่งข้อมูลเข้า Google Docs ไม่สำเร็จ: {e}")
        return False


def extract_image_urls(msg: discord.Message) -> list[str]:
    """ดึง URL รูปภาพทั้งหมดจากข้อความ (รองรับทั้งไฟล์แนบและ Embed จาก Webhook)"""
    urls = []

    for att in msg.attachments:
        if att.content_type and att.content_type.startswith("image/"):
            urls.append(att.url)

    for emb in msg.embeds:
        if emb.image and emb.image.url:
            urls.append(emb.image.url)
        elif emb.thumbnail and emb.thumbnail.url:
            urls.append(emb.thumbnail.url)

    return urls


def parse_limit(content: str) -> tuple[int | None, str]:
    """ช่วยแปลงตัวเลขหรือ all หลังคำสั่ง !scan / !rename"""
    parts = content.split()
    limit: int | None = 100
    label = "100 ข้อความล่าสุด"

    if len(parts) > 1:
        if parts[1].lower() == "all":
            limit = None
            label = "ทั้งหมดในห้อง"
        elif parts[1].isdigit():
            limit = int(parts[1])
            label = f"{limit} ข้อความล่าสุด"

    return limit, label


def parse_duration(time_str: str) -> int:
    """แปลงข้อความเวลา เช่น 30s, 5m, 1h30m เป็นจำนวนวินาที"""
    matches = re.findall(r"(\d+)([hms])", time_str.lower())
    if not matches:
        return 0
    total_seconds = 0
    for value, unit in matches:
        val = int(value)
        if unit == "h":
            total_seconds += val * 3600
        elif unit == "m":
            total_seconds += val * 60
        elif unit == "s":
            total_seconds += val
    return total_seconds


async def run_timer_task(channel: discord.abc.Messageable, total_seconds: int, custom_text: str):
    """ส่งข้อความนับถอยหลังตัวใหญ่ และแท็ก @everyone เมื่อหมดเวลา"""
    end_timestamp = int(time.time()) + total_seconds

    header_line = f"# ⏳ <t:{end_timestamp}:R>"
    if custom_text:
        timer_msg = await channel.send(f"{header_line}\n## {custom_text}\nครบเวลาเมื่อ <t:{end_timestamp}:T>")
    else:
        timer_msg = await channel.send(f"{header_line}\nครบเวลาเมื่อ <t:{end_timestamp}:T>")

    await asyncio.sleep(total_seconds)

    try:
        if custom_text:
            await timer_msg.edit(content=f"# ⏰ หมดเวลาแล้ว!\n## {custom_text}")
        else:
            await timer_msg.edit(content="# ⏰ หมดเวลาแล้ว!")
    except discord.HTTPException:
        pass

    alert_text = "@everyone\n# ⏰ หมดเวลาแล้ว!"
    if custom_text:
        alert_text += f"\n## {custom_text}"

    await channel.send(
        alert_text,
        allowed_mentions=discord.AllowedMentions(everyone=True),
    )


# ตั้งค่า Discord Bot
intents = discord.Intents.default()
intents.message_content = True
intents.members = True
client = discord.Client(intents=intents)

renamed_users = set()


async def auto_rename_from_first_image(message: discord.Message):
    """ฟังก์ชันเสริม: สแกนรูปแรกที่ส่งมาใหม่แล้วเปลี่ยนชื่อใน Discord ให้อัตโนมัติ (ทำงานกับทุกคน)"""
    user_id = message.author.id

    if user_id in renamed_users:
        return

    image_urls = extract_image_urls(message)
    if not image_urls:
        return

    first_image_url = image_urls[0]

    async with aiohttp.ClientSession() as session:
        scanned_data = await scan_image_with_gemini(session, first_image_url)
        print(f"[DEBUG] [AUTO] ผลลัพธ์ที่ AI อ่านได้จาก {message.author.display_name}: {scanned_data}")

        if scanned_data and scanned_data.get("name"):
            renamed = await update_discord_nickname(message.guild, message.author, scanned_data["name"])
            if renamed:
                renamed_users.add(user_id)
                print(f"[AUTO-NICK] เปลี่ยนชื่ออัตโนมัติให้ {message.author} -> {scanned_data['name']} สำเร็จ")
        else:
            print(f"[WARN] [AUTO] AI ไม่พบชื่อในรูปนี้ของ {message.author.display_name}")


@client.event
async def on_ready():
    total_rooms = sum(len(g) for g in TRANSLATE_GROUPS.values())
    print("=" * 50)
    print(f"บอทออนไลน์พร้อมใช้งานแล้ว: {client.user}")
    print(f"ยศที่อนุญาตให้ใช้คำสั่ง: {', '.join(ALLOWED_ROLES)} (และ Administrator)")
    print(f"กลุ่มแปลภาษา: {len(TRANSLATE_GROUPS)} กลุ่ม (รวม {total_rooms} ห้อง)")
    print("คำสั่งในห้อง Discord:")
    print("  !scan / !scan 50 / !scan all       -> สแกนเก็บข้อมูลเข้า Google Docs + JSON")
    print("  !rename / !rename 50 / !rename all -> สแกนย้อนหลังเพื่อเปลี่ยนชื่อ (ยึดรูปแรก)")
    print("  !clear 50 / !clear all             -> ลบข้อความในห้องปัจจุบัน")
    print("  !clear #ชื่อห้อง 50 / all           -> ลบข้อความในห้องที่แท็กกำหนด")
    print("  !timer 5m [ข้อความแจ้งเตือน]        -> นับถอยหลังตัวใหญ่ + แท็ก @everyone เมื่อหมดเวลา")
    print("=" * 50)


@client.event
async def on_message(message: discord.Message):
    if message.author == client.user or message.webhook_id is not None:
        return

    # --- 1. คำสั่ง !timer ---
    if message.content.startswith("!timer"):
        if not can_use_bot(message.author):
            await message.channel.send("❌ คุณไม่มีสิทธิ์ใช้คำสั่งนี้")
            return

        parts = message.content.split(maxsplit=2)
        if len(parts) < 2:
            await message.channel.send(
                "วิธีใช้: `!timer <เวลา> [ข้อความแจ้งเตือน]`\nตัวอย่าง: `!timer 5m บอสเกิดแล้ว` หรือ `!timer 1h30m วอร์เริ่ม`"
            )
            return

        total_seconds = parse_duration(parts[1])
        if total_seconds <= 0:
            await message.channel.send(
                "❌ รูปแบบเวลาไม่ถูกต้อง ตัวอย่างที่ใช้ได้: `30s`, `5m`, `1h`, `1h30m`"
            )
            return

        custom_text = parts[2].strip() if len(parts) > 2 else ""

        try:
            await message.delete()
        except discord.Forbidden:
            pass

        asyncio.create_task(run_timer_task(message.channel, total_seconds, custom_text))
        return

    # --- 2. คำสั่ง !clear ---
    if message.content.startswith("!clear"):
        if not can_use_bot(message.author):
            await message.channel.send("❌ คุณไม่มีสิทธิ์ใช้คำสั่งนี้")
            return

        parts = message.content.split()
        target_channel = message.channel
        limit_str = "100"

        if message.channel_mentions:
            target_channel = message.channel_mentions[0]
            if len(parts) > 2:
                limit_str = parts[2]
        elif len(parts) > 1:
            limit_str = parts[1]

        if limit_str.lower() == "all":
            limit = None
            label = "ทั้งหมด"
        elif limit_str.isdigit():
            limit = int(limit_str)
            label = f"{limit} ข้อความล่าสุด"
        else:
            await message.channel.send("วิธีใช้: `!clear 50` | `!clear all` | `!clear #ชื่อห้อง 50` | `!clear #ชื่อห้อง all`")
            return

        if target_channel == message.channel:
            try:
                await message.delete()
            except discord.Forbidden:
                pass

        try:
            deleted = await target_channel.purge(limit=limit)
            msg_done = await message.channel.send(
                f"🗑️ ลบข้อความใน {target_channel.mention} เรียบร้อยแล้ว ({label}: `{len(deleted)}` ข้อความ)"
            )
            await msg_done.delete(delay=5)
        except discord.Forbidden:
            await message.channel.send(f"❌ บอทไม่มีสิทธิ์ลบข้อความใน {target_channel.mention} (กรุณาเปิดสิทธิ์ **Manage Messages** ให้บอท)")
        except Exception as e:
            await message.channel.send(f"⚠️ เกิดข้อผิดพลาดในการลบข้อความ: `{e}`")
        return

    # --- 3. คำสั่ง !rename ---
    if message.content.startswith("!rename"):
        if not can_use_bot(message.author):
            await message.channel.send("❌ คุณไม่มีสิทธิ์ใช้คำสั่งนี้")
            return

        limit, label = parse_limit(message.content)
        status_msg = await message.channel.send(
            f"⏳ กำลังไล่ดึงประวัติย้อนหลัง ({label}) เพื่อเปลี่ยนชื่อใน Discord (ยึดรูปแรกของแต่ละคน)..."
        )

        image_count = 0
        nick_success = 0
        skipped_users = 0

        async with aiohttp.ClientSession() as session:
            async for msg in message.channel.history(limit=limit, oldest_first=True):
                user_id = msg.author.id
                image_urls = extract_image_urls(msg)

                if not image_urls:
                    continue

                if user_id in renamed_users:
                    skipped_users += 1
                    continue

                first_url = image_urls[0]
                image_count += 1
                print(f"[INFO] [RENAME] กำลังสแกนรูปแรกของ {msg.author.display_name}...")

                scanned_data = await scan_image_with_gemini(session, first_url)
                print(f"[DEBUG] ผลลัพธ์ที่ AI อ่านได้: {scanned_data}")

                if scanned_data and scanned_data.get("name"):
                    renamed = await update_discord_nickname(msg.guild, msg.author, scanned_data["name"])
                    if renamed:
                        nick_success += 1
                        renamed_users.add(user_id)
                else:
                    print(f"[WARN] AI ไม่พบชื่อในรูปนี้ของ {msg.author.display_name}")

                await asyncio.sleep(1.5)

        summary = (
            f"✅ **เปลี่ยนชื่อเสร็จสิ้น ({label})!**\n"
            f"- สแกนรูปภาพแรกของสมาชิก: `{image_count}` รูป\n"
            f"- เปลี่ยนชื่อใน Discord สำเร็จ: `{nick_success}` คน\n"
            f"- ข้าม (เคยเปลี่ยนชื่อไปแล้ว): `{skipped_users}` รายการ"
        )
        await status_msg.edit(content=summary)
        return

    # --- 4. คำสั่ง !scan ---
    if message.content.startswith("!scan"):
        if not can_use_bot(message.author):
            await message.channel.send("❌ คุณไม่มีสิทธิ์ใช้คำสั่งนี้")
            return

        limit, label = parse_limit(message.content)
        status_msg = await message.channel.send(
            f"⏳ กำลังไล่ดึงประวัติย้อนหลัง ({label}) และสแกนรูปภาพ..."
        )

        results = []
        image_count = 0
        doc_success = 0

        async with aiohttp.ClientSession() as session:
            async for msg in message.channel.history(limit=limit, oldest_first=True):
                image_urls = extract_image_urls(msg)

                for url in image_urls:
                    image_count += 1
                    sender_name = msg.author.display_name
                    print(f"[INFO] กำลังสแกนรูปที่ {image_count} (ผู้ส่ง: {sender_name})...")

                    scanned_data = await scan_image_with_gemini(session, url)
                    if scanned_data:
                        scanned_data["sender"] = sender_name

                        results.append(scanned_data)
                        ok = await send_to_google_doc(session, scanned_data)
                        if ok:
                            doc_success += 1
                        print(f"[OK] ผลลัพธ์: {scanned_data}")

                    await asyncio.sleep(1.5)

        with open(OUTPUT_JSON_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=4)

        summary = (
            f"✅ **เสร็จสิ้น!**\n"
            f"- พบรูปภาพทั้งหมด: `{image_count}` รูป\n"
            f"- สแกนสำเร็จ: `{len(results)}` รายการ\n"
            f"- ส่งเข้า Google Docs สำเร็จ: `{doc_success}` รายการ"
        )
        await status_msg.edit(content=summary)

        if results:
            await message.channel.send(file=discord.File(OUTPUT_JSON_FILE))
        return

    # --- 5. ระบบแปลภาษาอัตโนมัติข้ามห้อง (รองรับหลายกลุ่ม) ---
    if find_translate_group(message.channel.id) is not None:
        await handle_multi_channel_translate(message)
        return

    # --- 6. ฟังก์ชันเสริม: ทำงานอัตโนมัติเมื่อมีคนส่งรูปใหม่เข้ามา (นอกห้องแปลภาษา) ---
    await auto_rename_from_first_image(message)


# --- เว็บเซิร์ฟเวอร์ขนาดเล็กสำหรับ Render.com + UptimeRobot ---
async def handle_ping(request):
    return web.Response(text="Bot is alive!")


async def start_web_server():
    app = web.Application()
    app.router.add_get("/", handle_ping)
    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.getenv("PORT", 8080))
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    print(f"[WEB] เปิดพอร์ต {port} สำหรับ UptimeRobot เรียบร้อยแล้ว")


async def main():
    await start_web_server()
    async with client:
        await client.start(DISCORD_TOKEN)


if __name__ == "__main__":
    asyncio.run(main())