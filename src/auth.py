# File: src/auth.py
"""
Student Portal Authentication & Persistence Module:
- Primary backend: PostgreSQL ACID transactions (row-level FOR UPDATE locking).
- Safe fallback: Local JSON file (used automatically if PostgreSQL is offline or a custom test filepath is passed).
- Enforces bcrypt 12-round password hashing and 3-attempt / 15-minute lockout.
"""

import datetime
import json
import os
import random
import re
from typing import Dict, List, Any, Optional, Tuple
import bcrypt
from src.database import (
    is_postgres_available,
    get_db_connection,
    record_article_read_and_update_streak,
)

USERS_FILE = "config/users.json"
MAX_LOGIN_ATTEMPTS = 3
LOCKOUT_MINUTES = 15

ALLOWED_EMAIL_DOMAINS = (
    "oriental.ac.in",
    "ac.in",
    "edu.in",
    "edu",
    "gmail.com",
)


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _use_pg(filepath: str) -> bool:
    """Uses PostgreSQL for production default path when PostgreSQL is reachable."""
    return filepath == USERS_FILE and is_postgres_available()


def _load_users_json(filepath: str = USERS_FILE) -> Dict[str, Dict[str, Any]]:
    if not os.path.exists(filepath):
        return {}
    try:
        with open(filepath, "r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_users_json(users: Dict[str, Dict[str, Any]], filepath: str = USERS_FILE) -> None:
    directory = os.path.dirname(filepath)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(users, file, indent=2)


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def is_valid_google_email(email: str) -> bool:
    clean = normalize_email(email)
    if not re.match(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$", clean):
        return False
    domain = clean.split("@", 1)[1]
    return any(
        domain == allowed or domain.endswith(f".{allowed}")
        for allowed in ALLOWED_EMAIL_DOMAINS
    )


def hash_password(plain_password: str) -> str:
    password_bytes = plain_password.encode("utf-8")
    if len(password_bytes) > 72:
        raise ValueError("Password must be 72 bytes or fewer.")
    return bcrypt.hashpw(password_bytes, bcrypt.gensalt(rounds=12)).decode("utf-8")


def verify_password(plain_password: str, stored_hash: str) -> bool:
    if not plain_password or not stored_hash:
        return False
    try:
        password_bytes = plain_password.encode("utf-8")
        if len(password_bytes) > 72:
            return False
        return bcrypt.checkpw(password_bytes, stored_hash.encode("utf-8"))
    except Exception:
        return False


def format_remaining_lockout(seconds_left: int) -> str:
    mins, secs = divmod(max(0, int(seconds_left)), 60)
    return f"{mins}m {secs:02d}s" if mins > 0 else f"{secs}s"


def _fetch_user_bookmarks_pg(cur: Any, user_id: int) -> List[Dict[str, Any]]:
    cur.execute(
        """
        SELECT title, link, source, published, summary
        FROM bookmarks
        WHERE user_id = %s
        ORDER BY saved_at DESC;
        """,
        (user_id,),
    )
    return [dict(r) for r in cur.fetchall()]


def _pg_row_to_session_profile(row: Dict[str, Any], bookmarks: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "identifier": row["email"],
        "full_name": row["full_name"],
        "roll_number": row.get("roll_number", ""),
        "initials": row["initials"],
        "role": row["role"],
        "organization": row["organization"],
        "auth_method": row["auth_method"],
        "current_streak": int(row.get("current_streak") or 0),
        "longest_streak": int(row.get("longest_streak") or 0),
        "bookmarks": bookmarks,
        "storage_backend": "PostgreSQL + pgvector",
    }


def get_lockout_status(email: str, filepath: str = USERS_FILE) -> Dict[str, Any]:
    clean_email = normalize_email(email)
    if _use_pg(filepath):
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, failed_attempts, locked_until
                    FROM users
                    WHERE email = %s
                    FOR UPDATE;
                    """,
                    (clean_email,),
                )
                row = cur.fetchone()
                if not row:
                    return {
                        "exists": False,
                        "is_locked": False,
                        "remaining_seconds": 0,
                        "failed_attempts": 0,
                        "attempts_left": MAX_LOGIN_ATTEMPTS,
                    }
                locked_until = row["locked_until"]
                failed = int(row["failed_attempts"] or 0)
                now = _utc_now()
                if locked_until:
                    if locked_until.tzinfo is None:
                        locked_until = locked_until.replace(tzinfo=datetime.timezone.utc)
                    if now < locked_until:
                        return {
                            "exists": True,
                            "is_locked": True,
                            "remaining_seconds": int((locked_until - now).total_seconds()) + 1,
                            "failed_attempts": failed,
                            "attempts_left": 0,
                        }
                    cur.execute(
                        "UPDATE users SET locked_until = NULL, failed_attempts = 0 WHERE id = %s;",
                        (row["id"],),
                    )
                    failed = 0
                return {
                    "exists": True,
                    "is_locked": False,
                    "remaining_seconds": 0,
                    "failed_attempts": failed,
                    "attempts_left": max(0, MAX_LOGIN_ATTEMPTS - failed),
                }

    # JSON fallback
    users = _load_users_json(filepath)
    user = users.get(clean_email)
    if not user:
        return {
            "exists": False,
            "is_locked": False,
            "remaining_seconds": 0,
            "failed_attempts": 0,
            "attempts_left": MAX_LOGIN_ATTEMPTS,
        }
    locked_until_str = user.get("locked_until")
    failed_attempts = int(user.get("failed_attempts", 0))
    if locked_until_str:
        try:
            locked_dt = datetime.datetime.fromisoformat(locked_until_str)
            if locked_dt.tzinfo is None:
                locked_dt = locked_dt.replace(tzinfo=datetime.timezone.utc)
            now = _utc_now()
            if now < locked_dt:
                return {
                    "exists": True,
                    "is_locked": True,
                    "remaining_seconds": int((locked_dt - now).total_seconds()) + 1,
                    "failed_attempts": failed_attempts,
                    "attempts_left": 0,
                }
        except Exception:
            pass
        user["locked_until"] = None
        user["failed_attempts"] = 0
        users[clean_email] = user
        _save_users_json(users, filepath)
        failed_attempts = 0

    return {
        "exists": True,
        "is_locked": False,
        "remaining_seconds": 0,
        "failed_attempts": failed_attempts,
        "attempts_left": max(0, MAX_LOGIN_ATTEMPTS - failed_attempts),
    }


def register_student_account(
    email: str,
    password: str,
    full_name: str,
    roll_number: str = "",
    filepath: str = USERS_FILE,
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    clean_email = normalize_email(email)
    clean_name = (full_name or "").strip()
    clean_roll = (roll_number or "").strip().upper()

    if not clean_name:
        return False, "Please enter your full name.", None
    if not is_valid_google_email(clean_email):
        return False, "Please enter a valid college Gmail address.", None
    if len(password or "") < 8:
        return False, "Password must be at least 8 characters long.", None
    if len(password.encode("utf-8")) > 72:
        return False, "Password cannot exceed 72 characters.", None

    initials = "".join([w[0] for w in clean_name.split()[:2]]).upper() or "ST"
    pw_hash = hash_password(password)

    if _use_pg(filepath):
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM users WHERE email = %s;", (clean_email,))
                if cur.fetchone():
                    return False, "An account with this college Gmail already exists. Please sign in.", None
                cur.execute(
                    """
                    INSERT INTO users (
                        email, full_name, roll_number, initials, password_hash,
                        current_streak, longest_streak, last_active_date, last_login
                    )
                    VALUES (%s, %s, %s, %s, %s, 1, 1, CURRENT_DATE, NOW())
                    RETURNING *;
                    """,
                    (clean_email, clean_name, clean_roll, initials, pw_hash),
                )
                row = cur.fetchone()
                return True, "Student account created securely in PostgreSQL.", _pg_row_to_session_profile(row, [])

    # JSON fallback
    users = _load_users_json(filepath)
    if clean_email in users and users[clean_email].get("password_hash"):
        return False, "An account with this college Gmail already exists. Please sign in.", None

    profile = {
        "identifier": clean_email,
        "full_name": clean_name,
        "roll_number": clean_roll,
        "initials": initials,
        "role": "Student",
        "organization": "College Student Portal",
        "auth_method": "College Gmail (bcrypt)",
        "password_hash": pw_hash,
        "failed_attempts": 0,
        "locked_until": None,
        "current_streak": 1,
        "longest_streak": 1,
        "bookmarks": users.get(clean_email, {}).get("bookmarks", []),
        "created_at": _utc_now().isoformat(),
    }
    users[clean_email] = profile
    _save_users_json(users, filepath)
    safe = {k: v for k, v in profile.items() if k != "password_hash"}
    safe["storage_backend"] = "Local JSON Fallback"
    return True, "Student account created securely.", safe


def authenticate_student(
    email: str, password: str, filepath: str = USERS_FILE
) -> Dict[str, Any]:
    clean_email = normalize_email(email)
    if not is_valid_google_email(clean_email):
        return {
            "success": False,
            "locked": False,
            "attempts_left": MAX_LOGIN_ATTEMPTS,
            "remaining_seconds": 0,
            "message": "Enter a valid college Gmail address.",
            "user": None,
        }

    if _use_pg(filepath):
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT * FROM users WHERE email = %s FOR UPDATE;",
                    (clean_email,),
                )
                row = cur.fetchone()
                if not row:
                    return {
                        "success": False,
                        "locked": False,
                        "attempts_left": MAX_LOGIN_ATTEMPTS,
                        "remaining_seconds": 0,
                        "message": "No student account found for this email. Switch to 'Register Account' to create one.",
                        "user": None,
                    }

                now = _utc_now()
                locked_until = row["locked_until"]
                if locked_until:
                    if locked_until.tzinfo is None:
                        locked_until = locked_until.replace(tzinfo=datetime.timezone.utc)
                    if now < locked_until:
                        rem = int((locked_until - now).total_seconds()) + 1
                        return {
                            "success": False,
                            "locked": True,
                            "attempts_left": 0,
                            "remaining_seconds": rem,
                            "message": f"Account locked after {MAX_LOGIN_ATTEMPTS} failed attempts. Try again in {format_remaining_lockout(rem)}.",
                            "user": None,
                        }
                    row["failed_attempts"] = 0
                    cur.execute(
                        "UPDATE users SET locked_until = NULL, failed_attempts = 0 WHERE id = %s;",
                        (row["id"],),
                    )

                if verify_password(password, row["password_hash"]):
                    cur.execute(
                        """
                        UPDATE users
                        SET failed_attempts = 0, locked_until = NULL, last_login = NOW()
                        WHERE id = %s
                        RETURNING *;
                        """,
                        (row["id"],),
                    )
                    updated = cur.fetchone()
                    bms = _fetch_user_bookmarks_pg(cur, updated["id"])
                    return {
                        "success": True,
                        "locked": False,
                        "attempts_left": MAX_LOGIN_ATTEMPTS,
                        "remaining_seconds": 0,
                        "message": "Signed in successfully.",
                        "user": _pg_row_to_session_profile(updated, bms),
                    }

                new_attempts = int(row["failed_attempts"] or 0) + 1
                if new_attempts >= MAX_LOGIN_ATTEMPTS:
                    lock_until = now + datetime.timedelta(minutes=LOCKOUT_MINUTES)
                    cur.execute(
                        "UPDATE users SET failed_attempts = %s, locked_until = %s WHERE id = %s;",
                        (new_attempts, lock_until, row["id"]),
                    )
                    return {
                        "success": False,
                        "locked": True,
                        "attempts_left": 0,
                        "remaining_seconds": LOCKOUT_MINUTES * 60,
                        "message": f"Account locked for {LOCKOUT_MINUTES} minutes due to {MAX_LOGIN_ATTEMPTS} wrong password attempts.",
                        "user": None,
                    }

                cur.execute(
                    "UPDATE users SET failed_attempts = %s WHERE id = %s;",
                    (new_attempts, row["id"]),
                )
                tries_left = MAX_LOGIN_ATTEMPTS - new_attempts
                try_word = "try" if tries_left == 1 else "tries"
                return {
                    "success": False,
                    "locked": False,
                    "attempts_left": tries_left,
                    "remaining_seconds": 0,
                    "message": f"Incorrect password. You have {tries_left} {try_word} left before a {LOCKOUT_MINUTES}-minute lockout.",
                    "user": None,
                }

    # JSON fallback
    status = get_lockout_status(clean_email, filepath)
    if status["is_locked"]:
        return {
            "success": False,
            "locked": True,
            "attempts_left": 0,
            "remaining_seconds": status["remaining_seconds"],
            "message": f"Account locked after {MAX_LOGIN_ATTEMPTS} failed attempts. Try again in {format_remaining_lockout(status['remaining_seconds'])}.",
            "user": None,
        }

    users = _load_users_json(filepath)
    user = users.get(clean_email)
    if not user or not user.get("password_hash"):
        return {
            "success": False,
            "locked": False,
            "attempts_left": MAX_LOGIN_ATTEMPTS,
            "remaining_seconds": 0,
            "message": "No student account found for this email. Switch to 'Register Account' to create one.",
            "user": None,
        }

    if verify_password(password, user["password_hash"]):
        user["failed_attempts"] = 0
        user["locked_until"] = None
        user["last_login"] = _utc_now().isoformat()
        users[clean_email] = user
        _save_users_json(users, filepath)
        safe = {k: v for k, v in user.items() if k != "password_hash"}
        safe["storage_backend"] = "Local JSON Fallback"
        return {
            "success": True,
            "locked": False,
            "attempts_left": MAX_LOGIN_ATTEMPTS,
            "remaining_seconds": 0,
            "message": "Signed in successfully.",
            "user": safe,
        }

    new_attempts = int(user.get("failed_attempts", 0)) + 1
    user["failed_attempts"] = new_attempts
    if new_attempts >= MAX_LOGIN_ATTEMPTS:
        user["locked_until"] = (_utc_now() + datetime.timedelta(minutes=LOCKOUT_MINUTES)).isoformat()
        users[clean_email] = user
        _save_users_json(users, filepath)
        return {
            "success": False,
            "locked": True,
            "attempts_left": 0,
            "remaining_seconds": LOCKOUT_MINUTES * 60,
            "message": f"Account locked for {LOCKOUT_MINUTES} minutes due to {MAX_LOGIN_ATTEMPTS} wrong password attempts.",
            "user": None,
        }

    users[clean_email] = user
    _save_users_json(users, filepath)
    tries_left = MAX_LOGIN_ATTEMPTS - new_attempts
    try_word = "try" if tries_left == 1 else "tries"
    return {
        "success": False,
        "locked": False,
        "attempts_left": tries_left,
        "remaining_seconds": 0,
        "message": f"Incorrect password. You have {tries_left} {try_word} left before a {LOCKOUT_MINUTES}-minute lockout.",
        "user": None,
    }


def save_user_profile(
    identifier: str,
    full_name: str,
    role: str = "Student",
    organization: str = "College Student Portal",
    auth_method: str = "College Gmail (bcrypt)",
    filepath: str = USERS_FILE,
) -> Dict[str, Any]:
    clean_id = normalize_email(identifier)
    clean_name = (full_name or "Student").strip()
    initials = "".join([w[0] for w in clean_name.split()[:2]]).upper() or "ST"

    if _use_pg(filepath):
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE users
                    SET full_name = %s, initials = %s, role = %s,
                        organization = %s, auth_method = %s
                    WHERE email = %s
                    RETURNING *;
                    """,
                    (clean_name, initials, role, organization, auth_method, clean_id),
                )
                row = cur.fetchone()
                if row:
                    bms = _fetch_user_bookmarks_pg(cur, row["id"])
                    return _pg_row_to_session_profile(row, bms)

    users = _load_users_json(filepath)
    existing = users.get(clean_id, {})
    updated = {
        **existing,
        "identifier": clean_id,
        "full_name": clean_name,
        "initials": initials,
        "role": role,
        "organization": organization,
        "auth_method": auth_method,
        "bookmarks": existing.get("bookmarks", []),
    }
    users[clean_id] = updated
    _save_users_json(users, filepath)
    safe = {k: v for k, v in updated.items() if k != "password_hash"}
    safe["storage_backend"] = "Local JSON Fallback"
    return safe


def toggle_bookmark(
    identifier: str, article: Dict[str, Any], filepath: str = USERS_FILE
) -> List[Dict[str, Any]]:
    clean_id = normalize_email(identifier)
    link = (article.get("link") or "").strip()

    if _use_pg(filepath):
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id FROM users WHERE email = %s;", (clean_id,))
                row = cur.fetchone()
                if not row:
                    return []
                uid = row["id"]
                cur.execute(
                    "DELETE FROM bookmarks WHERE user_id = %s AND link = %s RETURNING id;",
                    (uid, link),
                )
                if not cur.fetchone():
                    cur.execute(
                        """
                        INSERT INTO bookmarks (user_id, title, link, source, published, summary)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (user_id, link) DO NOTHING;
                        """,
                        (
                            uid,
                            article.get("title", "Untitled"),
                            link,
                            article.get("source", "Publisher"),
                            article.get("published", "Recent"),
                            article.get("summary", ""),
                        ),
                    )
                return _fetch_user_bookmarks_pg(cur, uid)

    users = _load_users_json(filepath)
    user = users.setdefault(
        clean_id,
        {"identifier": clean_id, "full_name": "Student", "initials": "ST", "bookmarks": []},
    )
    bookmarks: List[Dict[str, Any]] = user.get("bookmarks", [])
    existing_idx = next((i for i, b in enumerate(bookmarks) if b.get("link") == link), -1)
    if existing_idx >= 0:
        bookmarks.pop(existing_idx)
    else:
        bookmarks.insert(
            0,
            {
                "title": article.get("title", "Untitled"),
                "link": link,
                "source": article.get("source", "Publisher"),
                "published": article.get("published", "Recent"),
                "summary": article.get("summary", ""),
            },
        )
    user["bookmarks"] = bookmarks
    users[clean_id] = user
    _save_users_json(users, filepath)
    return bookmarks


def track_study_streak(identifier: str, article: Dict[str, Any]) -> Dict[str, int]:
    """Logs an article read in PostgreSQL and returns updated streak stats."""
    if is_postgres_available():
        try:
            return record_article_read_and_update_streak(
                identifier,
                article.get("link", ""),
                article.get("title", "Untitled"),
            )
        except Exception:
            pass
    return {"current_streak": 1, "longest_streak": 1}


def is_valid_facebook_id(fb_id: str) -> bool:
    return bool((fb_id or "").strip() and len(fb_id.strip()) >= 3)


def normalize_phone_number(phone: str) -> str:
    digits = re.sub(r"\D", "", phone or "")
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    return digits


def is_valid_phone_number(phone: str) -> bool:
    normalized = normalize_phone_number(phone)
    return bool(re.fullmatch(r"[6-9]\d{9}", normalized))


def generate_otp() -> str:
    return f"{random.randint(100000, 999999)}"

def get_user_profile(
    identifier: str, filepath: str = USERS_FILE
) -> Optional[Dict[str, Any]]:
    """Fetches a student profile (without password_hash) from PostgreSQL or JSON fallback."""
    clean_id = normalize_email(identifier)
    if _use_pg(filepath):
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM users WHERE email = %s;", (clean_id,))
                row = cur.fetchone()
                if not row:
                    return None
                bms = _fetch_user_bookmarks_pg(cur, row["id"])
                return _pg_row_to_session_profile(row, bms)

    users = _load_users_json(filepath)
    user = users.get(clean_id)
    if not isinstance(user, dict):
        return None
    safe = {k: v for k, v in user.items() if k != "password_hash"}
    safe.setdefault("bookmarks", [])
    return safe


def list_device_google_accounts(filepath: str = USERS_FILE) -> List[Dict[str, Any]]:
    """Lists saved student accounts without exposing password hashes."""
    if _use_pg(filepath):
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT * FROM users ORDER BY last_login DESC NULLS LAST;")
                rows = cur.fetchall()
                return [_pg_row_to_session_profile(r, []) for r in rows]

    users = _load_users_json(filepath)
    return [
        {k: v for k, v in u.items() if k != "password_hash"}
        for u in users.values()
        if isinstance(u, dict) and u.get("identifier")
    ]

    # =============================================================================
# FORGOT PASSWORD — GMAIL OTP RESET (10-MIN EXPIRY, SHA-256 HASHED OTP)
# =============================================================================
import hashlib
import json as _json
import os as _os
import secrets
import smtplib
from datetime import datetime as _dt, timedelta as _td, timezone as _tz
from email.message import EmailMessage
import bcrypt as _bcrypt
from src.database import get_db_connection as _get_db_conn, is_postgres_available as _pg_ready

OTP_EXPIRY_MINUTES = 10
OTP_MAX_ATTEMPTS = 5
_OTP_FALLBACK_FILE = "config/reset_otps.json"


def _hash_otp(email: str, otp: str) -> str:
    return hashlib.sha256(f"{email.strip().lower()}:{otp.strip()}".encode("utf-8")).hexdigest()


def _ensure_otp_table_pg() -> None:
    with _get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS password_reset_otps (
                    email TEXT PRIMARY KEY,
                    otp_hash TEXT NOT NULL,
                    expires_at TIMESTAMPTZ NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                """
            )


def _send_otp_via_gmail(to_email: str, otp_code: str) -> Tuple[bool, str]:
    """Sends a 6-digit OTP via any SMTP provider (Brevo/Mailjet/Gmail) or Local Demo Mode."""
    dev_mode = (_os.getenv("OTP_DEV_MODE") or "").strip().lower() in ("1", "true", "yes")
    if dev_mode:
        print(f"[OTP DEMO MODE] Reset OTP for {to_email}: {otp_code}")
        return (
            True,
            f"Demo Mode OTP for {to_email}: **{otp_code}** (valid for {OTP_EXPIRY_MINUTES} mins).",
        )

    smtp_host = (_os.getenv("SMTP_HOST") or "smtp-relay.brevo.com").strip()
    smtp_port = int((_os.getenv("SMTP_PORT") or "587").strip())
    smtp_user = (_os.getenv("SMTP_USER") or _os.getenv("SMTP_EMAIL") or "").strip()
    smtp_pass = (_os.getenv("SMTP_PASSWORD") or _os.getenv("SMTP_APP_PASSWORD") or "").strip()
    smtp_from = (_os.getenv("SMTP_FROM") or _os.getenv("SMTP_EMAIL") or smtp_user).strip()

    if not smtp_user or not smtp_pass or not smtp_from:
        return (
            False,
            "Email service is not configured. Add Brevo SMTP credentials or set OTP_DEV_MODE=true in .env.",
        )

    msg = EmailMessage()
    msg["Subject"] = f"Your Password Reset OTP: {otp_code}"
    msg["From"] = smtp_from
    msg["To"] = to_email
    msg.set_content(
        f"Hello,\n\n"
        f"Your 6-digit password reset OTP for Personalized News Hub is:\n\n"
        f"    {otp_code}\n\n"
        f"This code expires in {OTP_EXPIRY_MINUTES} minutes. "
        f"If you did not request a password reset, you can safely ignore this email.\n"
    )

    try:
        if smtp_port == 465:
            with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=12) as server:
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        else:
            with smtplib.SMTP(smtp_host, smtp_port, timeout=12) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(smtp_user, smtp_pass)
                server.send_message(msg)
        return True, f"A 6-digit OTP has been sent to {to_email}. Check your Inbox or Spam folder."
    except smtplib.SMTPAuthenticationError:
        return False, "SMTP authentication failed. Double-check SMTP_USER and SMTP_PASSWORD in your .env file."
    except Exception as exc:
        return False, f"Failed to send OTP email: {exc}"


def _account_exists(clean_email: str, filepath: str = USERS_FILE) -> bool:
    if filepath == USERS_FILE and _pg_ready():
        with _get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 FROM users WHERE email = %s;", (clean_email,))
                return cur.fetchone() is not None
    if _os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return clean_email in _json.load(f)
    return False


def request_password_reset_otp(email: str, filepath: str = USERS_FILE) -> Tuple[bool, str]:
    """Generates a 6-digit OTP, stores its hash with a 10-min expiry, and emails it via Gmail."""
    clean_email = (email or "").strip().lower()
    if not clean_email or "@" not in clean_email:
        return False, "Please enter a valid email address."

    if not _account_exists(clean_email, filepath=filepath):
        return False, "No registered account was found with that email address."

    otp_code = f"{secrets.randbelow(1_000_000):06d}"
    otp_hash = _hash_otp(clean_email, otp_code)
    expires_at = _dt.now(_tz.utc) + _td(minutes=OTP_EXPIRY_MINUTES)

    sent, send_msg = _send_otp_via_gmail(clean_email, otp_code)
    if not sent:
        return False, send_msg

    if filepath == USERS_FILE and _pg_ready():
        _ensure_otp_table_pg()
        with _get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO password_reset_otps (email, otp_hash, expires_at, attempts, created_at)
                    VALUES (%s, %s, %s, 0, NOW())
                    ON CONFLICT (email) DO UPDATE SET
                        otp_hash = EXCLUDED.otp_hash,
                        expires_at = EXCLUDED.expires_at,
                        attempts = 0,
                        created_at = NOW();
                    """,
                    (clean_email, otp_hash, expires_at),
                )
    else:
        _os.makedirs(_os.path.dirname(_OTP_FALLBACK_FILE), exist_ok=True)
        store = {}
        if _os.path.exists(_OTP_FALLBACK_FILE):
            with open(_OTP_FALLBACK_FILE, "r", encoding="utf-8") as f:
                store = _json.load(f)
        store[clean_email] = {
            "otp_hash": otp_hash,
            "expires_at": expires_at.isoformat(),
            "attempts": 0,
        }
        with open(_OTP_FALLBACK_FILE, "w", encoding="utf-8") as f:
            _json.dump(store, f, indent=2)

    return True, send_msg


def reset_password_with_otp(
    email: str,
    otp_code: str,
    new_password: str,
    filepath: str = USERS_FILE,
) -> Tuple[bool, str]:
    """Verifies the Gmail OTP, hashes the new password with bcrypt, and clears any lockout."""
    clean_email = (email or "").strip().lower()
    clean_otp = (otp_code or "").strip()

    if not clean_email or "@" not in clean_email:
        return False, "Please enter a valid email address."
    if not clean_otp.isdigit() or len(clean_otp) != 6:
        return False, "Please enter the 6-digit numeric OTP sent to your email."
    if not new_password or len(new_password) < 8:
        return False, "New password must be at least 8 characters long."

    now = _dt.now(_tz.utc)
    expected_hash = _hash_otp(clean_email, clean_otp)
    new_pw_hash = _bcrypt.hashpw(new_password.encode("utf-8"), _bcrypt.gensalt()).decode("utf-8")

    if filepath == USERS_FILE and _pg_ready():
        _ensure_otp_table_pg()
        with _get_db_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT otp_hash, expires_at, attempts FROM password_reset_otps WHERE email = %s FOR UPDATE;",
                    (clean_email,),
                )
                row = cur.fetchone()
                if not row:
                    return False, "No active OTP found. Click 'Send OTP' first."
                if row["expires_at"] < now:
                    cur.execute("DELETE FROM password_reset_otps WHERE email = %s;", (clean_email,))
                    return False, "This OTP has expired. Please request a new OTP."
                if row["attempts"] >= OTP_MAX_ATTEMPTS:
                    cur.execute("DELETE FROM password_reset_otps WHERE email = %s;", (clean_email,))
                    return False, "Too many wrong OTP attempts. Please request a new OTP."
                if not secrets.compare_digest(row["otp_hash"], expected_hash):
                    cur.execute(
                        "UPDATE password_reset_otps SET attempts = attempts + 1 WHERE email = %s;",
                        (clean_email,),
                    )
                    left = OTP_MAX_ATTEMPTS - (row["attempts"] + 1)
                    return False, f"Invalid OTP. {max(0, left)} attempts remaining."

                cur.execute(
                    """
                    UPDATE users
                    SET password_hash = %s, failed_attempts = 0, locked_until = NULL
                    WHERE email = %s;
                    """,
                    (new_pw_hash, clean_email),
                )
                cur.execute("DELETE FROM password_reset_otps WHERE email = %s;", (clean_email,))
        return True, "Password reset successful! You can now sign in with your new password."

    # Local JSON fallback
    if not _os.path.exists(_OTP_FALLBACK_FILE):
        return False, "No active OTP found. Click 'Send OTP' first."
    with open(_OTP_FALLBACK_FILE, "r", encoding="utf-8") as f:
        store = _json.load(f)
    rec = store.get(clean_email)
    if not rec:
        return False, "No active OTP found. Click 'Send OTP' first."
    if datetime.fromisoformat(rec["expires_at"]) < now:
        store.pop(clean_email, None)
        with open(_OTP_FALLBACK_FILE, "w", encoding="utf-8") as f:
            _json.dump(store, f, indent=2)
        return False, "This OTP has expired. Please request a new OTP."
    if rec.get("attempts", 0) >= OTP_MAX_ATTEMPTS:
        store.pop(clean_email, None)
        with open(_OTP_FALLBACK_FILE, "w", encoding="utf-8") as f:
            _json.dump(store, f, indent=2)
        return False, "Too many wrong OTP attempts. Please request a new OTP."
    if not secrets.compare_digest(rec["otp_hash"], expected_hash):
        rec["attempts"] = rec.get("attempts", 0) + 1
        with open(_OTP_FALLBACK_FILE, "w", encoding="utf-8") as f:
            _json.dump(store, f, indent=2)
        return False, f"Invalid OTP. {max(0, OTP_MAX_ATTEMPTS - rec['attempts'])} attempts remaining."

    if _os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            users = _json.load(f)
        if clean_email in users:
            users[clean_email]["password_hash"] = new_pw_hash
            users[clean_email]["failed_attempts"] = 0
            users[clean_email]["locked_until"] = None
            with open(filepath, "w", encoding="utf-8") as f:
                _json.dump(users, f, indent=2)

    store.pop(clean_email, None)
    with open(_OTP_FALLBACK_FILE, "w", encoding="utf-8") as f:
        _json.dump(store, f, indent=2)
    return True, "Password reset successful! You can now sign in with your new password."