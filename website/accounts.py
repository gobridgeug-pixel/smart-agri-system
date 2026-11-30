from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time


import pandas as pd
import streamlit as st



ROOT = Path(__file__).resolve().parent.parent
DATABASE = ROOT / "data" / "smart_agri.db"
ITERATIONS = 600_000



@contextmanager
def database():
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")


    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()



def initialise():
    with database() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS account_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                display_name TEXT NOT NULL,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                iterations INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );


            CREATE TABLE IF NOT EXISTS account_recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                crop TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id)
                    REFERENCES account_users(id)
                    ON DELETE CASCADE
            );


            CREATE TABLE IF NOT EXISTS login_attempts (
                username TEXT PRIMARY KEY,
                failures INTEGER NOT NULL DEFAULT 0,
                blocked_until REAL NOT NULL DEFAULT 0
            );
            """
        )



def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")



def password_digest(password, salt, iterations):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        iterations,
    ).hex()



def clear_session():
    for key in list(st.session_state.keys()):
        del st.session_state[key]



def logout():
    clear_session()



def set_logged_in(user):
    clear_session()


    st.session_state["account_user"] = {
        "id": int(user["id"]),
        "display_name": user["display_name"],
        "username": user["username"],
    }


    st.session_state["page"] = "Home"
    st.session_state["input_mode"] = "Farmer Mode"



def current_user():
    return st.session_state.get("account_user")



def register(display_name, username, password):
    salt = secrets.token_hex(32)
    digest = password_digest(password, salt, ITERATIONS)


    with database() as connection:
        connection.execute(
            """
            INSERT INTO account_users
            (
                display_name, username, password_hash,
                salt, iterations, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                display_name,
                username,
                digest,
                salt,
                ITERATIONS,
                now_utc(),
            ),
        )



def authenticate(username, password):
    with database() as connection:
        row = connection.execute(
            """
            SELECT *
            FROM account_users
            WHERE username = ?
            """,
            (username,),
        ).fetchone()


    # Perform password hashing even when the username does not exist.
    salt = row["salt"] if row else "00" * 32
    iterations = row["iterations"] if row else ITERATIONS


    attempted = password_digest(password, salt, iterations)


    expected = row["password_hash"] if row else "00" * 32


    if not hmac.compare_digest(attempted, expected):
        return None


    if row is None:
        return None


    return {
        "id": row["id"],
        "display_name": row["display_name"],
        "username": row["username"],
    }



MAX_LOGIN_FAILURES = 5
LOCKOUT_SECONDS = 60



def get_login_block(username):
    with database() as connection:
        row = connection.execute(
            """
            SELECT blocked_until
            FROM login_attempts
            WHERE username = ?
            """,
            (username,),
        ).fetchone()


    if row is None:
        return 0.0


    return float(row["blocked_until"])



def record_login_failure(username):
    now = time.time()


    with database() as connection:
        row = connection.execute(
            """
            SELECT failures, blocked_until
            FROM login_attempts
            WHERE username = ?
            """,
            (username,),
        ).fetchone()


        failures = (row["failures"] if row else 0) + 1
        blocked_until = 0.0


        if failures >= MAX_LOGIN_FAILURES:
            blocked_until = now + LOCKOUT_SECONDS
            failures = 0


        connection.execute(
            """
            INSERT INTO login_attempts (username, failures, blocked_until)
            VALUES (?, ?, ?)
            ON CONFLICT(username) DO UPDATE SET
                failures = excluded.failures,
                blocked_until = excluded.blocked_until
            """,
            (username, failures, blocked_until),
        )



def clear_login_failures(username):
    with database() as connection:
        connection.execute(
            """
            DELETE FROM login_attempts
            WHERE username = ?
            """,
            (username,),
        )



def login_screen():
    _, center, _ = st.columns([1, 1.4, 1])


    with center:
        _render_login_content()



def _render_login_content():
    with st.container(key="page_banner"):
        st.caption("SMART AGRI-INTELLIGENCE / ACCOUNT ACCESS")
        st.title("Welcome to Smart Agri")
        st.write(
            "Log in to explore crop recommendations "
            "and keep your own prediction history."
        )


    st.info(
        "Local research prototype. Use a demonstration name and "
        "a password you do not use elsewhere. Account recovery "
        "and password-reset emails are not available."
    )


    action = st.radio(
        "Account access",
        ["Log in", "Create account"],
        horizontal=True,
        key="account_action",
    )


    if action == "Create account":
        with st.form("registration_form", clear_on_submit=True):
            display_name = st.text_input(
                "Display name",
                max_chars=60,
                help="A nickname is fine. Your full legal name is not required.",
            )
            username = st.text_input(
                "Username",
                max_chars=15,
                help="3-15 letters, numbers, underscores or dots.",
            )
            password = st.text_input(
                "Password",
                type="password",
                max_chars=128,
                help="Use 15-128 characters. Spaces are allowed.",
            )
            confirmation = st.text_input(
                "Confirm password",
                type="password",
                max_chars=128,
            )
            consent = st.checkbox(
                "I understand that this prototype stores my display "
                "name, username and prediction history locally."
            )
            submitted = st.form_submit_button(
                "Create account",
                type="primary",
                use_container_width=True,
            )


        if submitted:
            display_name = display_name.strip()
            username = username.strip().lower()


            if not display_name:
                st.error("Please enter a display name.")
            elif not re.fullmatch(r"[a-z0-9_.]{3,15}", username):
                st.error(
                    "Username must contain 3-15 letters, numbers, "
                    "underscores or dots."
                )
            elif not 15 <= len(password) <= 128:
                st.error("Use a password containing 15-128 characters.")
            elif password != confirmation:
                st.error("The passwords do not match.")
            elif not consent:
                st.error("Please acknowledge the local-storage notice.")
            else:
                try:
                    register(display_name, username, password)
                except sqlite3.IntegrityError:
                    st.error("That username is already taken.")
                except sqlite3.Error:
                    st.error(
                        "The account could not be saved. "
                        "Please try again."
                    )
                else:
                    st.success(
                        "Account created. Select 'Log in' above "
                        "and enter your username and password."
                    )


    else:
        with st.form("account_login_form", clear_on_submit=True):
            username = st.text_input(
                "Username",
                max_chars=15,
            )
            password = st.text_input(
                "Password",
                type="password",
                max_chars=128,
            )
            submitted = st.form_submit_button(
                "Log in",
                type="primary",
                use_container_width=True,
            )


        if submitted:
            username = username.strip().lower()


            if not username or not password:
                st.error("Enter your username and password.")
            else:
                try:
                    blocked_until = get_login_block(username)
                    if time.time() < blocked_until:
                        remaining = int(blocked_until - time.time()) + 1
                        st.warning(
                            f"Please wait {remaining} seconds before trying again."
                        )
                        return


                    user = authenticate(username, password)
                except sqlite3.Error:
                    st.error(
                        "The account database is unavailable. "
                        "Please try again."
                    )
                else:
                    if user is None:
                        try:
                            record_login_failure(username)
                        except sqlite3.Error:
                            pass
                        st.error("Incorrect username or password.")
                    else:
                        try:
                            clear_login_failures(username)
                        except sqlite3.Error:
                            pass
                        set_logged_in(user)
                        st.experimental_rerun()


    st.caption(
        "This system uses simulated data. "
        "Recommendations are not verified agronomic advice."
    )



def require_login():
    try:
        initialise()
    except sqlite3.Error:
        st.error(
            "The account database could not be opened. "
            "Check that the project data folder is writable."
        )
        st.stop()


    if current_user() is None:
        login_screen()
        st.stop()



def account_sidebar():
    user = current_user()


    if user is None:
        st.stop()


    st.caption("SIGNED IN AS")
    st.write(user["display_name"])
    st.caption("@" + user["username"])


    st.button(
        "Log out",
        on_click=logout,
        key="account_logout_button",
    )


    st.divider()



def save_prediction(mode, values, crop):
    user = current_user()


    if user is None:
        raise PermissionError("Please log in before saving predictions.")


    with database() as connection:
        connection.execute(
            """
            INSERT INTO account_recommendations
            (user_id, mode, crop, inputs_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                mode,
                str(crop),
                json.dumps(values, ensure_ascii=False),
                now_utc(),
            ),
        )



def show_history():
    user = current_user()


    if user is None:
        st.stop()


    with st.container(key="page_banner"):
        st.caption("SMART AGRI-INTELLIGENCE / MY RECOMMENDATIONS")
        st.title("Your saved predictions")
        st.write(
            "Only predictions saved under your account "
            "are shown here."
        )


    try:
        with database() as connection:
            rows = connection.execute(
                """
                SELECT mode, crop, inputs_json, created_at
                FROM account_recommendations
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 200
                """,
                (user["id"],),
            ).fetchall()
    except sqlite3.Error:
        st.error("Your saved predictions could not be loaded.")
        return


    if not rows:
        st.info(
            "No saved predictions yet. Open Crop Recommendation "
            "and submit either input form."
        )
        return


    records = []


    for row in rows:
        values = json.loads(row["inputs_json"])


        records.append(
            {
                "Date (UTC)": row["created_at"],
                "Mode": row["mode"],
                "Recommended crop": row["crop"],
                "District": values.get("district"),
                "Season": values.get("season"),
                "Soil type": values.get("soil_type"),
                "pH": values.get("ph"),
                "N": values.get("N"),
                "P": values.get("P"),
                "K": values.get("K"),
                "Rainfall (mm)": values.get("rainfall_mm"),
                "Temperature (°C)": values.get("temperature_c"),
                "Humidity (%)": values.get("humidity"),
                "Drainage score": values.get("drainage_score"),
            }
        )


    st.caption("Showing your latest 200 saved predictions.")
    st.dataframe(pd.DataFrame(records), hide_index=True)


    st.warning(
        "These are saved model outputs, not verified crop suitability "
        "assessments. Farmer Mode uses demonstration assumptions. "
        "Nutrient units and the rainfall period remain unverified."
    )from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time


import pandas as pd
import streamlit as st



ROOT = Path(__file__).resolve().parent.parent
DATABASE = ROOT / "data" / "smart_agri.db"
ITERATIONS = 600_000



@contextmanager
def database():
    DATABASE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE, timeout=15)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")


    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()



def initialise():
    with database() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS account_users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                display_name TEXT NOT NULL,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                iterations INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );


            CREATE TABLE IF NOT EXISTS account_recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                mode TEXT NOT NULL,
                crop TEXT NOT NULL,
                inputs_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id)
                    REFERENCES account_users(id)
                    ON DELETE CASCADE
            );


            CREATE TABLE IF NOT EXISTS login_attempts (
                username TEXT PRIMARY KEY,
                failures INTEGER NOT NULL DEFAULT 0,
                blocked_until REAL NOT NULL DEFAULT 0
            );
            """
        )



def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")



def password_digest(password, salt, iterations):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        iterations,
    ).hex()



def clear_session():
    for key in list(st.session_state.keys()):
        del st.session_state[key]



def logout():
    clear_session()



def set_logged_in(user):
    clear_session()


    st.session_state["account_user"] = {
        "id": int(user["id"]),
        "display_name": user["display_name"],
        "username": user["username"],
    }


    st.session_state["page"] = "Home"
    st.session_state["input_mode"] = "Farmer Mode"



def current_user():
    return st.session_state.get("account_user")



def register(display_name, username, password):
    salt = secrets.token_hex(32)
    digest = password_digest(password, salt, ITERATIONS)


    with database() as connection:
        connection.execute(
            """
            INSERT INTO account_users
            (
                display_name, username, password_hash,
                salt, iterations, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                display_name,
                username,
                digest,
                salt,
                ITERATIONS,
                now_utc(),
            ),
        )



def authenticate(username, password):
    with database() as connection:
        row = connection.execute(
            """
            SELECT *
            FROM account_users
            WHERE username = ?
            """,
            (username,),
        ).fetchone()


    # Perform password hashing even when the username does not exist.
    salt = row["salt"] if row else "00" * 32
    iterations = row["iterations"] if row else ITERATIONS


    attempted = password_digest(password, salt, iterations)


    expected = row["password_hash"] if row else "00" * 32


    if not hmac.compare_digest(attempted, expected):
        return None


    if row is None:
        return None


    return {
        "id": row["id"],
        "display_name": row["display_name"],
        "username": row["username"],
    }



MAX_LOGIN_FAILURES = 5
LOCKOUT_SECONDS = 60



def get_login_block(username):
    with database() as connection:
        row = connection.execute(
            """
            SELECT blocked_until
            FROM login_attempts
            WHERE username = ?
            """,
            (username,),
        ).fetchone()


    if row is None:
        return 0.0


    return float(row["blocked_until"])



def record_login_failure(username):
    now = time.time()


    with database() as connection:
        row = connection.execute(
            """
            SELECT failures, blocked_until
            FROM login_attempts
            WHERE username = ?
            """,
            (username,),
        ).fetchone()


        failures = (row["failures"] if row else 0) + 1
        blocked_until = 0.0


        if failures >= MAX_LOGIN_FAILURES:
            blocked_until = now + LOCKOUT_SECONDS
            failures = 0


        connection.execute(
            """
            INSERT INTO login_attempts (username, failures, blocked_until)
            VALUES (?, ?, ?)
            ON CONFLICT(username) DO UPDATE SET
                failures = excluded.failures,
                blocked_until = excluded.blocked_until
            """,
            (username, failures, blocked_until),
        )



def clear_login_failures(username):
    with database() as connection:
        connection.execute(
            """
            DELETE FROM login_attempts
            WHERE username = ?
            """,
            (username,),
        )



def login_screen():
    _, center, _ = st.columns([1, 1.4, 1])


    with center:
        _render_login_content()



def _render_login_content():
    with st.container(key="page_banner"):
        st.caption("SMART AGRI-INTELLIGENCE / ACCOUNT ACCESS")
        st.title("Welcome to Smart Agri")
        st.write(
            "Log in to explore crop recommendations "
            "and keep your own prediction history."
        )


    st.info(
        "Local research prototype. Use a demonstration name and "
        "a password you do not use elsewhere. Account recovery "
        "and password-reset emails are not available."
    )


    action = st.radio(
        "Account access",
        ["Log in", "Create account"],
        horizontal=True,
        key="account_action",
    )


    if action == "Create account":
        with st.form("registration_form", clear_on_submit=True):
            display_name = st.text_input(
                "Display name",
                max_chars=60,
                help="A nickname is fine. Your full legal name is not required.",
            )
            username = st.text_input(
                "Username",
                max_chars=15,
                help="3-15 letters, numbers, underscores or dots.",
            )
            password = st.text_input(
                "Password",
                type="password",
                max_chars=128,
                help="Use 15-128 characters. Spaces are allowed.",
            )
            confirmation = st.text_input(
                "Confirm password",
                type="password",
                max_chars=128,
            )
            consent = st.checkbox(
                "I understand that this prototype stores my display "
                "name, username and prediction history locally."
            )
            submitted = st.form_submit_button(
                "Create account",
                type="primary",
                use_container_width=True,
            )


        if submitted:
            display_name = display_name.strip()
            username = username.strip().lower()


            if not display_name:
                st.error("Please enter a display name.")
            elif not re.fullmatch(r"[a-z0-9_.]{3,15}", username):
                st.error(
                    "Username must contain 3-15 letters, numbers, "
                    "underscores or dots."
                )
            elif not 15 <= len(password) <= 128:
                st.error("Use a password containing 15-128 characters.")
            elif password != confirmation:
                st.error("The passwords do not match.")
            elif not consent:
                st.error("Please acknowledge the local-storage notice.")
            else:
                try:
                    register(display_name, username, password)
                except sqlite3.IntegrityError:
                    st.error("That username is already taken.")
                except sqlite3.Error:
                    st.error(
                        "The account could not be saved. "
                        "Please try again."
                    )
                else:
                    st.success(
                        "Account created. Select 'Log in' above "
                        "and enter your username and password."
                    )


    else:
        with st.form("account_login_form", clear_on_submit=True):
            username = st.text_input(
                "Username",
                max_chars=15,
            )
            password = st.text_input(
                "Password",
                type="password",
                max_chars=128,
            )
            submitted = st.form_submit_button(
                "Log in",
                type="primary",
                use_container_width=True,
            )


        if submitted:
            username = username.strip().lower()


            if not username or not password:
                st.error("Enter your username and password.")
            else:
                try:
                    blocked_until = get_login_block(username)
                    if time.time() < blocked_until:
                        remaining = int(blocked_until - time.time()) + 1
                        st.warning(
                            f"Please wait {remaining} seconds before trying again."
                        )
                        return


                    user = authenticate(username, password)
                except sqlite3.Error:
                    st.error(
                        "The account database is unavailable. "
                        "Please try again."
                    )
                else:
                    if user is None:
                        try:
                            record_login_failure(username)
                        except sqlite3.Error:
                            pass
                        st.error("Incorrect username or password.")
                    else:
                        try:
                            clear_login_failures(username)
                        except sqlite3.Error:
                            pass
                        set_logged_in(user)
                        st.rerun()


    st.caption(
        "This system uses simulated data. "
        "Recommendations are not verified agronomic advice."
    )



def require_login():
    try:
        initialise()
    except sqlite3.Error:
        st.error(
            "The account database could not be opened. "
            "Check that the project data folder is writable."
        )
        st.stop()


    if current_user() is None:
        login_screen()
        st.stop()



def account_sidebar():
    user = current_user()


    if user is None:
        st.stop()


    st.caption("SIGNED IN AS")
    st.write(user["display_name"])
    st.caption("@" + user["username"])


    st.button(
        "Log out",
        on_click=logout,
        key="account_logout_button",
    )


    st.divider()



def save_prediction(mode, values, crop):
    user = current_user()


    if user is None:
        raise PermissionError("Please log in before saving predictions.")


    with database() as connection:
        connection.execute(
            """
            INSERT INTO account_recommendations
            (user_id, mode, crop, inputs_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                user["id"],
                mode,
                str(crop),
                json.dumps(values, ensure_ascii=False),
                now_utc(),
            ),
        )



def show_history():
    user = current_user()


    if user is None:
        st.stop()


    with st.container(key="page_banner"):
        st.caption("SMART AGRI-INTELLIGENCE / MY RECOMMENDATIONS")
        st.title("Your saved predictions")
        st.write(
            "Only predictions saved under your account "
            "are shown here."
        )


    try:
        with database() as connection:
            rows = connection.execute(
                """
                SELECT mode, crop, inputs_json, created_at
                FROM account_recommendations
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT 200
                """,
                (user["id"],),
            ).fetchall()
    except sqlite3.Error:
        st.error("Your saved predictions could not be loaded.")
        return


    if not rows:
        st.info(
            "No saved predictions yet. Open Crop Recommendation "
            "and submit either input form."
        )
        return


    records = []


    for row in rows:
        values = json.loads(row["inputs_json"])


        records.append(
            {
                "Date (UTC)": row["created_at"],
                "Mode": row["mode"],
                "Recommended crop": row["crop"],
                "District": values.get("district"),
                "Season": values.get("season"),
                "Soil type": values.get("soil_type"),
                "pH": values.get("ph"),
                "N": values.get("N"),
                "P": values.get("P"),
                "K": values.get("K"),
                "Rainfall (mm)": values.get("rainfall_mm"),
                "Temperature (°C)": values.get("temperature_c"),
                "Humidity (%)": values.get("humidity"),
                "Drainage score": values.get("drainage_score"),
            }
        )


    st.caption("Showing your latest 200 saved predictions.")
    st.dataframe(pd.DataFrame(records), hide_index=True)


    st.warning(
        "These are saved model outputs, not verified crop suitability "
        "assessments. Farmer Mode uses demonstration assumptions. "
        "Nutrient units and the rainfall period remain unverified."
    )