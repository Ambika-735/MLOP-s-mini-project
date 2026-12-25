"""Flask web application for SecureDocVerify certificate registration and verification."""
import hmac
import logging
import os
import secrets
from functools import wraps
from logging.handlers import RotatingFileHandler

from flask import (
    Flask,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.security import check_password_hash

import config
import crypto_utils as cu
import database as db
import registry
from ml import inference as cnn_inference


def _configure_logging(app: Flask) -> None:
    level = getattr(logging, config.LOG_LEVEL, logging.INFO)
    app.logger.setLevel(level)
    if app.logger.handlers:
        return

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    app.logger.addHandler(stream_handler)

    try:
        os.makedirs(config.LOG_DIR, exist_ok=True)
        file_handler = RotatingFileHandler(
            os.path.join(config.LOG_DIR, "app.log"),
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        app.logger.addHandler(file_handler)
    except OSError:
        app.logger.warning("Could not initialize file logging under %s", config.LOG_DIR)


def _get_csrf_token() -> str:
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_hex(32)
    return session["_csrf"]


def _verify_csrf() -> None:
    expected = session.get("_csrf", "")
    supplied = request.form.get("_csrf") or request.headers.get("X-CSRF-Token", "")
    if not expected or not supplied or not hmac.compare_digest(expected, supplied):
        abort(400, description="Invalid or missing CSRF token. Please refresh the page and try again.")


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("admin"):
            flash("Please log in as an administrator to continue.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped


def create_app(init_runtime: bool = True) -> Flask:
    app = Flask(__name__)
    secret_key, is_ephemeral = config.get_flask_secret_key()
    app.config.update(
        SECRET_KEY=secret_key,
        MAX_CONTENT_LENGTH=config.MAX_UPLOAD_BYTES + 64 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )

    _configure_logging(app)
    if is_ephemeral:
        app.logger.warning("FLASK_SECRET_KEY not set; using an ephemeral key (sessions reset on restart).")

    if init_runtime:
        db.init_db()
        cu.generate_keys_if_missing()

    @app.context_processor
    def inject_globals():
        return {
            "is_admin": bool(session.get("admin")),
            "institution": config.INSTITUTION_NAME,
            "csrf_token": _get_csrf_token,
        }

    @app.after_request
    def set_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/verify", methods=["GET", "POST"])
    def verify():
        if request.method == "GET":
            prefill = request.args.get("id", "").strip()
            return render_template("verify.html", prefill=prefill)

        _verify_csrf()
        try:
            cert_id = registry.validate_cert_id(request.form.get("cert_id", ""))
            pdf_bytes = registry.validate_pdf(request.files.get("document"))
            result = registry.verify_certificate(cert_id, pdf_bytes, ip_address=request.remote_addr)
        except registry.RegistryError as exc:
            flash(str(exc), "danger")
            return redirect(url_for("verify", id=request.form.get("cert_id", "").strip()))

        return render_template("result.html", r=result)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if session.get("admin"):
            return redirect(url_for("dashboard"))

        if request.method == "GET":
            return render_template("login.html")

        _verify_csrf()
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        conn = db.get_conn()
        try:
            user = conn.execute(
                "SELECT username, password_hash FROM admins WHERE username=?", (username,)
            ).fetchone()
        finally:
            conn.close()

        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Invalid username or password.", "danger")
            return render_template("login.html"), 401

        session.clear()
        session["admin"] = user["username"]
        session.permanent = True
        flash("Welcome back, " + user["username"] + ".", "success")
        return redirect(url_for("dashboard"))

    @app.route("/logout", methods=["POST"])
    def logout():
        _verify_csrf()
        session.clear()
        flash("You have been logged out.", "info")
        return redirect(url_for("index"))

    @app.route("/dashboard")
    @admin_required
    def dashboard():
        return render_template("dashboard.html", s=registry.get_stats())

    @app.route("/register", methods=["GET", "POST"])
    @admin_required
    def register():
        if request.method == "GET":
            return render_template("register.html", form={}, info=None)

        _verify_csrf()
        try:
            pdf_bytes = registry.validate_pdf(request.files.get("document"))
            info = registry.register_certificate(
                request.form.get("cert_id", ""),
                request.form.get("student_name", ""),
                request.form.get("course", ""),
                request.form.get("passing_year", ""),
                pdf_bytes,
            )
        except registry.RegistryError as exc:
            flash(str(exc), "danger")
            return render_template("register.html", form=request.form, info=None), 400

        flash(f"Certificate '{info['cert_id']}' registered successfully.", "success")
        return render_template("register.html", form={}, info=info)

    @app.route("/certificates")
    @admin_required
    def certificates():
        q = request.args.get("q", "").strip()
        conn = db.get_conn()
        try:
            if q:
                like = f"%{q}%"
                rows = conn.execute(
                    """SELECT * FROM certificates
                       WHERE cert_id LIKE ? OR student_name LIKE ? OR course LIKE ?
                       ORDER BY id DESC""",
                    (like, like, like),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM certificates ORDER BY id DESC").fetchall()
            chain = registry.check_chain(conn)
        finally:
            conn.close()
        return render_template("certificates.html", rows=rows, q=q, chain=chain)

    @app.route("/certificates/<cert_id>/download")
    @admin_required
    def download(cert_id: str):
        try:
            cert_id = registry.validate_cert_id(cert_id)
        except registry.RegistryError:
            abort(404, description="Certificate not found.")

        conn = db.get_conn()
        try:
            row = conn.execute("SELECT file_name FROM certificates WHERE cert_id=?", (cert_id,)).fetchone()
        finally:
            conn.close()
        if row is None:
            abort(404, description="Certificate not found.")

        file_path = os.path.join(config.UPLOAD_DIR, row["file_name"])
        if not os.path.isfile(file_path):
            abort(404, description="Stored PDF file is missing.")
        return send_from_directory(config.UPLOAD_DIR, row["file_name"], as_attachment=True)

    @app.route("/admin/revoke/<cert_id>", methods=["POST"])
    @admin_required
    def revoke(cert_id: str):
        _verify_csrf()
        try:
            cert_id = registry.validate_cert_id(cert_id)
            registry.revoke_certificate(cert_id, request.form.get("reason", ""))
            flash(f"Certificate '{cert_id}' has been revoked.", "success")
        except registry.RegistryError as exc:
            flash(str(exc), "danger")
        return redirect(url_for("certificates"))

    @app.route("/public-key")
    def public_key():
        if not os.path.isfile(config.PUBLIC_KEY_PATH):
            abort(404, description="Institution public key is not available yet.")
        return send_file(
            config.PUBLIC_KEY_PATH,
            mimetype="application/x-pem-file",
            as_attachment=True,
            download_name="institution_public_key.pem",
        )

    @app.route("/health")
    def health():
        db_ok = True
        try:
            conn = db.get_conn()
            try:
                conn.execute("SELECT 1").fetchone()
            finally:
                conn.close()
        except Exception as exc:
            app.logger.error("Healthcheck DB error: %s", exc)
            db_ok = False

        cnn_status = cnn_inference.get_model_status()
        payload = {
            "status": "ok" if db_ok else "degraded",
            "database": "ok" if db_ok else "error",
            "public_key_present": os.path.isfile(config.PUBLIC_KEY_PATH),
            "cnn": cnn_status,
        }
        return jsonify(payload), (200 if db_ok else 503)

    @app.errorhandler(400)
    def bad_request(exc):
        return render_template("error.html", code=400, msg=exc.description or "Bad request."), 400

    @app.errorhandler(403)
    def forbidden(exc):
        return render_template("error.html", code=403, msg=exc.description or "Access denied."), 403

    @app.errorhandler(404)
    def not_found(exc):
        return render_template("error.html", code=404, msg=exc.description or "Page not found."), 404

    @app.errorhandler(413)
    def too_large(_exc):
        return render_template("error.html", code=413, msg="Uploaded file exceeds the 5 MB limit."), 413

    @app.errorhandler(500)
    def internal_error(_exc):
        return render_template("error.html", code=500, msg="An unexpected server error occurred."), 500

    return app


app = create_app(init_runtime=os.environ.get("SKIP_APP_INIT", "").lower() not in ("1", "true"))

if __name__ == "__main__":
    app.run(host=config.APP_HOST, port=config.APP_PORT, debug=False)
