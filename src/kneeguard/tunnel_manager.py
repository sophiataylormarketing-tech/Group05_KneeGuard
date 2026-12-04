"""
tunnel_manager.py — Managed Cloudflare Quick Tunnel subprocess wrapper for KneeGuard.

Starts `cloudflared tunnel --url http://127.0.0.1:<port>` in the background,
parses the assigned `https://<name>.trycloudflare.com` public URL from log output,
and guarantees clean subprocess termination on server shutdown.
"""

import json
import re
import shutil
import socket
import threading
import subprocess
import time
import urllib.parse
import urllib.request
from typing import Optional, Dict, Any, Callable

TRYCLOUDFLARE_URL_RE = re.compile(r"https://([a-zA-Z0-9-]+)\.trycloudflare\.com")
RESERVED_TRYCLOUDFLARE_SUBDOMAINS = {"api", "www", "update", "status"}


def _extract_public_tunnel_url(line: str) -> Optional[str]:
    """Return a valid `.trycloudflare.com` quick-tunnel URL from a log line, ignoring API/internal hosts."""
    for match in TRYCLOUDFLARE_URL_RE.finditer(line):
        subdomain = match.group(1)
        if subdomain.lower() in RESERVED_TRYCLOUDFLARE_SUBDOMAINS:
            continue
        if "-" not in subdomain:
            continue
        return match.group(0)
    return None


def _doh_has_a_record(hostname: str, timeout_sec: float = 2.0) -> bool:
    """
    Query Cloudflare DNS-over-HTTPS directly so we never trigger negative NXDOMAIN
    caching in the OS stub resolver (127.0.0.53) before the tunnel hostname propagates.
    """
    q = urllib.parse.urlencode({"name": hostname, "type": "A"})
    req = urllib.request.Request(
        f"https://1.1.1.1/dns-query?{q}",
        headers={"Accept": "application/dns-json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
            return payload.get("Status") == 0 and bool(payload.get("Answer"))
    except Exception:
        return False


class CloudflareTunnelManager:
    """Lifecycle manager for an outbound-only `cloudflared` quick tunnel."""

    def __init__(
        self,
        local_port: int = 5000,
        api_key: str = "",
        cloudflared_bin: Optional[str] = None,
        on_url_ready: Optional[Callable[[str], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        max_retries: int = 2,
        verify_dns: Optional[bool] = None,
    ):
        self.local_port = int(local_port)
        self.api_key = str(api_key or "").strip()
        self.cloudflared_bin = cloudflared_bin or shutil.which("cloudflared")
        self.on_url_ready = on_url_ready
        self.on_error = on_error
        self.max_retries = max(0, int(max_retries))
        # Verify DNS propagation by default for real system cloudflared; skip for synthetic test scripts
        self.verify_dns = (cloudflared_bin is None) if verify_dns is None else bool(verify_dns)

        self._proc: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._public_url: Optional[str] = None
        self._error: Optional[str] = None
        self._started_at: Optional[float] = None
        self._running = False
        self._stop_requested = False

    @property
    def is_available(self) -> bool:
        return bool(self.cloudflared_bin)

    def _spawn_process(self) -> Optional[subprocess.Popen]:
        cmd = [
            self.cloudflared_bin,
            "tunnel",
            "--protocol",
            "http2",
            "--no-autoupdate",
            "--url",
            f"http://127.0.0.1:{self.local_port}",
        ]
        try:
            return subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            with self._lock:
                self._error = f"Failed to launch cloudflared: {exc}"
            return None

    def start(self) -> bool:
        """Spawn the `cloudflared` quick tunnel process in the background."""
        if not self.cloudflared_bin:
            with self._lock:
                self._error = "cloudflared binary not found in PATH."
            return False

        with self._lock:
            if self._running and self._proc and self._proc.poll() is None:
                return True
            self._public_url = None
            self._error = None
            self._started_at = time.time()
            self._stop_requested = False

        proc = self._spawn_process()
        if proc is None:
            with self._lock:
                self._running = False
                err_msg = self._error
            if err_msg and self.on_error:
                try:
                    self.on_error(err_msg)
                except Exception:
                    pass
            return False

        with self._lock:
            self._proc = proc
            self._running = True

        self._reader_thread = threading.Thread(
            target=self._consume_output,
            name="kneeguard-cloudflared-reader",
            daemon=True,
        )
        self._reader_thread.start()
        return True

    def _wait_and_publish_url(self, found_url: str) -> None:
        """
        Wait until Cloudflare DNS propagates `found_url` (via DoH so the local OS resolver
        never caches an early NXDOMAIN), warm the OS DNS cache, and then publish the URL.
        """
        if self.verify_dns:
            hostname = urllib.parse.urlparse(found_url).hostname or ""
            if hostname:
                # Brief initial settle while cloudflared registers its edge connector
                time.sleep(1.2)
                deadline = time.time() + 14.0
                dns_live = False
                while time.time() < deadline:
                    with self._lock:
                        if self._stop_requested:
                            return
                    if _doh_has_a_record(hostname):
                        dns_live = True
                        break
                    time.sleep(0.8)

                if dns_live:
                    # Warm OS stub resolver (127.0.0.53) now that positive A record exists
                    try:
                        socket.getaddrinfo(hostname, 443)
                    except OSError:
                        pass

        notify_url = None
        with self._lock:
            if self._stop_requested:
                return
            if self._public_url != found_url:
                self._public_url = found_url
                notify_url = self._build_share_url(found_url)

        if notify_url and self.on_url_ready:
            try:
                self.on_url_ready(notify_url)
            except Exception:
                pass

    def _consume_output(self) -> None:
        """Parse `cloudflared` log lines to extract the `.trycloudflare.com` URL and retry transient failures."""
        attempt = 0
        last_error_line: Optional[str] = None

        while True:
            with self._lock:
                proc = self._proc
                stop_requested = self._stop_requested

            if stop_requested or not proc or not proc.stdout:
                break

            announced_for_attempt = False

            for line in proc.stdout:
                if "failed to request quick Tunnel" in line or "ERR " in line:
                    last_error_line = line.strip()

                found_url = _extract_public_tunnel_url(line)
                if found_url and not announced_for_attempt:
                    announced_for_attempt = True
                    if self.verify_dns:
                        threading.Thread(
                            target=self._wait_and_publish_url,
                            args=(found_url,),
                            name="kneeguard-dns-warmup",
                            daemon=True,
                        ).start()
                    else:
                        self._wait_and_publish_url(found_url)

            rc = proc.wait()
            with self._lock:
                have_url = bool(self._public_url)
                stop_requested = self._stop_requested

            if have_url or stop_requested or attempt >= self.max_retries:
                err_to_notify = None
                with self._lock:
                    self._running = False
                    if not have_url and not stop_requested and not self._error:
                        if last_error_line:
                            self._error = (
                                f"Cloudflare Quick Tunnel failed (exit {rc}): {last_error_line}"
                            )
                        else:
                            self._error = (
                                f"cloudflared exited early (code {rc}). Check internet connection."
                            )
                        err_to_notify = self._error
                if err_to_notify and self.on_error:
                    try:
                        self.on_error(err_to_notify)
                    except Exception:
                        pass
                break

            attempt += 1
            # Brief backoff before respawning, aborting immediately if stop() is called.
            sleep_deadline = time.time() + 2.0
            while time.time() < sleep_deadline:
                with self._lock:
                    if self._stop_requested:
                        self._running = False
                        return
                time.sleep(0.1)

            next_proc = self._spawn_process()
            if next_proc is None:
                with self._lock:
                    self._running = False
                    err_to_notify = self._error
                if err_to_notify and self.on_error:
                    try:
                        self.on_error(err_to_notify)
                    except Exception:
                        pass
                break
            with self._lock:
                self._proc = next_proc

    def _build_share_url(self, base_url: Optional[str]) -> Optional[str]:
        if not base_url:
            return None
        if self.api_key:
            return f"{base_url}/?key={self.api_key}"
        return base_url

    def wait_for_url(self, timeout_sec: float = 8.0) -> Optional[str]:
        """Wait up to `timeout_sec` for Cloudflare to assign the public tunnel URL."""
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            status = self.get_status()
            if status["share_url"]:
                return status["share_url"]
            if status["error"] or not (status["is_starting"] or status["is_active"]):
                break
            time.sleep(0.1)
        return self.get_status()["share_url"]

    def get_status(self) -> Dict[str, Any]:
        """Return thread-safe snapshot of current Cloudflare tunnel status and URLs."""
        with self._lock:
            proc_alive = self._proc is not None and self._proc.poll() is None
            is_active = self._running and proc_alive and bool(self._public_url)
            is_starting = self._running and not self._public_url and not self._error
            pub = self._public_url
            share = self._build_share_url(pub)
            return {
                "installed": bool(self.cloudflared_bin),
                "is_active": is_active,
                "is_starting": is_starting,
                "public_url": pub,
                "share_url": share,
                "api_key_protected": bool(self.api_key),
                "error": self._error,
            }

    def stop(self) -> None:
        """Cleanly terminate the background `cloudflared` process."""
        with self._lock:
            self._stop_requested = True
            proc = self._proc
            self._proc = None
            self._running = False

        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
            except Exception:
                pass
