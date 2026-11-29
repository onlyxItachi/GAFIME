"""Adaptive process-local entry adapter for ``colab-mcp``.

Wraps ``colab_mcp.main()`` strictly inside the child interpreter without
modifying installed ``site-packages`` or global MCP client configurations:
- Forces ``ColabWebSocketServer`` onto IPv4 loopback ``127.0.0.1`` so dual-stack
  ``localhost`` (IPv6 ``::1`` vs IPv4 ``127.0.0.1``) port mismatches cannot
  drop the browser handshake.
- Shields ``_start_task`` with ``asyncio.shield`` inside
  ``wait_for_proxy_connection`` so a UI approval timeout never cancels one-time
  proxy initialization during delayed browser approval.
- Deduplicates ``webbrowser.open_new`` calls for identical session URLs.
- Supports ``--notebook-path /drive/<FILE_ID>`` (or ``GAFIME_COLAB_NOTEBOOK_PATH`` /
  fallback ``COLAB_MCP_NOTEBOOK_PATH``) and ``--ui-timeout`` (or
  ``GAFIME_COLAB_UI_TIMEOUT`` / ``COLAB_MCP_UI_TIMEOUT``).

Offline verification (standard library only, zero browser/Colab allocation):

    python3 benchmarks/heterogeneous_characterization/colab_mcp_entry.py --self-test
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager, suppress
import os
import sys
import unittest

_MISSING = object()


def normalize_notebook_path(path: str | None) -> str | None:
    """Validate and normalize a relative Colab path such as ``/drive/<id>``."""
    if path is None:
        return None
    cleaned = path.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if (
        lower.startswith(("http://", "https://"))
        or "#" in cleaned
        or any(ch.isspace() for ch in cleaned)
    ):
        raise ValueError(f"Invalid relative Colab notebook path: {path!r}")
    return cleaned if cleaned.startswith("/") else "/" + cleaned


def parse_entry_args(argv):
    """Extract adapter flags while forwarding upstream ``colab-mcp`` arguments."""
    default_nb = (
        os.environ.get("GAFIME_COLAB_NOTEBOOK_PATH")
        or os.environ.get("COLAB_MCP_NOTEBOOK_PATH")
        or None
    )
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--notebook-path", default=default_nb)
    parser.add_argument("--ui-timeout", type=float, default=None)
    opts, remaining = parser.parse_known_args(argv)
    if opts.ui_timeout is None:
        raw_timeout = (
            os.environ.get("GAFIME_COLAB_UI_TIMEOUT")
            or os.environ.get("COLAB_MCP_UI_TIMEOUT")
        )
        if raw_timeout:
            opts.ui_timeout = float(raw_timeout)
    if opts.ui_timeout is not None and opts.ui_timeout <= 0:
        raise ValueError("--ui-timeout must be positive")
    opts.notebook_path = normalize_notebook_path(opts.notebook_path)
    return opts, remaining


async def wait_for_proxy_connection(connection_live, start_task, timeout):
    """Shield one-time proxy initialization from a transient UI wait timeout."""
    with suppress(asyncio.TimeoutError):
        await asyncio.wait_for(
            asyncio.gather(connection_live.wait(), asyncio.shield(start_task)),
            timeout=timeout,
        )


@contextmanager
def connection_workarounds(
    session_module,
    websocket_module,
    *,
    notebook_path: str | None = None,
    ui_timeout: float | None = None,
):
    """Apply process-local Colab MCP workarounds and restore originals on exit."""
    server_class = websocket_module.ColabWebSocketServer
    client_class = session_module.ColabProxyClient
    original_init = server_class.__init__
    original_wait = client_class.await_proxy_connection
    norm_path = normalize_notebook_path(notebook_path)
    if ui_timeout is not None and ui_timeout <= 0:
        raise ValueError("ui_timeout must be positive")

    orig_session_path = getattr(session_module, "SCRATCH_PATH", _MISSING)
    orig_ws_path = getattr(websocket_module, "SCRATCH_PATH", _MISSING)
    orig_timeout = getattr(session_module, "UI_CONNECTION_TIMEOUT", _MISSING)
    browser_mod = getattr(session_module, "webbrowser", None)
    orig_open_new = (
        getattr(browser_mod, "open_new", _MISSING)
        if browser_mod is not None
        else _MISSING
    )
    seen_urls: set[str] = set()

    def ipv4_init(self, host="localhost"):
        original_init(self, host="127.0.0.1")

    async def safe_wait(self):
        await wait_for_proxy_connection(
            self.wss.connection_live,
            self._start_task,
            session_module.UI_CONNECTION_TIMEOUT,
        )

    def dedup_open_new(url, *args, **kwargs):
        if url in seen_urls:
            return True
        seen_urls.add(url)
        return orig_open_new(url, *args, **kwargs)

    server_class.__init__ = ipv4_init
    client_class.await_proxy_connection = safe_wait
    if norm_path is not None:
        session_module.SCRATCH_PATH = norm_path
        websocket_module.SCRATCH_PATH = norm_path
    if ui_timeout is not None:
        session_module.UI_CONNECTION_TIMEOUT = float(ui_timeout)
    if orig_open_new is not _MISSING:
        browser_mod.open_new = dedup_open_new

    try:
        yield
    finally:
        server_class.__init__ = original_init
        client_class.await_proxy_connection = original_wait
        if norm_path is not None:
            for mod, orig in (
                (session_module, orig_session_path),
                (websocket_module, orig_ws_path),
            ):
                if orig is _MISSING:
                    delattr(mod, "SCRATCH_PATH")
                else:
                    mod.SCRATCH_PATH = orig
        if ui_timeout is not None:
            if orig_timeout is _MISSING:
                delattr(session_module, "UI_CONNECTION_TIMEOUT")
            else:
                session_module.UI_CONNECTION_TIMEOUT = orig_timeout
        if orig_open_new is not _MISSING:
            browser_mod.open_new = orig_open_new


class ConnectionSelfTests(unittest.IsolatedAsyncioTestCase):
    async def test_unprotected_wait_cancels_start_task(self):
        connected = asyncio.Event()
        start_task = asyncio.create_task(connected.wait())
        self.addAsyncCleanup(self._stop_task, start_task)
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(
                asyncio.gather(connected.wait(), start_task), timeout=0.01
            )
        self.assertTrue(start_task.cancelled())

    async def test_shielded_wait_preserves_late_approval(self):
        connected = asyncio.Event()
        initialized = asyncio.Event()

        async def init():
            await connected.wait()
            initialized.set()

        start_task = asyncio.create_task(init())
        self.addAsyncCleanup(self._stop_task, start_task)
        await wait_for_proxy_connection(connected, start_task, timeout=0.01)
        self.assertFalse(start_task.cancelled())
        self.assertFalse(start_task.done())
        connected.set()
        await wait_for_proxy_connection(connected, start_task, timeout=1.0)
        self.assertTrue(initialized.is_set())

    async def test_workarounds_restore_state_cleanly(self):
        from types import SimpleNamespace

        opened: list[str] = []

        class Server:
            def __init__(self, host="localhost"):
                self.host = host

        class Client:
            async def await_proxy_connection(self):
                pass

        browser = SimpleNamespace(open_new=lambda url: opened.append(url) or True)
        session = SimpleNamespace(
            ColabProxyClient=Client,
            UI_CONNECTION_TIMEOUT=60.0,
            SCRATCH_PATH="/notebooks/empty.ipynb",
            webbrowser=browser,
        )
        websocket = SimpleNamespace(
            ColabWebSocketServer=Server,
            SCRATCH_PATH="/notebooks/empty.ipynb",
        )
        orig_init = Server.__init__
        orig_wait = Client.await_proxy_connection
        orig_open = browser.open_new

        with connection_workarounds(
            session, websocket, notebook_path="drive/gafime123", ui_timeout=10
        ):
            self.assertEqual(Server().host, "127.0.0.1")
            self.assertEqual(Server(host="::1").host, "127.0.0.1")
            self.assertEqual(session.SCRATCH_PATH, "/drive/gafime123")
            self.assertEqual(websocket.SCRATCH_PATH, "/drive/gafime123")
            self.assertEqual(session.UI_CONNECTION_TIMEOUT, 10.0)
            self.assertTrue(session.webbrowser.open_new("https://example.invalid/nb"))
            self.assertTrue(session.webbrowser.open_new("https://example.invalid/nb"))
            self.assertEqual(len(opened), 1)

        self.assertIs(Server.__init__, orig_init)
        self.assertIs(Client.await_proxy_connection, orig_wait)
        self.assertIs(session.webbrowser.open_new, orig_open)
        self.assertEqual(session.SCRATCH_PATH, "/notebooks/empty.ipynb")
        self.assertEqual(websocket.SCRATCH_PATH, "/notebooks/empty.ipynb")
        self.assertEqual(session.UI_CONNECTION_TIMEOUT, 60.0)

    def test_parse_entry_args_validation(self):
        opts, rem = parse_entry_args(
            ["--notebook-path", "/drive/abc", "--ui-timeout", "15", "--log", "mcp.log"]
        )
        self.assertEqual(opts.notebook_path, "/drive/abc")
        self.assertEqual(opts.ui_timeout, 15.0)
        self.assertEqual(rem, ["--log", "mcp.log"])
        for bad in ("https://colab.research.google.com/drive/x", "drive/a#tok", "drive/a b"):
            with self.assertRaises(ValueError):
                normalize_notebook_path(bad)

    @staticmethod
    async def _stop_task(task):
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if args == ["--self-test"]:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ConnectionSelfTests)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        return 0 if result.wasSuccessful() else 1

    opts, remaining = parse_entry_args(args)
    sys.argv = [sys.argv[0], *remaining]

    import colab_mcp  # type: ignore[import-not-found]
    from colab_mcp import session, websocket_server  # type: ignore[import-not-found]

    with connection_workarounds(
        session,
        websocket_server,
        notebook_path=opts.notebook_path,
        ui_timeout=opts.ui_timeout,
    ):
        colab_mcp.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
