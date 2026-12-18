"""Browser keyboard shortcuts for the Viser viewer.

Viser forwards no keyboard events to Python. This adds one GUI button per key and
sends the page a script that clicks the matching button on a key press, so the
keys reach Python through the button callbacks. The buttons work by mouse too.

The script listens in the capture phase and swallows the keys it handles, which
takes W/A/S/D/Q/E away from Viser's keyboard camera controls; the mouse still
moves the camera. Keys typed into GUI text fields are left alone.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

import viser
from viser import _messages

# Prefix that keeps the button labels unique on the page.
_LABEL_PREFIX = "Key "


def _label(name: str) -> str:
  return f"{_LABEL_PREFIX}{name}"


def _script(browser_keys: dict[str, str]) -> str:
  key_to_label = json.dumps(browser_keys)
  return f"""
(() => {{
  if (window.__mjlabKeyboard) {{ window.__mjlabKeyboard.map = {key_to_label}; return; }}
  const state = {{ map: {key_to_label}, queue: [], draining: false }};
  window.__mjlabKeyboard = state;
  // Viser throttles GUI messages to one per 50 ms and drops the rest, so presses
  // are clicked one at a time, at least 80 ms apart.
  const drain = () => {{
    const label = state.queue.shift();
    if (label === undefined) {{ state.draining = false; return; }}
    state.draining = true;
    const button = Array.from(document.querySelectorAll("button"))
      .find((b) => b.textContent.trim() === label);
    if (button) button.click();
    else console.warn(`mjlab keyboard: no button "${{label}}" on the page`);
    setTimeout(drain, 80);
  }};
  window.addEventListener("keydown", (e) => {{
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target;
    if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" ||
              t.isContentEditable)) return;
    const label = state.map[e.key.toLowerCase()];
    if (!label) return;
    // Swallow the key even if its button is not on the page (e.g. a collapsed
    // folder), so that it never moves the camera.
    e.preventDefault();
    e.stopImmediatePropagation();
    // A held key repeats: one command step per press.
    if (e.repeat) return;
    state.queue.push(label);
    if (!state.draining) drain();
  }}, true);
  // Keep the swallowed keys from reaching the camera on release as well.
  window.addEventListener("keyup", (e) => {{
    if (state.map[e.key.toLowerCase()]) e.stopImmediatePropagation();
  }}, true);
}})();
"""


def add_keyboard_controls(
  server: viser.ViserServer,
  keys: Sequence[tuple[str, str, int, str]],
  on_key: Callable[[int], object],
  folder: str = "Keyboard",
  help_markdown: str | None = None,
) -> None:
  """Add browser keyboard shortcuts that call ``on_key(code)``.

  Args:
    server: The Viser server of the viewer.
    keys: ``(browser_key, name, code, hint)`` per key: ``browser_key`` is the
      lowercase ``KeyboardEvent.key`` (``" "`` for space), ``name`` labels its
      button, ``code`` is passed to ``on_key`` and ``hint`` is the button tooltip.
    on_key: Called from Viser's GUI thread for each press.
    folder: GUI folder holding the buttons.
    help_markdown: Optional text shown above the buttons.
  """
  browser_keys: dict[str, str] = {}
  with server.gui.add_folder(folder):
    if help_markdown:
      server.gui.add_markdown(help_markdown)
    for browser_key, name, code, hint in keys:
      label = _label(name)
      browser_keys[browser_key] = label
      button = server.gui.add_button(label, hint=hint)

      def _on_click(_event, _code: int = code) -> None:
        on_key(_code)

      button.on_click(_on_click)

  source = _script(browser_keys)

  @server.on_client_connect
  def _(client: viser.ClientHandle) -> None:
    client._websock_connection.queue_message(  # noqa: SLF001
      _messages.RunJavascriptMessage(source=source)
    )
