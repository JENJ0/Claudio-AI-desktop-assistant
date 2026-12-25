import logging
from datetime import datetime
from pathlib import Path

import pytest
import win32gui

from claudio.router import actions
from claudio.router.actions import (
    KNOWN_FOLDERS,
    NO_WINDOW,
    WM_CLOSE,
    ActionContext,
    ActionRunner,
    Target,
    _close_handle,
    _press_key,
    say_date,
    say_time,
)
from claudio.router.matcher import Command, CommandMatcher, Match
from claudio.system import SystemControl

VK_F24 = 0x87


class Recorder:
    def __init__(self, folder: Path | None = None) -> None:
        self.ran: list[list[str]] = []
        self.opened: list[str] = []
        self.keys: list[int] = []
        self.closed: list[int] = []
        self.front: Target | None = Target(7, "*Appunti - Blocco note")
        self.folder = folder

    def close(self, handle: int) -> bool:
        self.closed.append(handle)
        return True

    def ctx(self) -> ActionContext:
        return ActionContext(
            run=self.ran.append,
            open_path=self.opened.append,
            press_key=self.keys.append,
            front_window=lambda: self.front,
            close_window=self.close,
            now=lambda: datetime(2026, 10, 18, 14, 5),
            folder_lookup=lambda _id: self.folder,
            home=Path("/home/utente"),
        )


@pytest.fixture
def rec() -> Recorder:
    return Recorder()


def run(matcher: CommandMatcher, rec: Recorder, text: str) -> str:
    match = matcher.match(text)
    assert match is not None
    return ActionRunner(rec.ctx()).execute(match)


def test_open_chrome(matcher, rec) -> None:
    assert run(matcher, rec, "apri chrome") == "Apro Chrome."
    assert rec.ran == [["cmd", "/c", "start", "", "chrome"]]


@pytest.mark.parametrize(
    ("text", "exe"),
    [
        ("apri il blocco note", "notepad.exe"),
        ("apri la calcolatrice", "calc.exe"),
        ("apri esplora file", "explorer.exe"),
    ],
)
def test_open_programs(matcher, rec, text, exe) -> None:
    run(matcher, rec, text)
    assert rec.ran == [[exe]]


def test_known_folder_is_preferred() -> None:
    rec = Recorder(folder=Path("D:/OneDrive/Documenti"))
    matcher = CommandMatcher(
        [Command("d", ("apri documenti",), "open_folder", {"folder": "documents"}, "Ok.")]
    )
    run(matcher, rec, "apri documenti")
    assert rec.opened == [str(Path("D:/OneDrive/Documenti"))]


def test_folder_fallback_to_home(matcher, rec) -> None:
    run(matcher, rec, "apri la cartella download")
    assert rec.opened == [str(Path("/home/utente") / "Downloads")]


def test_volume_default_steps_and_number(matcher, rec) -> None:
    run(matcher, rec, "alza il volume")
    assert rec.keys == [0xAF] * 5
    rec.keys.clear()
    run(matcher, rec, "abbassa il volume di 3")
    assert rec.keys == [0xAE] * 3


def test_volume_steps_are_capped(matcher, rec) -> None:
    run(matcher, rec, "alza il volume di 500")
    assert len(rec.keys) == 50


def test_mute_presses_once_and_stays_silent(matcher, rec) -> None:
    assert run(matcher, rec, "muto") == ""
    assert rec.keys == [0xAD]


def test_time_and_date(matcher, rec) -> None:
    assert run(matcher, rec, "che ore sono") == "Sono le 14 e 5."
    assert run(matcher, rec, "che giorno è oggi") == "Oggi è domenica 18 ottobre 2026."


@pytest.mark.parametrize(
    ("h", "m", "text"),
    [(0, 0, "È mezzanotte in punto."), (1, 30, "È l'una e 30."), (13, 0, "Sono le 13 in punto.")],
)
def test_say_time(h, m, text) -> None:
    assert say_time(datetime(2026, 1, 1, h, m)) == text


def test_say_date_first_of_month() -> None:
    assert say_date(datetime(2026, 11, 1)) == "Oggi è domenica primo novembre 2026."


def test_unknown_action_raises(rec) -> None:
    match = Match(Command("x", ("x",), "explode"), 100)
    with pytest.raises(ValueError, match="explode"):
        ActionRunner(rec.ctx()).execute(match)


def test_system_commands_change_state_once(matcher, rec) -> None:
    system = SystemControl()
    runner = ActionRunner(rec.ctx(), system)

    def say(text: str) -> str:
        match = matcher.match(text)
        assert match is not None
        return runner.execute(match)

    assert say("spegniti").startswith("Mi spengo") and system.off and not system.stopping
    assert say("spegniti") == "Sono già spento."
    assert say("accenditi") == "Eccomi, sono acceso." and not system.off
    assert say("accenditi") == "Sono già acceso."
    assert say("chiuditi") == "A presto." and system.stopping
    assert rec.ran == [] and rec.keys == []  # nothing touches the PC


def test_unknown_system_command_raises() -> None:
    with pytest.raises(ValueError, match="reboot"):
        SystemControl().apply("reboot")


def test_tell_spend_without_and_with_a_counter(matcher, rec) -> None:
    from claudio.config import PROJECT_ROOT
    from claudio.cost.ledger import SpendLedger
    from claudio.cost.pricing import Usage, load_pricing
    from claudio.cost.tracker import CostTracker

    match = matcher.match("quanto ho speso oggi")
    assert match is not None and match.command.id == "tell_spend"
    assert ActionRunner(rec.ctx()).execute(match) == "Oggi non hai speso nulla."

    tracker = CostTracker(
        load_pricing(PROJECT_ROOT / "config" / "pricing.toml"),
        SpendLedger(":memory:"),
        1.0,
        now=lambda: datetime(2026, 10, 18, 14, 5),
    )
    tracker.record("claude-haiku-5-5", Usage(output_tokens=500_000))  # $0.25
    runner = ActionRunner(rec.ctx(), tracker=tracker)
    assert runner.execute(match) == "Oggi hai speso 0,25 dollari, il 25 per cento del budget."


class FakeChat:
    holds_command = hides_command = False

    def __init__(self, open_now: bool = False) -> None:
        self.open_now, self.in_sight = open_now, True
        self.calls: list[str] = []

    @property
    def is_open(self) -> bool:
        return self.open_now

    def open(self) -> bool:
        self.calls.append("open")
        changed, self.open_now = not self.open_now, True
        return changed

    def close(self) -> bool:
        self.calls.append("close")
        changed, self.open_now = self.open_now, False
        return changed


def test_chat_opens_once_and_closes(matcher, rec) -> None:
    chat = FakeChat()
    runner = ActionRunner(rec.ctx(), chat=chat)  # type: ignore[arg-type]

    def say(text: str) -> str:
        match = matcher.match(text)
        assert match is not None
        return runner.execute(match)

    assert say("apri la chat") == "Apro la chat."
    assert say("fammi scrivere") == "La chat è già aperta."
    assert say("chiudi la chat") == "Chiudo la chat."
    assert say("chiudi la chat") == "La chat è già chiusa."
    assert chat.calls == ["open", "open", "close", "close"]


@pytest.mark.parametrize(
    "phrase", ["apri la barra", "espandi", "espandi la barra", "espandi la chat"]
)
def test_the_wide_bar_opens_by_voice(matcher, rec, phrase: str) -> None:
    chat, presence = FakeChat(), FakePresence()
    match = matcher.match(phrase)
    runner = ActionRunner(rec.ctx(), chat=chat, presence=presence)  # type: ignore[arg-type]
    assert (runner.execute(match), chat.open_now) == ("Ecco la chat.", True)


def test_chiudi_la_barra_closes_the_conversation_and_not_the_bar(matcher, rec) -> None:
    """22/12: only Claude knew these words, 2.8 s later, and took the whole bar away."""
    chat, presence = FakeChat(open_now=True), FakePresence("big")
    runner = ActionRunner(rec.ctx(), chat=chat, presence=presence)  # type: ignore[arg-type]
    match = matcher.match("chiudi la barra")
    assert runner.execute(match) == ""  # it is seen: nothing to say
    assert (chat.open_now, presence.sent) == (False, [])
    assert runner.execute(match) == "La chat è già chiusa."


@pytest.mark.parametrize("fallen", [True, False])
def test_without_the_bar_there_is_nothing_to_widen(matcher, rec, fallen: bool) -> None:
    """[presence] enabled = false, or fallen too often: only "apri la chat" opens the window."""
    chat, presence = FakeChat(), FakePresence() if fallen else None
    if presence:
        presence.given_up = True
    runner = ActionRunner(rec.ctx(), chat=chat, presence=presence)  # type: ignore[arg-type]
    assert runner.execute(matcher.match("espandi")) == "Qui non si può."
    assert not chat.open_now
    assert runner.execute(matcher.match("apri la chat")) == "Apro la chat."
    assert chat.open_now


def test_chiudi_alone_never_closes_claudio(matcher, rec) -> None:
    chat, system = FakeChat(open_now=True), SystemControl()
    runner = ActionRunner(rec.ctx(), system=system, chat=chat)  # type: ignore[arg-type]
    match = matcher.match("chiudi")
    assert runner.execute(match) == ""  # it is seen: nothing to say
    assert not chat.open_now
    assert runner.execute(match) == "Cosa devo chiudere?"
    assert ActionRunner(rec.ctx(), system=system).execute(match) == "Cosa devo chiudere?"
    assert not system.stopping


@pytest.mark.parametrize("phrase", ["chiudi chrome", "chiudi tutto", "chiudi la"])
def test_chiudi_something_is_not_chiudi(matcher, phrase: str) -> None:
    match = matcher.match(phrase)
    assert match is None or match.command.id != "close_panel"


def test_chiuditi_closes_the_panel_first_and_claudio_second(matcher, rec, caplog) -> None:
    caplog.set_level(logging.INFO, "claudio.router.actions")
    chat, system = FakeChat(open_now=True), SystemControl()
    runner = ActionRunner(rec.ctx(), system=system, chat=chat)  # type: ignore[arg-type]
    match = matcher.match("chiuditi")
    assert runner.execute(match) == ""
    assert (chat.open_now, system.stopping) == (False, False)
    assert "chiudo solo la conversazione" in caplog.text  # the log said "shutdown" alone
    assert runner.execute(match) == "A presto."
    assert system.stopping


def test_chiuditi_says_so_when_what_it_closes_was_behind_a_window(matcher, rec) -> None:
    """In silence it looked as if he had not heard (the user's choice, 22/12)."""
    chat, system = FakeChat(open_now=True), SystemControl()
    chat.in_sight = False
    runner = ActionRunner(rec.ctx(), system=system, chat=chat)  # type: ignore[arg-type]
    assert runner.execute(matcher.match("chiuditi")) == "Ho chiuso la chat."
    assert (chat.open_now, system.stopping) == (False, False)


@pytest.mark.parametrize("phrase", ["spegniti", "accenditi"])
def test_only_chiuditi_is_about_the_panel(matcher, rec, phrase: str) -> None:
    chat = FakeChat(open_now=True)
    ActionRunner(rec.ctx(), chat=chat).execute(matcher.match(phrase))  # type: ignore[arg-type]
    assert chat.open_now


class FakePresence:
    def __init__(self, size: str = "normal") -> None:
        self.size, self.given_up = size, False
        self.sent: list[dict[str, object]] = []

    def send(self, **message: object) -> None:
        self.sent.append(message)


@pytest.mark.parametrize(
    ("phrase", "message"),
    [
        ("barra", {"do": "size", "size": "normal"}),
        ("togli la barra", {"do": "size", "size": "hidden"}),
        ("rimpicciolisci la barra", {"do": "size", "step": -1}),
        ("ingrandisci la barra", {"do": "size", "step": 1}),
    ],
)
def test_bar_by_voice(matcher, rec, phrase: str, message: dict[str, object]) -> None:
    presence = FakePresence("small")
    match = matcher.match(phrase)
    assert match is not None
    said = ActionRunner(rec.ctx(), presence=presence).execute(match)  # type: ignore[arg-type]
    assert said == match.command.reply != ""
    assert presence.sent == [message]


@pytest.mark.parametrize(
    ("phrase", "size"),
    [
        ("togli la barra", "hidden"),
        ("rimpicciolisci la barra", "hidden"),
        ("ingrandisci la barra", "big"),
    ],
)
def test_bar_that_cannot_change_says_so(matcher, rec, phrase: str, size: str) -> None:
    presence = FakePresence(size)
    match = matcher.match(phrase)
    said = ActionRunner(rec.ctx(), presence=presence).execute(match)  # type: ignore[arg-type]
    assert said == match.command.params["already"] != ""
    assert presence.sent == []


def test_bigger_with_the_conversation_behind_a_window_brings_it_back(matcher, rec) -> None:
    """What he sees is the usual bar: «già alla grandezza massima» was false."""
    presence, chat = FakePresence("big"), FakeChat(open_now=True)
    chat.in_sight = False
    match = matcher.match("ingrandisci la barra")
    runner = ActionRunner(rec.ctx(), chat=chat, presence=presence)  # type: ignore[arg-type]
    assert runner.execute(match) == match.command.reply
    assert presence.sent == [{"do": "size", "step": 1}]
    chat.in_sight = True
    assert runner.execute(match) == match.command.params["already"]
    presence.size, chat.in_sight, away = "hidden", False, matcher.match("togli la barra")
    assert runner.execute(away) == away.command.params["already"]


def test_bar_asked_for_again_is_sent_again(matcher, rec) -> None:
    """Over a game it is not there even if its size is "normal": "barra" calls it back."""
    presence = FakePresence("normal")
    match = matcher.match("barra")
    ActionRunner(rec.ctx(), presence=presence).execute(match)  # type: ignore[arg-type]
    assert presence.sent == [{"do": "size", "size": "normal"}]


def test_bar_without_the_graphics_says_so(matcher, rec) -> None:
    match = matcher.match("barra")
    fallen = FakePresence()
    fallen.given_up = True
    for presence in (None, fallen):
        said = ActionRunner(rec.ctx(), presence=presence).execute(match)  # type: ignore[arg-type]
        assert said == "Qui non si può."


def test_chat_without_launcher_says_so(matcher, rec) -> None:
    match = matcher.match("apri la chat")
    assert match is not None
    assert ActionRunner(rec.ctx()).execute(match) == "Qui la chat non si può aprire."


def test_no_test_can_press_a_real_key() -> None:
    with pytest.raises(AssertionError, match="real key"):
        _press_key(VK_F24)  # no effect on any window, should this guard ever go


def test_no_test_can_close_a_real_window(monkeypatch: pytest.MonkeyPatch) -> None:
    import win32gui

    monkeypatch.setattr(win32gui, "IsWindow", lambda handle: True)
    with pytest.raises(AssertionError, match="real window"):
        _close_handle(0)  # handle 0 is no window: the guard must stop it first


@pytest.mark.parametrize(
    ("field", "arg"),
    [("run", ["x"]), ("open_path", "x"), ("press_key", 1), ("close_window", 7)],
)
def test_default_context_refuses_every_real_action(field: str, arg: object) -> None:
    with pytest.raises(RuntimeError, match=r"ActionContext\.real\(\)"):
        getattr(ActionContext(), field)(arg)


def test_default_context_still_reads_clock_and_folders() -> None:
    ctx = ActionContext()
    assert isinstance(ctx.now(), datetime)
    assert isinstance(ctx.home, Path)
    ctx.folder_lookup(KNOWN_FOLDERS["downloads"])  # reads only: must not raise


def test_real_context_uses_the_real_functions(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[list[str]] = []
    monkeypatch.setattr(actions, "_run", ran.append)
    ActionContext.real().run(["notepad"])
    assert ran == [["notepad"]]


def test_runner_without_context_refuses_closing(matcher) -> None:
    match = matcher.match("chiudi la finestra")
    assert match is not None
    runner = ActionRunner()  # the 05/11 accident: the default context reads no desktop
    assert runner.execute(match) == NO_WINDOW
    with pytest.raises(RuntimeError, match=r"ActionContext\.real\(\)"):
        runner.execute(match, Target(7, "x"))


@pytest.mark.parametrize(
    ("title", "name"),
    [
        ("*La Luna dista - Blocco note", "Blocco note"),
        ("Windows PowerShell", "Windows PowerShell"),
        ("a.py - Claudio - Visual Studio Code", "Visual Studio Code"),
        ("Documento - ", "Documento"),
        ("*Appunti", "Appunti"),
        # Not every program puts " - " before its name (ultra review, 24/12): with the whole
        # title the question would read the page out, to the online voice too.
        ("Estratto conto \u2014 Mozilla Firefox", "Mozilla Firefox"),
        ("Pagina - con trattino \u2014 Mozilla Firefox", "Mozilla Firefox"),
        ("Referto \u2013 Visualizzatore", "Visualizzatore"),
        ("Chat | Riunione | Microsoft Teams", "Microsoft Teams"),
        ("Documento \u2014 ", "Documento"),
        ("a|b-c", "a|b-c"),
    ],
)
def test_target_name(title: str, name: str) -> None:
    assert Target(1, title).name == name


def test_target_is_read_only_for_close_window(matcher, rec) -> None:
    runner = ActionRunner(rec.ctx())
    close, other = matcher.match("chiudi la finestra"), matcher.match("apri chrome")
    assert close is not None and other is not None
    assert runner.target(close) == rec.front
    assert runner.target(other) is None


def test_close_with_target_sends_wm_close_to_that_handle(matcher, rec) -> None:
    match = matcher.match("chiudi la finestra")
    assert match is not None
    assert ActionRunner(rec.ctx()).execute(match, Target(7, "x - Blocco note")) == "Fatto."
    assert rec.closed == [7]


def test_close_of_a_vanished_window_says_so(matcher, rec) -> None:
    match = matcher.match("chiudi la finestra")
    assert match is not None
    ctx = rec.ctx()
    ctx.close_window = lambda handle: False
    assert ActionRunner(ctx).execute(match, Target(7, "x")) == "La finestra non c'è più."


def test_close_without_target_reads_the_front_window(matcher, rec) -> None:
    match = matcher.match("chiudi la finestra")
    assert match is not None
    ActionRunner(rec.ctx()).execute(match)
    assert rec.closed == [7]
    rec.closed.clear()
    rec.front = None
    assert ActionRunner(rec.ctx()).execute(match) == NO_WINDOW
    assert rec.closed == []


def test_claudios_chat_never_gets_a_wm_close(matcher, rec) -> None:
    rec.front = Target(9, "Claudio", ours=True)
    match = matcher.match("chiudi la finestra")
    assert ActionRunner(rec.ctx()).execute(match) == NO_WINDOW
    assert rec.closed == []


def test_default_context_has_no_front_window() -> None:
    assert ActionContext().front_window() is None


def test_real_context_wires_front_window_and_close(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[int] = []
    monkeypatch.setattr(actions, "_front_window", lambda: Target(3, "t"))
    monkeypatch.setattr(actions, "_close_handle", lambda h: closed.append(h) is None)
    ctx = ActionContext.real()
    assert ctx.front_window() == Target(3, "t") and ctx.close_window(3) and closed == [3]


@pytest.fixture
def post_log(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int, int]]:
    posted: list[tuple[int, int, int, int]] = []
    monkeypatch.setattr(win32gui, "PostMessage", lambda *a: posted.append(a))
    return posted


def test_close_handle_of_a_gone_window_posts_nothing(
    monkeypatch: pytest.MonkeyPatch, post_log: list[tuple[int, int, int, int]]
) -> None:
    monkeypatch.setattr(win32gui, "IsWindow", lambda handle: False)
    assert _close_handle(7) is False
    assert post_log == []


def test_close_handle_posts_wm_close_to_a_live_window(
    monkeypatch: pytest.MonkeyPatch, post_log: list[tuple[int, int, int, int]]
) -> None:
    monkeypatch.setattr(win32gui, "IsWindow", lambda handle: True)
    assert _close_handle(7) is True
    assert post_log == [(7, WM_CLOSE, 0, 0)]


@pytest.mark.parametrize(("handle", "title"), [(0, ""), (5, "")])
def test_front_window_without_a_title_is_no_window(
    monkeypatch: pytest.MonkeyPatch, handle: int, title: str
) -> None:
    monkeypatch.setattr(win32gui, "GetForegroundWindow", lambda: handle)
    monkeypatch.setattr(win32gui, "GetWindowText", lambda h: title)
    assert actions._front_window() is None


@pytest.mark.parametrize("title", ["*", " - ", "\u2014", "* \u2013 ", "|"])
def test_front_window_with_only_a_separator_has_no_name_to_say(
    monkeypatch: pytest.MonkeyPatch, title: str
) -> None:
    monkeypatch.setattr(win32gui, "GetForegroundWindow", lambda: 5)
    monkeypatch.setattr(win32gui, "GetWindowText", lambda h: title)
    monkeypatch.setattr(win32gui, "GetClassName", lambda h: "Notepad")
    assert actions._front_window() is None


def test_front_window_reads_handle_and_title(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(win32gui, "GetForegroundWindow", lambda: 5)
    monkeypatch.setattr(win32gui, "GetWindowText", lambda h: "*x - Blocco note")
    monkeypatch.setattr(win32gui, "GetClassName", lambda h: "Notepad")
    assert actions._front_window() == Target(5, "*x - Blocco note")


@pytest.mark.parametrize(
    "window_class", ["Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd"]
)
def test_front_window_of_the_desktop_or_taskbar_is_no_window(
    monkeypatch: pytest.MonkeyPatch, window_class: str
) -> None:
    monkeypatch.setattr(win32gui, "GetForegroundWindow", lambda: 5)
    monkeypatch.setattr(win32gui, "GetWindowText", lambda h: "Program Manager")
    monkeypatch.setattr(win32gui, "GetClassName", lambda h: window_class)
    assert actions._front_window() is None


def test_front_window_with_a_title_without_a_name_is_no_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(win32gui, "GetForegroundWindow", lambda: 5)
    monkeypatch.setattr(win32gui, "GetWindowText", lambda h: "* - ")
    monkeypatch.setattr(win32gui, "GetClassName", lambda h: "Notepad")
    assert actions._front_window() is None


def test_close_logs_each_outcome(matcher, rec, caplog: pytest.LogCaptureFixture) -> None:
    match = matcher.match("chiudi la finestra")
    assert match is not None
    ctx = rec.ctx()
    runner = ActionRunner(ctx)
    with caplog.at_level("INFO", logger=actions.log.name):
        runner.execute(match, Target(7, "x - Blocco note"))
        ctx.close_window = lambda handle: False  # the window is gone
        runner.execute(match, Target(7, "x - Blocco note"))
        rec.front = None  # no window in front
        runner.execute(match, None)
    messages = [r.getMessage() for r in caplog.records]
    assert messages == [
        "Chiusa «x - Blocco note» (WM_CLOSE)",
        "Azione eseguita: close_window",
        "Finestra «x - Blocco note» non più aperta: niente da chiudere",
        "Azione eseguita: close_window",
        "Nessuna finestra da chiudere",
        "Azione eseguita: close_window",
    ]
    assert [r.closed for r in caplog.records if hasattr(r, "closed")] == [True, False, False]
